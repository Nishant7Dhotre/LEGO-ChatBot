import json
import os
from typing import List, Dict, Any, Optional
import asyncio
from dataclasses import dataclass
from datetime import datetime
import boto3
from botocore.exceptions import ClientError, TokenRetrievalError
import pandas as pd
import numpy as np
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import JSONLoader
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import psycopg2
from pgvector.psycopg2 import register_vector
import chromadb
from langchain_aws import ChatBedrock, BedrockEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from dotenv import load_dotenv
from langchain_community.vectorstores.utils import filter_complex_metadata
import time
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
import uuid
import chromadb
from chromadb.config import Settings
import os
os.environ['CHROMA_TELEMETRY'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
os.environ['POSTHOG_DISABLED'] = 'true'


# Disable urllib3 warnings
import urllib3
urllib3.disable_warnings()

# Set logging level to reduce noise
import logging
logging.getLogger('urllib3.connectionpool').setLevel(logging.ERROR)
logging.getLogger('backoff').setLevel(logging.ERROR)
logging.getLogger('httpx').setLevel(logging.ERROR)



# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load .env
# Explicit .env file path
env_path = os.path.join(os.path.dirname(__file__), 'credentials/.env')
load_dotenv(dotenv_path=env_path)
print("env_path=", env_path)

@dataclass
class ProcessedDocument:
    content: str
    metadata: Dict[str, Any]
    url: str
    doc_type: str
    chunk_id: str

def load_processed_docs(filename: str = "lego_processed_docs.json") -> List[ProcessedDocument]:
    """Load processed documents from JSON and convert to ProcessedDocument objects"""
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        processed_docs = []
        for item in data:
            if not isinstance(item, dict) or not all(key in item for key in ['content', 'metadata', 'url', 'doc_type', 'chunk_id']):
                logger.error(f"Invalid document in {filename}: {item}")
                continue
            
            # Robust metadata handling: Ensure metadata is always a dictionary
            metadata = item['metadata']
            if not isinstance(metadata, dict):
                try:
                    # Attempt to parse if it's a JSON string
                    metadata = json.loads(metadata)
                except (json.JSONDecodeError, TypeError):
                    # If not a valid JSON string, wrap it in a dictionary as a string
                    logger.warning(f"Metadata for chunk_id {item.get('chunk_id', 'N/A')} is not a dictionary. Converting to string and wrapping. Original: {metadata}")
                    metadata = {'original_metadata_str': str(metadata)} # Wrap it in a dictionary to prevent AttributeError

            processed_docs.append(ProcessedDocument(
                content=item['content'],
                metadata=metadata,
                url=item['url'],
                doc_type=item['doc_type'],
                chunk_id=item['chunk_id']
            ))
        logger.info(f"Loaded {len(processed_docs)} ProcessedDocument objects from {filename}")
        return processed_docs
    except Exception as e:
        logger.error(f"Error loading {filename}: {str(e)}")
        raise

class LegoDataProcessor:
    def __init__(self, data_file: str = "./scraped_data/lego_scraped_data.json"):
        self.data_file = data_file
        self.processed_docs: List[ProcessedDocument] = []
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_scraped_data(self) -> List[Dict[str, Any]]:
        """Load scraped data from JSON file"""
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Error: {self.data_file} not found")
            raise
        except json.JSONDecodeError:
            logger.error(f"Error: Invalid JSON format in {self.data_file}")
            raise
    
    def clean_and_process_text(self, text: str) -> str:
        """Clean and preprocess text content"""
        if not text:
            return ""
        
        text = ' '.join(text.split())
        
        if len(text) < 50:
            return ""
        
        return text
    
    def extract_product_features(self, product_data: Dict[str, Any]) -> str:
        """Extract and format product features into text"""
        features = []
        
        if product_data.get('name'):
            features.append(f"Product: {product_data['name']}")
        
        if product_data.get('description'):
            features.append(f"Description: {product_data['description']}")
        
        if product_data.get('theme'):
            features.append(f"Theme: {product_data['theme']}")
        
        if product_data.get('age_range'):
            features.append(f"Age Range: {product_data['age_range']}")
        
        if product_data.get('pieces'):
            features.append(f"Pieces: {product_data['pieces']}")
        
        if product_data.get('price'):
            features.append(f"Price: {product_data['price']}")
        
        return ' | '.join(features)
    
    def process_scraped_data(self) -> List[ProcessedDocument]:
        """Process scraped data into structured documents"""
        raw_data = self.load_scraped_data()
        processed_docs = []
        
        for item in raw_data:
            url = item.get('url', '')
            title = item.get('title', '')
            content = item.get('content', {})
            
            doc_type = self._determine_doc_type(url, content)
            
            if doc_type == 'product':
                docs = self._process_product_page(item)
            elif doc_type == 'theme':
                docs = self._process_theme_page(item)
            elif doc_type == 'news':
                docs = self._process_news_page(item)
            else:
                docs = self._process_general_page(item)
            
            processed_docs.extend(docs)
        
        self.processed_docs = processed_docs
        logger.info(f"Processed {len(processed_docs)} documents")
        return processed_docs
    
    def _determine_doc_type(self, url: str, content: Dict[str, Any]) -> str:
        """Determine document type based on URL and content"""
        if '/product/' in url or content.get('product'):
            return 'product'
        elif '/themes/' in url or '/theme/' in url:
            return 'theme'
        elif '/news/' in url or '/blog/' in url:
            return 'news'
        elif '/instructions/' in url:
            return 'instructions'
        else:
            return 'general'
    
    def _process_product_page(self, item: Dict[str, Any]) -> List[ProcessedDocument]:
        """Process product page content"""
        docs = []
        content = item.get('content', {})
        url = item.get('url', '')
        
        main_content = ""
        if content.get('product'):
            main_content = self.extract_product_features(content['product'])
        
        if content.get('text'):
            main_content += f"\n\nAdditional Information: {content['text']}"
        
        if main_content:
            chunks = self.text_splitter.split_text(main_content)
            
            for i, chunk in enumerate(chunks):
                if self.clean_and_process_text(chunk):
                    doc = ProcessedDocument(
                        content=chunk,
                        metadata={
                            'url': url,
                            'title': item.get('title', ''),
                            'doc_type': 'product',
                            'product_info': content.get('product', {}),
                            'chunk_index': i,
                            'total_chunks': len(chunks)
                        },
                        url=url,
                        doc_type='product',
                        chunk_id=f"{url}_{i}"
                    )
                    docs.append(doc)
        
        return docs
    
    def _process_theme_page(self, item: Dict[str, Any]) -> List[ProcessedDocument]:
        """Process theme/category page content"""
        docs = []
        content = item.get('content', {})
        url = item.get('url', '')
        
        main_content = ""
        
        if content.get('headings'):
            heading_text = " ".join([h['text'] for h in content['headings']])
            main_content += f"Page Structure: {heading_text}\n\n"
        
        if content.get('text'):
            main_content += content['text']
        
        if main_content:
            chunks = self.text_splitter.split_text(main_content)
            
            for i, chunk in enumerate(chunks):
                cleaned_chunk = self.clean_and_process_text(chunk)
                if cleaned_chunk:
                    doc = ProcessedDocument(
                        content=cleaned_chunk,
                        metadata={
                            'url': url,
                            'title': item.get('title', ''),
                            'doc_type': 'theme',
                            'chunk_index': i,
                            'total_chunks': len(chunks)
                        },
                        url=url,
                        doc_type='theme',
                        chunk_id=f"{url}_{i}"
                    )
                    docs.append(doc)
        
        return docs
    
    def _process_news_page(self, item: Dict[str, Any]) -> List[ProcessedDocument]:
        """Process news/blog page content"""
        return self._process_general_page(item, doc_type='news')
    
    def _process_general_page(self, item: Dict[str, Any], doc_type: str = 'general') -> List[ProcessedDocument]:
        """Process general page content"""
        docs = []
        content = item.get('content', {})
        url = item.get('url', '')
        
        main_content = content.get('text', '')
        
        if main_content:
            chunks = self.text_splitter.split_text(main_content)
            
            for i, chunk in enumerate(chunks):
                cleaned_chunk = self.clean_and_process_text(chunk)
                if cleaned_chunk:
                    doc = ProcessedDocument(
                        content=cleaned_chunk,
                        metadata={
                            'url': url,
                            'title': item.get('title', ''),
                            'doc_type': doc_type,
                            'chunk_index': i,
                            'total_chunks': len(chunks)
                        },
                        url=url,
                        doc_type=doc_type,
                        chunk_id=f"{url}_{i}"
                    )
                    docs.append(doc)
        
        return docs
    
    def save_processed_data(self, filename: str = "lego_processed_docs.json"):
        """Save processed documents to JSON"""
        data = []
        for doc in self.processed_docs:
            if not isinstance(doc, ProcessedDocument):
                logger.warning(f"Warning: Found non-ProcessedDocument object: {type(doc)}")
                continue
            data.append({
                'content': doc.content,
                'metadata': doc.metadata,
                'url': doc.url,
                'doc_type': doc.doc_type,
                'chunk_id': doc.chunk_id
            })
        
        try:
            os.makedirs('Processed_data', exist_ok=True)
            with open(f"Processed_data/{filename}", 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Processed {len(data)} documents saved to {filename}")
        except Exception as e:
            logger.error(f"Error saving processed data: {str(e)}")
            raise

class LegoVectorStore:
    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self.documents = []
        self.use_bedrock = False
        
    def refresh_aws_credentials(self):
        """Refresh AWS credentials by creating a new session."""
        try:
            # Clear any cached credentials
            boto3.DEFAULT_SESSION = None
            
            # Create new session with environment variables
            session = boto3.Session(
                aws_access_key_id=os.getenv("aws_access_key_id"),
                aws_secret_access_key=os.getenv("aws_secret_access_key"),
                aws_session_token=os.getenv("aws_session_token"),
                region_name=os.getenv("AWS_REGION", "us-east-1")
            )
            
            # Test the credentials
            credentials = session.get_credentials()
            if credentials and not credentials.access_key:
                raise ValueError("No valid credentials found")
                
            logger.info("AWS credentials refreshed successfully")
            return session
        except Exception as e:
            logger.error(f"Failed to refresh AWS credentials: {str(e)}")
            return None
        
    def test_bedrock_connectivity(self, credentials: dict) -> bool:
        """Test Bedrock connectivity with given credentials"""
        try:
            # Use bedrock client for listing models, not bedrock-runtime
            client = boto3.client('bedrock', **credentials)
            # Test basic connectivity
            client.list_foundation_models()
            logger.info("Bedrock connectivity test passed")
            return True
        except Exception as e:
            logger.error(f"Bedrock connectivity test failed: {str(e)}")
            return False
            
    def initialize_embeddings(self, use_bedrock: bool = True):
        """Initialize embeddings with AWS Bedrock only"""
        if not use_bedrock:
            raise ValueError("Only Bedrock embeddings are supported")
        
        # Ensure credentials are fresh
        self.refresh_aws_credentials() 
        
        aws_access_key_id = os.getenv("aws_access_key_id")
        aws_secret_access_key = os.getenv("aws_secret_access_key")
        aws_session_token = os.getenv("aws_session_token")
        region_name = os.getenv("AWS_REGION", "us-east-1")

        if not aws_access_key_id or not aws_secret_access_key:
            raise ValueError("Missing required AWS credentials for Bedrock.")

        credentials = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "region_name": region_name,
        }
        if aws_session_token:
            credentials["aws_session_token"] = aws_session_token
        
        # Test Bedrock connectivity with the proper client
        if not self.test_bedrock_connectivity(credentials):
            raise ClientError(
                error_response={'Error': {'Code': 'ConnectivityTest', 'Message': 'Bedrock connectivity test failed'}},
                operation_name='test_connectivity'
            )
        
        self.embeddings = BedrockEmbeddings(
            **credentials,
            model_id="amazon.titan-embed-text-v1"
        )
        logger.info("✅ Using AWS Bedrock embeddings: amazon.titan-embed-text-v1")
        self.use_bedrock = True
        

    def create_documents_from_processed_data(self, processed_docs: List[ProcessedDocument]) -> List[Document]:
        """Convert processed documents to LangChain Document format"""
        documents = []
        
        for i, doc in enumerate(processed_docs):
            logger.debug(f"Processing document {i}: type={type(doc)}")
            
            if not isinstance(doc, ProcessedDocument):
                logger.error(f"Error: Expected ProcessedDocument, got {type(doc)}: {doc}. Skipping this document.")
                continue
                
            # Ensure metadata is a dictionary
            if not isinstance(doc.metadata, dict):
                logger.warning(f"Metadata for document {i} is not a dict: {type(doc.metadata)}. Converting to dict.")
                metadata = {'original_metadata': str(doc.metadata)}
            else:
                metadata = doc.metadata
            
            # Create simplified metadata dictionary with only basic types
            simplified_metadata = {}
            for key, value in metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    simplified_metadata[key] = value
                elif isinstance(value, (dict, list)):
                    simplified_metadata[key] = str(value)
                else:
                    simplified_metadata[key] = str(value)
            
            try:
                # Only call filter_complex_metadata if we have a proper dict
                if isinstance(simplified_metadata, dict):
                    filtered_metadata = filter_complex_metadata(simplified_metadata)
                else:
                    # Fallback if somehow we still don't have a dict
                    filtered_metadata = {
                        'url': doc.url if isinstance(doc.url, str) else 'unknown_url',
                        'doc_type': doc.doc_type if isinstance(doc.doc_type, str) else 'unknown_doc_type',
                        'chunk_id': doc.chunk_id if isinstance(doc.chunk_id, str) else f'doc_{i}'
                    }
            except Exception as e:
                logger.error(f"Error filtering metadata for document {i} (chunk_id: {doc.chunk_id}): {str(e)}")
                # Provide robust fallback metadata if filtering fails
                filtered_metadata = {
                    'url': doc.url if isinstance(doc.url, str) else 'unknown_url',
                    'doc_type': doc.doc_type if isinstance(doc.doc_type, str) else 'unknown_doc_type',
                    'chunk_id': doc.chunk_id if isinstance(doc.chunk_id, str) else f'doc_{i}'
                }
            
            langchain_doc = Document(
                page_content=doc.content if isinstance(doc.content, str) else '',
                metadata=filtered_metadata
            )
            documents.append(langchain_doc)
        
        self.documents = documents
        logger.info(f"Created {len(documents)} LangChain Documents")
        return documents
    
    def create_vector_store(self, documents: List[Document], store_type: str = "chroma"):
        """Create vector store from documents with retry logic"""
        max_retries = 3
        retry_delay = 5
        os.makedirs('Vecto_DB', exist_ok=True)
        
        for attempt in range(max_retries):
            try:
                if store_type == "chroma":
                   
                    
                    # Create ChromaDB client with telemetry disabled
                    client = chromadb.Client(Settings(
                        anonymized_telemetry=False,
                        allow_reset=True,
                        is_persistent=True,
                        persist_directory="./Vecto_DB/chroma_db"
                    ))
                    
                    self.vector_store = Chroma.from_documents(
                        documents=documents,
                        embedding=self.embeddings,
                        persist_directory="./Vecto_DB/chroma_db",
                        client=client
                    )
                elif store_type == "faiss":
                    self.vector_store = FAISS.from_documents(
                        documents=documents,
                        embedding=self.embeddings
                    )
                    self.vector_store.save_local("./Vecto_DB/faiss_db")
                
                logger.info(f"✅ Created {store_type} vector store with {len(documents)} documents")
                return self.vector_store
                
            except ClientError as e:
                if "ExpiredTokenException" in str(e) or "TokenRefreshRequired" in str(e):
                    logger.error(f"❌ Attempt {attempt + 1}: Token expired, refreshing...")
                    self.refresh_aws_credentials()
                    self.initialize_embeddings(use_bedrock=True)
                    if attempt < max_retries - 1:
                        logger.info(f"⏳ Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                        continue
                    else:
                        raise Exception("Max retries reached with expired token")
                else:
                    logger.error(f"❌ AWS error during vector store creation: {str(e)}")
                    raise
            except Exception as e:
                logger.error(f"❌ Error creating vector store: {str(e)}")
                if attempt < max_retries - 1:
                    logger.info(f"⏳ Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                    continue
                else:
                    raise
    
    def load_existing_vector_store(self, store_type: str = "chroma") -> Any:
        """Load an existing vector store from disk."""
        try:
            # Ensure embeddings are initialized before loading a store
            if not self.embeddings:
                self.initialize_embeddings(use_bedrock=True) # Try Bedrock first on load

            if store_type == "chroma":
                if not os.path.exists("./chroma_db"):
                    raise FileNotFoundError("Chroma database directory './chroma_db' does not exist")
                
                # Additional ChromaDB telemetry disabling for loading
                import chromadb
                from chromadb.config import Settings
                
                # Create ChromaDB client with telemetry disabled
                client = chromadb.Client(Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                    is_persistent=True,
                    persist_directory="./chroma_db"
                ))
                
                self.vector_store = Chroma(
                    persist_directory="./chroma_db",
                    embedding_function=self.embeddings,
                    client=client
                )
                logger.info(f"✅ Loaded existing Chroma vector store from ./chroma_db")
                return self.vector_store
            
            elif store_type == "faiss":
                if not os.path.exists("./faiss_db"):
                    raise FileNotFoundError("FAISS database directory './faiss_db' does not exist")
                self.vector_store = FAISS.load_local(
                    folder_path="./faiss_db",
                    embeddings=self.embeddings,
                    allow_dangerous_deserialization=True
                )
                logger.info(f"✅ Loaded existing FAISS vector store from ./faiss_db")
                return self.vector_store
            
            else:
                raise ValueError(f"Unsupported vector store type: {store_type}")
                
        except Exception as e:
            logger.error(f"❌ Error loading {store_type} vector store: {str(e)}")
            raise
    
    def setup_postgresql_vector_store(self, connection_string: str):
        """Setup PostgreSQL with pgvector extension"""
        try:
            conn = psycopg2.connect(connection_string)
            register_vector(conn)
            
            cursor = conn.cursor()
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS lego_embeddings (
                    id SERIAL PRIMARY KEY,
                    content TEXT,
                    metadata JSONB,
                    embedding vector(1536),
                    url TEXT,
                    doc_type TEXT,
                    chunk_id TEXT UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS lego_embeddings_embedding_idx 
                ON lego_embeddings USING ivfflat (embedding vector_cosine_ops)
            """)
            
            conn.commit()
            cursor.close()
            conn.close()
            
            logger.info("PostgreSQL vector store setup completed")
        except Exception as e:
            logger.error(f"Error setting up PostgreSQL vector store: {str(e)}")
            raise

class ChatHistory:
    def __init__(self, max_history: int = 10):
        self.conversations: List[Dict[str, Any]] = []
        self.max_history = max_history
        self.session_id = str(uuid.uuid4())
    
    def add_interaction(self, user_query: str, bot_response: str, sources: List[Dict] = None):
        """Add a user-bot interaction to history"""
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "user_query": user_query,
            "bot_response": bot_response,
            "sources": sources or [],
            "interaction_id": str(uuid.uuid4())
        }
        self.conversations.append(interaction)
        
        # Keep only the last max_history interactions
        if len(self.conversations) > self.max_history:
            self.conversations = self.conversations[-self.max_history:]
    
    def get_recent_context(self, num_interactions: int = 3) -> str:
        """Get formatted recent conversation context"""
        if not self.conversations:
            return ""
        
        recent = self.conversations[-num_interactions:]
        context_parts = []
        
        for interaction in recent:
            context_parts.append(f"User: {interaction['user_query']}")
            context_parts.append(f"Assistant: {interaction['bot_response']}")
        
        return "\n".join(context_parts)
    
    def get_conversation_summary(self) -> str:
        """Get a summary of the conversation topics"""
        if not self.conversations:
            return "No previous conversation."
        
        topics = []
        for interaction in self.conversations:
            query = interaction['user_query'].lower()
            if any(keyword in query for keyword in ['product', 'set', 'buy', 'purchase']):
                topics.append("product inquiries")
            elif any(keyword in query for keyword in ['theme', 'series', 'collection']):
                topics.append("theme exploration")
            elif any(keyword in query for keyword in ['build', 'instruction', 'how to']):
                topics.append("building guidance")
            elif any(keyword in query for keyword in ['age', 'kid', 'child']):
                topics.append("age-appropriate recommendations")
        
        unique_topics = list(set(topics))
        if unique_topics:
            return f"Previous topics discussed: {', '.join(unique_topics)}"
        return "General LEGO discussion"

class LegoRAGChatbot:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.qa_chain = None
        self.use_bedrock = False
        self.chat_history = ChatHistory()
        # Use the alternative setup method to avoid chat_history issues
        self.setup_qa_chain_alternative()  # Change this line

    def setup_qa_chain(self):
        """Setup the QA chain with enhanced prompt that includes chat history"""
        prompt_template = """
        You are a helpful LEGO expert assistant. Use the following context and conversation history to answer questions about LEGO products, themes, building instructions, and general LEGO information.
        
        Previous Conversation Context:
        {chat_history}
        
        Current Context: {context}

        Question: {question}
        
        Instructions:
        - Consider the conversation history when answering to maintain continuity
        - If the user refers to something mentioned earlier, acknowledge it
        - Provide accurate information based on the context
        - If you don't know something, say so rather than guessing
        - Include specific product details when relevant (price, age range, piece count, etc.)
        - Be enthusiastic about LEGO while remaining helpful
        - If the question is about building techniques or instructions, provide step-by-step guidance when possible
        - IMPORTANT: When mentioning specific LEGO products or themes, always include the direct link to the page if available in the context
        - Format links as: "You can find more details here: [URL]"
        - If multiple products are mentioned, provide links for each one
        - If the user is asking follow-up questions, reference previous responses appropriately
        
        Answer:
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question", "chat_history"]
        )
        
        llm = self._initialize_llm()
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_kwargs={"k": 7}
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )


    def ask_question(self, question: str) -> Dict[str, Any]:
        """Ask a question with chat history context"""
        try:
            # Get recent conversation context
            chat_context = self.chat_history.get_recent_context(3)
            
            # Create the input with all required variables
            chain_input = {
                "query": question,
                "chat_history": chat_context  # This needs to be included in the input
            }
            
            # Use the chain with proper input format
            result = self.qa_chain.invoke(chain_input)
            
            # Extract unique URLs from source documents
            unique_urls = set()
            relevant_sources = []
            
            for doc in result["source_documents"]:
                url = doc.metadata.get('url', '')
                if url and url not in unique_urls:
                    unique_urls.add(url)
                    relevant_sources.append({
                        "content": doc.page_content[:200] + "...",
                        "metadata": doc.metadata,
                        "url": url,
                        "doc_type": doc.metadata.get('doc_type', 'unknown')
                    })
            
            # Enhance the answer with links if not already included
            enhanced_answer = result["result"]
            if unique_urls and not any(url in enhanced_answer for url in unique_urls):
                enhanced_answer += "\n\n**Related Links:**\n"
                for source in relevant_sources:
                    if source["doc_type"] == "product":
                        enhanced_answer += f"• Product Page: {source['url']}\n"
                    elif source["doc_type"] == "theme":
                        enhanced_answer += f"• Theme Page: {source['url']}\n"
                    else:
                        enhanced_answer += f"• More Info: {source['url']}\n"
            
            # Add this interaction to chat history
            self.chat_history.add_interaction(
                user_query=question,
                bot_response=enhanced_answer,
                sources=relevant_sources
            )
            
            return {
                "answer": enhanced_answer,
                "sources": relevant_sources,
                "links": list(unique_urls),
                "conversation_id": self.chat_history.session_id
            }
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            error_response = f"I apologize, but I'm currently experiencing technical difficulties. Error: {str(e)[:100]}..."
            
            # Still add to history even if there's an error
            self.chat_history.add_interaction(
                user_query=question,
                bot_response=error_response,
                sources=[]
            )
            
            return {
                "answer": error_response,
                "sources": [],
                "links": [],
                "conversation_id": self.chat_history.session_id
            }
    def start_chat_session(self):
        """Start an interactive chat session"""
        print("🧱 Welcome to the LEGO Expert Assistant! 🧱")
        print("Ask me anything about LEGO products, themes, building instructions, or general LEGO information.")
        print("\n📋 Special Commands:")
        print("  • 'recommend [query]' - Get product recommendations")
        print("  • 'details [product name]' - Get specific product details")
        print("  • 'history' - See conversation summary")
        print("  • 'clear' - Clear chat history")
        print("  • 'stats' - Show chat statistics")
        print("  • 'quit', 'exit', or 'bye' - End conversation")
        print("-" * 60)
        
        while True:
            try:
                user_input = input("\n🔷 You: ").strip()
                
                if not user_input:
                    print("Please enter a question or command.")
                    continue
                
                # Handle special commands
                if user_input.lower() in ['quit', 'exit', 'bye']:
                    print("\n👋 Thanks for chatting about LEGO! Have a great day building!")
                    break
                
                elif user_input.lower() == 'history':
                    print(f"\n📋 {self.chat_history.get_conversation_summary()}")
                    print(f"💬 Total interactions: {len(self.chat_history.conversations)}")
                    continue
                
                elif user_input.lower() == 'clear':
                    self.chat_history = ChatHistory()
                    print("\n🧹 Chat history cleared! Starting fresh.")
                    continue
                
                elif user_input.lower() == 'stats':
                    stats = self.get_chat_statistics()
                    print(f"\n📊 Chat Statistics:")
                    print(f"   Session ID: {stats['session_id'][:8]}...")
                    print(f"   Total interactions: {stats['total_interactions']}")
                    print(f"   Session duration: {stats['session_duration']:.1f} minutes")
                    print(f"   {stats['conversation_summary']}")
                    continue
                
                elif user_input.lower().startswith('recommend'):
                    query = user_input[9:].strip()  # Remove 'recommend' prefix
                    if not query:
                        print("Please specify what you're looking for. Example: 'recommend Star Wars sets'")
                        continue
                    
                    print(f"\n🔍 Finding product recommendations for: {query}")
                    recommendations = self.get_product_recommendations(query)
                    
                    if recommendations['total_found'] > 0:
                        print(f"\n🎯 Found {recommendations['total_found']} recommendations:")
                        for i, product in enumerate(recommendations['recommendations'][:5], 1):
                            details = product['product_details']
                            print(f"\n{i}. {details.get('name', 'LEGO Product')}")
                            if details.get('price'):
                                print(f"   💰 Price: {details['price']}")
                            if details.get('age_range'):
                                print(f"   👶 Age: {details['age_range']}")
                            if details.get('pieces'):
                                print(f"   🧩 Pieces: {details['pieces']}")
                            if details.get('theme'):
                                print(f"   🎨 Theme: {details['theme']}")
                            print(f"   🔗 Link: {product['url']}")
                    else:
                        print(f"\n❌ No recommendations found for '{query}'. Try a different search term.")
                    continue
                
                elif user_input.lower().startswith('details'):
                    product_name = user_input[7:].strip()  # Remove 'details' prefix
                    if not product_name:
                        print("Please specify a product name. Example: 'details Millennium Falcon'")
                        continue
                    
                    print(f"\n🔍 Getting details for: {product_name}")
                    details = self.get_product_details(product_name)
                    
                    if details['found'] > 0:
                        print(f"\n📋 Found {details['found']} matching product(s):")
                        for i, product in enumerate(details['products'], 1):
                            print(f"\n{i}. {product['name']}")
                            if product['description']:
                                print(f"   📝 Description: {product['description'][:100]}...")
                            print(f"   💰 Price: {product['price']}")
                            print(f"   👶 Age Range: {product['age_range']}")
                            print(f"   🧩 Pieces: {product['pieces']}")
                            print(f"   🎨 Theme: {product['theme']}")
                            print(f"   🔗 Link: {product['url']}")
                    else:
                        print(f"\n❌ No product details found for '{product_name}'. Try a different product name.")
                    continue
                
                # Process the question
                print("\n🤖 Assistant: ", end="")
                response = self.ask_question(user_input)
                
                # Print the response
                print(response['answer'])
                
                # Show sources if available
                if response['sources']:
                    print(f"\n📚 Sources: {len(response['sources'])} documents referenced")
                
                # Show links if available
                if response['links']:
                    print(f"🔗 Links: {len(response['links'])} relevant pages found")
                
            except KeyboardInterrupt:
                print("\n\n👋 Chat interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ An error occurred: {str(e)}")
                print("Please try again or type 'quit' to exit.")

    def setup_qa_chain_alternative(self):
        """Setup the QA chain with a simpler approach without chat history in prompt"""
        prompt_template = """
        You are a helpful LEGO expert assistant. Use the following context to answer questions about LEGO products, themes, building instructions, and general LEGO information.
        
        Context: {context}
        
        Question: {question}
        
        Instructions:
        - Provide accurate information based on the context
        - If you don't know something, say so rather than guessing
        - Include specific product details when relevant (price, age range, piece count, etc.)
        - Be enthusiastic about LEGO while remaining helpful
        - If the question is about building techniques or instructions, provide step-by-step guidance when possible
        - IMPORTANT: When mentioning specific LEGO products or themes, always include the direct link to the page if available in the context
        - Format links as: "You can find more details here: [URL]"
        - If multiple products are mentioned, provide links for each one
        
        Answer:
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        llm = self._initialize_llm()
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_kwargs={"k": 7}
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )

# And update the ask_question method for the alternative approach:

    def ask_question_alternative(self, question: str) -> Dict[str, Any]:
        """Ask a question with manual chat history integration"""
        try:
            # Get recent conversation context
            chat_context = self.chat_history.get_recent_context(3)
            
            # Enhance the question with chat history context manually
            enhanced_question = question
            if chat_context:
                enhanced_question = f"Previous conversation: {chat_context}\n\nCurrent question: {question}"
            
            # Use the chain with standard input
            result = self.qa_chain.invoke({"query": enhanced_question})
            
            # Extract unique URLs from source documents
            unique_urls = set()
            relevant_sources = []
            
            for doc in result["source_documents"]:
                url = doc.metadata.get('url', '')
                if url and url not in unique_urls:
                    unique_urls.add(url)
                    relevant_sources.append({
                        "content": doc.page_content[:200] + "...",
                        "metadata": doc.metadata,
                        "url": url,
                        "doc_type": doc.metadata.get('doc_type', 'unknown')
                    })
            
            # Enhance the answer with links if not already included
            enhanced_answer = result["result"]
            if unique_urls and not any(url in enhanced_answer for url in unique_urls):
                enhanced_answer += "\n\n**Related Links:**\n"
                for source in relevant_sources:
                    if source["doc_type"] == "product":
                        enhanced_answer += f"• Product Page: {source['url']}\n"
                    elif source["doc_type"] == "theme":
                        enhanced_answer += f"• Theme Page: {source['url']}\n"
                    else:
                        enhanced_answer += f"• More Info: {source['url']}\n"
            
            # Add this interaction to chat history
            self.chat_history.add_interaction(
                user_query=question,
                bot_response=enhanced_answer,
                sources=relevant_sources
            )
            
            return {
                "answer": enhanced_answer,
                "sources": relevant_sources,
                "links": list(unique_urls),
                "conversation_id": self.chat_history.session_id
            }
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            error_response = f"I apologize, but I'm currently experiencing technical difficulties. Error: {str(e)[:100]}..."
            
            # Still add to history even if there's an error
            self.chat_history.add_interaction(
                user_query=question,
                bot_response=error_response,
                sources=[]
            )
            
            return {
                "answer": error_response,
                "sources": [],
                "links": [],
                "conversation_id": self.chat_history.session_id
            }
    def get_product_recommendations(self, query: str, age_range: str = None, theme: str = None) -> Dict[str, Any]:
        """Get product recommendations with links and chat history context"""
        try:
            enhanced_query = query
            if age_range:
                enhanced_query += f" age range {age_range}"
            if theme:
                enhanced_query += f" theme {theme}"
            
            # Add chat history context for better recommendations
            chat_context = self.chat_history.get_recent_context(2)
            if chat_context:
                enhanced_query += f" (Previous context: {chat_context})"
            
            search_kwargs = {"k": 15}
            if hasattr(self.vector_store, 'similarity_search_with_score'):
                search_kwargs["filter"] = {"doc_type": "product"}

            relevant_docs = self.vector_store.similarity_search(
                enhanced_query,
                **search_kwargs
            )
            
            products = []
            seen_urls = set()
            
            for doc in relevant_docs:
                if doc.metadata.get('doc_type') == 'product':
                    url = doc.metadata.get('url', '')
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        
                        product_info = doc.metadata.get('product_info', {})
                        
                        recommendation = {
                            'content': doc.page_content,
                            'metadata': doc.metadata,
                            'url': url,
                            'title': doc.metadata.get('title', 'LEGO Product'),
                            'product_details': {
                                'name': product_info.get('name', ''),
                                'price': product_info.get('price', ''),
                                'age_range': product_info.get('age_range', ''),
                                'pieces': product_info.get('pieces', ''),
                                'theme': product_info.get('theme', '')
                            }
                        }
                        products.append(recommendation)
            
            # Add to chat history
            recommendation_summary = f"Found {len(products)} product recommendations for: {query}"
            if age_range:
                recommendation_summary += f" (Age: {age_range})"
            if theme:
                recommendation_summary += f" (Theme: {theme})"
            
            self.chat_history.add_interaction(
                user_query=f"Product recommendations: {query}",
                bot_response=recommendation_summary,
                sources=products[:5]  # Store first 5 as sources
            )
            
            return {
                "recommendations": products,
                "query": enhanced_query,
                "total_found": len(products),
                "conversation_id": self.chat_history.session_id
            }
        except Exception as e:
            logger.error(f"Error getting product recommendations: {str(e)}")
            return {
                "recommendations": [],
                "query": query,
                "total_found": 0,
                "conversation_id": self.chat_history.session_id
            }

    def get_product_details(self, product_name: str) -> Dict[str, Any]:
        """Get detailed information about a specific LEGO product with chat history context"""
        try:
            # Consider chat history for better context
            chat_context = self.chat_history.get_recent_context(2)
            enhanced_search = product_name
            if chat_context and any(keyword in chat_context.lower() for keyword in ['theme', 'series', 'age', 'price']):
                enhanced_search += f" {chat_context}"
            
            search_kwargs = {"k": 10}
            if hasattr(self.vector_store, 'similarity_search_with_score'):
                search_kwargs["filter"] = {"doc_type": "product"}
            
            relevant_docs = self.vector_store.similarity_search(
                enhanced_search,
                **search_kwargs
            )
            
            product_matches = []
            for doc in relevant_docs:
                if doc.metadata.get('doc_type') == 'product':
                    product_info = doc.metadata.get('product_info', {})
                    
                    if (product_name.lower() in doc.page_content.lower() or 
                        product_name.lower() in product_info.get('name', '').lower()):
                        
                        match = {
                            'name': product_info.get('name', 'Unknown Product'),
                            'description': product_info.get('description', ''),
                            'price': product_info.get('price', 'Price not available'),
                            'age_range': product_info.get('age_range', 'Age range not specified'),
                            'pieces': product_info.get('pieces', 'Piece count not available'),
                            'theme': product_info.get('theme', 'Theme not specified'),
                            'url': doc.metadata.get('url', ''),
                            'content': doc.page_content
                        }
                        product_matches.append(match)
            
            # Add to chat history
            details_summary = f"Found {len(product_matches)} product details for: {product_name}"
            self.chat_history.add_interaction(
                user_query=f"Product details: {product_name}",
                bot_response=details_summary,
                sources=[{"content": match['content'][:200], "url": match['url']} for match in product_matches[:3]]
            )
            
            return {
                "products": product_matches,
                "search_term": product_name,
                "found": len(product_matches),
                "conversation_id": self.chat_history.session_id
            }
        except Exception as e:
            logger.error(f"Error getting product details: {str(e)}")
            return {
                "products": [],
                "search_term": product_name,
                "found": 0,
                "conversation_id": self.chat_history.session_id
            }

    def _initialize_llm(self):
        """Initialize LLM with AWS Bedrock only"""
        aws_access_key_id = os.getenv("aws_access_key_id")
        aws_secret_access_key = os.getenv("aws_secret_access_key")
        aws_session_token = os.getenv("aws_session_token")
        region_name = os.getenv("AWS_REGION", "us-east-1")

        if not aws_access_key_id or not aws_secret_access_key:
            raise ValueError("Missing required AWS credentials for Bedrock.")

        credentials = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "region_name": region_name,
        }
        if aws_session_token:
            credentials["aws_session_token"] = aws_session_token
        
        # Test Bedrock LLM connection with correct client
        test_client = boto3.client('bedrock', **credentials)
        test_client.list_foundation_models()
        
        llm = ChatBedrock(
            **credentials,
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            model_kwargs={"max_tokens": 500, "temperature": 0.7}
        )
        logger.info("✅ Using AWS Bedrock LLM: anthropic.claude-3-sonnet-20240229-v1:0")
        self.use_bedrock = True
        return llm

    def get_chat_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current chat session"""
        return {
            "session_id": self.chat_history.session_id,
            "total_interactions": len(self.chat_history.conversations),
            "conversation_summary": self.chat_history.get_conversation_summary(),
            "recent_topics": [interaction['user_query'][:50] + "..." 
                            for interaction in self.chat_history.conversations[-3:]],
            "session_duration": (datetime.now() - datetime.fromisoformat(
                self.chat_history.conversations[0]['timestamp']
            )).total_seconds() / 60 if self.chat_history.conversations else 0
        }

# Update the main() function to use the new chat functionality
def main():
    try:
        print("Step 1: Processing scraped data...")
        processor = LegoDataProcessor()
        
        if os.path.exists("lego_processed_docs.json"):
            print("Loading existing processed data...")
            processed_docs = load_processed_docs("lego_processed_docs.json")
        else:
            print("Processing fresh data...")
            processed_docs = processor.process_scraped_data()
            processor.save_processed_data()
        
        print(f"Processed {len(processed_docs)} documents")
        
        print("\nStep 2: Creating vector store...")
        vector_store_manager = LegoVectorStore()
        vector_store_manager.initialize_embeddings(use_bedrock=True)
        documents = vector_store_manager.create_documents_from_processed_data(processed_docs)
        
        try:
            vector_store = vector_store_manager.create_vector_store(documents, store_type="chroma")
        except Exception as e:
            print(f"Chroma failed: {str(e)}. Falling back to FAISS...")
            vector_store = vector_store_manager.create_vector_store(documents, store_type="faiss")
        
        print("\nStep 3: Setting up enhanced RAG chatbot...")
        chatbot = LegoRAGChatbot(vector_store)
        
        print("\nStep 4: Starting interactive chat session...")
        chatbot.start_chat_session()
    
    except Exception as e:
        print(f"Error in main pipeline: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


