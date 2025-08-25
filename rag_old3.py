import json
import os
import re
from typing import List, Dict, Any, Optional, AsyncGenerator
import asyncio
from dataclasses import dataclass
from datetime import datetime
import boto3
from botocore.exceptions import ClientError
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import chromadb
from langchain_aws import ChatBedrock, BedrockEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores.utils import filter_complex_metadata
import time
import logging
import uuid
from chromadb.config import Settings

# --- Logging Setup ---
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Load environment variables for AWS credentials
env_path = os.path.join(os.path.dirname(__file__), 'credentials/.env')
load_dotenv(dotenv_path=env_path)

@dataclass
class ProcessedDocument:
    content: str
    metadata: Dict[str, Any]
    url: str
    doc_type: str
    chunk_id: str

class LegoDataProcessor:
    """Processes the raw scraped data into structured, chunked documents."""
    def __init__(self, data_file: str = "scraped_data/lego_scraped_data.json"):
        self.data_file = data_file
        self.processed_docs: List[ProcessedDocument] = []
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_scraped_data(self) -> List[Dict[str, Any]]:
        """Load scraped data from JSON file"""
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.info(f"Scraped data file not found at {self.data_file}. No new data to process.")
            return []
        except json.JSONDecodeError:
            logger.error(f"Error: Invalid JSON format in {self.data_file}")
            raise

    def process_scraped_data(self) -> List[ProcessedDocument]:
        """Process scraped data into structured documents"""
        raw_data = self.load_scraped_data()
        if not raw_data:
            return []
            
        processed_docs = []
        for item in raw_data:
            url = item.get('url', '')
            content_data = item.get('content', {})
            doc_type = 'product' if 'product' in content_data and content_data.get('product') else 'general'
            
            main_text = ""
            product_info = content_data.get('product', {})
            if doc_type == 'product' and product_info:
                features = [f"{k}: {v}" for k, v in product_info.items() if v]
                main_text = "Product Details: " + " | ".join(features)
            
            if content_data.get('text'):
                main_text += "\n\n" + content_data.get('text')

            chunks = self.text_splitter.split_text(main_text)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{url}_{i}"
                metadata = {
                    'url': url,
                    'title': item.get('title', ''),
                    'doc_type': doc_type,
                    'chunk_id': chunk_id,
                    'product_name': product_info.get('name', item.get('title', 'Unknown Product')),
                    'product_info_str': json.dumps(product_info)
                }
                processed_docs.append(ProcessedDocument(
                    content=chunk,
                    metadata=metadata,
                    url=url,
                    doc_type=doc_type,
                    chunk_id=chunk_id
                ))
        self.processed_docs = processed_docs
        return processed_docs

    def save_processed_data(self, filename: str = "lego_processed_docs.json"):
        """Saves the processed data (the delta) for inspection."""
        if not self.processed_docs:
            return
        os.makedirs('Processed_data', exist_ok=True)
        data_to_save = [doc.__dict__ for doc in self.processed_docs]
        with open(f"Processed_data/{filename}", 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(data_to_save)} processed documents to Processed_data/{filename}")


class LegoVectorStore:
    """Manages the creation, loading, and updating of the vector store."""
    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self.persist_directory = "./Vecto_DB/chroma_db"
        self.client = chromadb.PersistentClient(path=self.persist_directory, settings=Settings(anonymized_telemetry=False))

    def initialize_embeddings(self, use_bedrock: bool = True):
        """Initializes AWS Bedrock embeddings."""
        aws_access_key_id = os.getenv("aws_access_key_id")
        aws_secret_access_key = os.getenv("aws_secret_access_key")
        region_name = os.getenv("AWS_REGION", "us-east-1")
        if not aws_access_key_id or not aws_secret_access_key:
            raise ValueError("Missing required AWS credentials for Bedrock.")
        
        self.embeddings = BedrockEmbeddings(
            credentials_profile_name=None,
            region_name=region_name,
            model_id="amazon.titan-embed-text-v1"
        )
        logger.info("✅ Using AWS Bedrock embeddings: amazon.titan-embed-text-v1")

    def create_documents_from_processed_data(self, processed_docs: List[ProcessedDocument]) -> List[Document]:
        """Converts processed documents to LangChain Document format."""
        documents = []
        for doc in processed_docs:
            langchain_doc = Document(
                page_content=doc.content,
                metadata=doc.metadata
            )
            documents.append(langchain_doc)
        logger.info(f"Created {len(documents)} LangChain Documents")
        return documents

    def create_vector_store(self, documents: List[Document]):
        """Creates a new Chroma vector store from scratch."""
        if not documents:
            logger.warning("No documents provided to create vector store.")
            return None
        
        logger.info(f"Creating new vector store with {len(documents)} documents...")
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            ids=[doc.metadata['chunk_id'] for doc in documents],
            client=self.client,
            collection_name="lego_collection",
            persist_directory=self.persist_directory
        )
        logger.info(f"✅ Successfully created and persisted vector store at {self.persist_directory}")
        return self.vector_store

    def upsert_documents(self, documents: List[Document]):
        """Updates existing documents and inserts new ones into the vector store."""
        if not documents:
            logger.warning("No documents provided for upsert.")
            return
        
        logger.info(f"Connecting to existing vector store to upsert {len(documents)} documents...")
        self.vector_store = Chroma(
            client=self.client,
            collection_name="lego_collection",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        ids_to_upsert = [doc.metadata['chunk_id'] for doc in documents]
        self.vector_store.add_documents(documents=documents, ids=ids_to_upsert)
        logger.info(f"✅ Successfully upserted {len(documents)} documents into the vector store.")

    def load_existing_vector_store(self):
        """Loads an existing vector store for querying."""
        logger.info(f"Loading existing vector store from {self.persist_directory}")
        self.vector_store = Chroma(
            client=self.client,
            collection_name="lego_collection",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        return self.vector_store

class LegoRAGChatbot:
    """The RAG chatbot with a router, fallback mechanism, and streaming."""
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.qa_chain = None
        self.fallback_chain = None
        self.chat_history = []
        
        self.llm = ChatBedrock(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            model_kwargs={"max_tokens": 1024},
            streaming=True
        )
        
        self._setup_qa_chain()
        self._setup_fallback_chain()

    def _setup_qa_chain(self):
        """Setup the RAG chain with a strict prompt and context-aware links."""
        
        # This prompt formats each retrieved document to include its URL before stuffing.
        document_prompt_template = "Source URL: {url}\nContent: {page_content}"
        DOCUMENT_PROMPT = PromptTemplate.from_template(document_prompt_template)

        prompt_template = """
        You are a LEGO product expert. Your task is to answer questions based *only* on the provided context using clear and readable markdown formatting.
        The context below contains one or more documents, each marked with its "Source URL".

        ### INSTRUCTIONS ###
        1.  Carefully examine the context to find a product that is a strong match for the user's question.
        2.  If you find a strong match, format your answer in the following structure.
        3.  Extract the product details from the 'Content' and the link from the 'Source URL' of the relevant document.
            
        EXAMPLE of final output format:
        ### Millennium Falcon
        
        **Description:**
        This is a detailed description of the Millennium Falcon set.
        
        **Specifications:**
        - **Set Number:** 75192
        - **Pieces:** 7541
        - **Price:** $849.99 USD
        
        **Link:**
        You can find more details here: [Millennium Falcon](https://www.lego.com/en-us/product/millennium-falcon-75192)

        4.  If you cannot find a strong match, you MUST respond with the exact phrase: "NO_DIRECT_ANSWER_FOUND"

        ### CONTEXT ###
        {context}

        ### QUESTION ###
        {question}

        ### ANSWER ###
        """
        PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm, 
            chain_type="stuff", 
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True, 
            chain_type_kwargs={
                "prompt": PROMPT,
                "document_prompt": DOCUMENT_PROMPT
            }
        )
        logger.info("✅ Primary QA chain is set up with context-aware links.")

    def _setup_fallback_chain(self):
        """Setup a second RAG chain for providing helpful suggestions with context-aware links."""

        # This prompt formats each retrieved document to include its URL before stuffing.
        document_prompt_template = "Source URL: {url}\nContent: {page_content}"
        DOCUMENT_PROMPT = PromptTemplate.from_template(document_prompt_template)

        prompt_template = """
        You are a helpful LEGO assistant. A direct answer for the user's query was not found.
        Your task is to look at the provided context and suggest some alternatives. The context below contains one or more documents, each marked with its "Source URL".
        
        ### INSTRUCTIONS ###
        1.  For each suggestion, format it clearly using markdown bullet points.
        2.  Start with the product name in bold.
        3.  Provide a brief summary based on the 'Content'.
        4.  Create a markdown link using the 'Source URL' provided for that document.

        EXAMPLE of final output format:
        - **Millennium Falcon**: This is a great set. You can find it here: [Millennium Falcon](https://www.lego.com/en-us/product/millennium-falcon-75192)

        ### CONTEXT ###
        {context}

        ### ORIGINAL QUESTION ###
        {question}

        ### RESPONSE ###
        I couldn't find an exact match for that, but you might be interested in these related products:
        """
        PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        
        self.fallback_chain = RetrievalQA.from_chain_type(
            llm=self.llm, 
            chain_type="stuff", 
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True, 
            chain_type_kwargs={
                "prompt": PROMPT,
                "document_prompt": DOCUMENT_PROMPT
            }
        )
        logger.info("✅ Fallback suggestion chain is set up with context-aware links.")

    async def _classify_query(self, question: str) -> str:
        """Classifies the user's query."""
        prompt = f"""
        Classify the user's input as 'lego_query' or 'conversational'.
        Input: {question}
        Classification:"""
        non_streaming_llm = self.llm.with_config(configurable={"streaming": False})
        response = await non_streaming_llm.ainvoke(prompt)
        classification = response.content.strip().lower()
        if "lego_query" in classification:
            return "lego_query"
        return "conversational"

    async def ask_question_stream(self, question: str) -> AsyncGenerator[str, None]:
        """
        Classifies the query and streams the response from the appropriate chain.
        """
        classification = await self._classify_query(question)
        logger.info(f"Query classified as: {classification}")

        if classification == "lego_query":
            logger.info("Attempting direct answer with primary QA chain...")
            # We need the full result first to check for the magic string.
            # So we invoke the non-streaming version of the LLM within the chain.
            non_streaming_llm = self.llm.with_config(streaming=False)
            qa_chain_for_check = self.qa_chain.with_config(llm=non_streaming_llm)
            result = await qa_chain_for_check.ainvoke({"query": question})

            if "NO_DIRECT_ANSWER_FOUND" not in result["result"]:
                logger.info("Direct answer found. Streaming response.")
                # Now stream the response from the original streaming chain
                async for token in self.qa_chain.astream({"query": question}):
                    if 'result' in token:
                        yield token['result']
            else:
                logger.info("No direct answer. Streaming suggestions from fallback chain.")
                async for token in self.fallback_chain.astream({"query": question}):
                    if 'result' in token:
                        yield token['result']
        else:
            prompt = f"You are a friendly and helpful LEGO assistant. The user said: '{question}'. Respond in a brief, conversational manner."
            async for token in self.llm.astream(prompt):
                yield token.content

def run_data_pipeline():
    """Function to run the data processing and vector store update pipeline."""
    logger.info("--- Starting Data Pipeline Run ---")
    try:
        logger.info("Step 1: Processing newly scraped data...")
        processor = LegoDataProcessor()
        processed_docs = processor.process_scraped_data()
        if not processed_docs:
            logger.info("✅ No new or changed data found. Pipeline run complete.")
            return
        processor.save_processed_data()
        logger.info(f"Processed {len(processed_docs)} new/changed documents.")
        logger.info("\nStep 2: Initializing vector store manager...")
        vector_store_manager = LegoVectorStore()
        vector_store_manager.initialize_embeddings()
        documents = vector_store_manager.create_documents_from_processed_data(processed_docs)
        db_path = vector_store_manager.persist_directory
        if not os.path.exists(db_path) or not os.listdir(db_path):
            logger.info(f"\nStep 3: No existing vector store found. Creating new store...")
            vector_store_manager.create_vector_store(documents)
        else:
            logger.info(f"\nStep 3: Existing vector store found. Upserting documents...")
            vector_store_manager.upsert_documents(documents)
        logger.info("\n--- ✅ Data Pipeline Run Completed Successfully ---")
    except Exception as e:
        logger.critical(f"A critical error occurred in the data pipeline: {str(e)}", exc_info=True)

async def start_chat_interface_async():
    """Asynchronous version of the chat interface to work with the async router."""
    logger.info("\n--- Starting Interactive Chat Session ---")
    try:
        vector_store_manager = LegoVectorStore()
        if not os.path.exists(vector_store_manager.persist_directory):
            logger.error("Vector store not found. Please run the data pipeline first.")
            return
            
        vector_store_manager.initialize_embeddings()
        vector_store = vector_store_manager.load_existing_vector_store()
        
        chatbot = LegoRAGChatbot(vector_store)
        
        print("\n🧱 Welcome to the LEGO Expert Assistant! 🧱")
        print("Ask me anything about LEGO products. Type 'exit' or 'quit' to end.")
        
        while True:
            question = await asyncio.to_thread(input, "\n🔷 You: ")
            if question.lower() in ['exit', 'quit']:
                print("\n👋 Thanks for chatting! Happy building!")
                break
            
            full_response = ""
            async for token in chatbot.ask_question_stream(question):
                full_response += token
            print(f"\n🤖 Assistant: {full_response}")

    except Exception as e:
        logger.critical(f"A critical error occurred in the chat interface: {str(e)}", exc_info=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Lego RAG Pipeline and Chatbot")
    parser.add_argument(
        'mode', 
        choices=['pipeline', 'chat'], 
        help="Run in 'pipeline' mode to update the data, or 'chat' mode to talk to the bot."
    )
    args = parser.parse_args()

    if args.mode == 'pipeline':
        run_data_pipeline()
    elif args.mode == 'chat':
        asyncio.run(start_chat_interface_async())
