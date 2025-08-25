import json
import os
from typing import List, Dict, Any, Optional, AsyncGenerator
import asyncio
from dataclasses import dataclass
from datetime import datetime
import boto3
from botocore.exceptions import ClientError
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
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

def load_processed_docs(filename: str = "Processed_data/lego_processed_docs.json") -> List[ProcessedDocument]:
    # ... (implementation is unchanged)
    try:
        with open(filename, 'r', encoding='utf-8') as f: data = json.load(f)
        processed_docs = []
        for item in data:
            if not isinstance(item, dict) or not all(key in item for key in ['content', 'metadata', 'url', 'doc_type', 'chunk_id']): continue
            metadata = item.get('metadata', {})
            processed_docs.append(ProcessedDocument(content=item['content'], metadata=metadata, url=item['url'], doc_type=item['doc_type'], chunk_id=item['chunk_id']))
        return processed_docs
    except FileNotFoundError: return []
    except Exception as e: raise

class LegoDataProcessor:
    # ... (implementation is unchanged)
    def __init__(self, data_file: str = "scraped_data/lego_scraped_data.json"):
        self.data_file = data_file
        self.processed_docs: List[ProcessedDocument] = []
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    def load_scraped_data(self) -> List[Dict[str, Any]]:
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f: return json.load(f)
        except FileNotFoundError: return []
        except json.JSONDecodeError: raise
    def process_scraped_data(self) -> List[ProcessedDocument]:
        raw_data = self.load_scraped_data()
        if not raw_data: return []
        processed_docs = []
        for item in raw_data:
            url = item.get('url', '')
            content_data = item.get('content', {})
            doc_type = 'product' if 'product' in content_data and content_data.get('product') else 'general'
            main_text = ""
            if doc_type == 'product':
                product = content_data.get('product', {})
                features = [f"{k}: {v}" for k, v in product.items() if v]
                main_text = "Product Details: " + " | ".join(features)
            if content_data.get('text'): main_text += "\n\n" + content_data.get('text')
            chunks = self.text_splitter.split_text(main_text)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{url}_{i}"
                metadata = {'url': url, 'title': item.get('title', ''), 'doc_type': doc_type, 'chunk_id': chunk_id, 'product_info_str': json.dumps(content_data.get('product', {}))}
                processed_docs.append(ProcessedDocument(content=chunk, metadata=metadata, url=url, doc_type=doc_type, chunk_id=chunk_id))
        self.processed_docs = processed_docs
        return processed_docs
    def save_processed_data(self, filename: str = "lego_processed_docs.json"):
        if not self.processed_docs: return
        os.makedirs('Processed_data', exist_ok=True)
        data_to_save = [doc.__dict__ for doc in self.processed_docs]
        with open(f"Processed_data/{filename}", 'w', encoding='utf-8') as f: json.dump(data_to_save, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(data_to_save)} processed documents to Processed_data/{filename}")

class LegoVectorStore:
    # ... (implementation is unchanged)
    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self.persist_directory = "./Vecto_DB/chroma_db"
        self.client = chromadb.PersistentClient(path=self.persist_directory, settings=Settings(anonymized_telemetry=False))
    def initialize_embeddings(self, use_bedrock: bool = True):
        aws_access_key_id = os.getenv("aws_access_key_id")
        aws_secret_access_key = os.getenv("aws_secret_access_key")
        region_name = os.getenv("AWS_REGION", "us-east-1")
        if not aws_access_key_id or not aws_secret_access_key: raise ValueError("Missing required AWS credentials for Bedrock.")
        self.embeddings = BedrockEmbeddings(credentials_profile_name=None, region_name=region_name, model_id="amazon.titan-embed-text-v1")
        logger.info("✅ Using AWS Bedrock embeddings: amazon.titan-embed-text-v1")
    def create_documents_from_processed_data(self, processed_docs: List[ProcessedDocument]) -> List[Document]:
        documents = []
        for doc in processed_docs:
            filtered_metadata = doc.metadata.copy()
            langchain_doc = Document(page_content=doc.content, metadata=filtered_metadata)
            documents.append(langchain_doc)
        logger.info(f"Created {len(documents)} LangChain Documents")
        return documents
    def create_vector_store(self, documents: List[Document]):
        if not documents: return None
        logger.info(f"Creating new vector store with {len(documents)} documents...")
        self.vector_store = Chroma.from_documents(documents=documents, embedding=self.embeddings, ids=[doc.metadata['chunk_id'] for doc in documents], client=self.client, collection_name="lego_collection", persist_directory=self.persist_directory)
        logger.info(f"✅ Successfully created and persisted vector store at {self.persist_directory}")
        return self.vector_store
    def upsert_documents(self, documents: List[Document]):
        if not documents: return
        logger.info(f"Connecting to existing vector store to upsert {len(documents)} documents...")
        self.vector_store = Chroma(client=self.client, collection_name="lego_collection", embedding_function=self.embeddings, persist_directory=self.persist_directory)
        ids_to_upsert = [doc.metadata['chunk_id'] for doc in documents]
        self.vector_store.add_documents(documents=documents, ids=ids_to_upsert)
        logger.info(f"✅ Successfully upserted {len(documents)} documents into the vector store.")
    def load_existing_vector_store(self):
        logger.info(f"Loading existing vector store from {self.persist_directory}")
        self.vector_store = Chroma(client=self.client, collection_name="lego_collection", embedding_function=self.embeddings, persist_directory=self.persist_directory)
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
        """Setup the RAG chain with a strict prompt for factual, formatted queries."""
        # --- FIX: Simplified and more direct instruction for the link ---
        prompt_template = """
        You are a LEGO product expert. Your task is to answer questions based *only* on the provided context using clear and readable markdown formatting.
        
        ### INSTRUCTIONS ###
        1.  Carefully examine the context to find a product that is a strong match for the user's question.
        2.  If you find a strong match, you MUST format your answer in the following structure. Extract the details from the `product_info_str` JSON object in the metadata and the text.
            
            ### [Product Name from `product_info_str`]
            
            **Description:**
            [A summary from the page content, broken into a short paragraph.]
            
            **Specifications:**
            - **Set Number:** [The `product_id` from `product_info_str`]
            - **Pieces:** [The `pieces` from `product_info_str`]
            - **Price:** [The `price` and `currency` from `product_info_str`]
            
            **Link:**
            You can find more details here: [Directly insert the 'url' from the document's metadata here]

        3.  If you cannot find a strong match or if the context is missing the required details, you MUST respond with the exact phrase: "NO_DIRECT_ANSWER_FOUND"

        ### CONTEXT ###
        {context}

        ### QUESTION ###
        {question}

        ### ANSWER ###
        """
        PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        rag_llm = self.llm.with_config(configurable={"temperature": 0.0})
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=rag_llm, chain_type="stuff", retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True, chain_type_kwargs={"prompt": PROMPT}
        )
        logger.info("✅ Primary QA chain is set up with structured formatting.")

    def _setup_fallback_chain(self):
        """Setup a second RAG chain for providing helpful, formatted suggestions."""
        # --- FIX: Simplified and more direct instruction for the link ---
        prompt_template = """
        You are a helpful LEGO assistant. A direct answer for the user's query was not found.
        Your task is to look at the provided context of related items and suggest some alternatives that the user might be interested in.
        For each suggestion, format it clearly using markdown bullet points.

        ### CONTEXT ###
        {context}

        ### ORIGINAL QUESTION ###
        {question}

        ### RESPONSE ###
        I couldn't find an exact match for that, but you might be interested in these related products:
        - **[Product 1 Name]**: [Brief summary]. You can find it here: [Directly insert Product 1 URL from metadata]
        - **[Product 2 Name]**: [Brief summary]. You can find it here: [Directly insert Product 2 URL from metadata]
        - **[Product 3 Name]**: [Brief summary]. You can find it here: [Directly insert Product 3 URL from metadata]
        """
        PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
        fallback_llm = self.llm.with_config(configurable={"temperature": 0.5})
        self.fallback_chain = RetrievalQA.from_chain_type(
            llm=fallback_llm, chain_type="stuff", retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True, chain_type_kwargs={"prompt": PROMPT}
        )
        logger.info("✅ Fallback suggestion chain is set up with structured formatting.")

    async def _classify_query(self, question: str) -> str:
        # ... (implementation is unchanged)
        prompt = f"Classify the user's input as 'lego_query' or 'conversational'...\nInput: {question}\nClassification:"
        non_streaming_llm = self.llm.with_config(configurable={"streaming": False})
        response = await non_streaming_llm.ainvoke(prompt)
        classification = response.content.strip().lower()
        if "lego_query" in classification: return "lego_query"
        return "conversational"

    async def ask_question_stream(self, question: str) -> AsyncGenerator[str, None]:
        # ... (implementation is unchanged)
        classification = await self._classify_query(question)
        logger.info(f"Query classified as: {classification}")

        if classification == "lego_query":
            logger.info("Attempting direct answer with primary QA chain...")
            result = await self.qa_chain.ainvoke({"query": question})
            
            if "NO_DIRECT_ANSWER_FOUND" not in result["result"]:
                logger.info("Direct answer found. Streaming response.")
                for char in result["result"]:
                    yield char
                    await asyncio.sleep(0.01)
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
    # ... (implementation is unchanged)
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
    # ... (implementation is unchanged)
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
    # ... (implementation is unchanged)
    import argparse
    parser = argparse.ArgumentParser(description="Lego RAG Pipeline and Chatbot")
    parser.add_argument('mode', choices=['pipeline', 'chat'], help="Run in 'pipeline' mode or 'chat' mode.")
    args = parser.parse_args()
    if args.mode == 'pipeline':
        run_data_pipeline()
    elif args.mode == 'chat':
        asyncio.run(start_chat_interface_async())
