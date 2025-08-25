import json
import os
import re
from typing import List, Dict, Any, Optional, AsyncGenerator
import asyncio
from dataclasses import dataclass
import logging
import time

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains.llm import LLMChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain_aws import ChatBedrock, BedrockEmbeddings
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo
import chromadb
from chromadb.config import Settings

# --- Logging Setup ---
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- AWS Profile Configuration ---
AWS_PROFILE_NAME = "381492050009_LZ-Account-Users-AWS"
CREDENTIALS_FILE_PATH = os.path.join(os.path.dirname(__file__), 'credentials', '.env')

def setup_aws_environment():
    """Sets environment variables to point to the custom credentials file and profile."""
    if os.path.exists(CREDENTIALS_FILE_PATH):
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = CREDENTIALS_FILE_PATH
        os.environ["AWS_PROFILE"] = AWS_PROFILE_NAME
        logger.info(f"Configured to use AWS profile '{AWS_PROFILE_NAME}' from '{CREDENTIALS_FILE_PATH}'")
    else:
        logger.error(f"Credentials file not found at '{CREDENTIALS_FILE_PATH}'. Please ensure the file exists.")
        raise FileNotFoundError(f"Credentials file not found at '{CREDENTIALS_FILE_PATH}'")

class LegoDataProcessor:
    """
    Processes raw scraped data from a specific region into structured, chunked documents
    optimized for a sophisticated RAG pipeline.
    """
    def __init__(self, region: str = "en-us"):
        self.region = region
        self.data_file = f"scraped_data/{self.region}/lego_scraped_data.json"
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_scraped_data(self) -> List[Dict[str, Any]]:
        """Loads scraped data from the region-specific JSON file."""
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Scraped data file not found at {self.data_file}. No new data to process.")
            return []
        except json.JSONDecodeError:
            logger.error(f"Error: Invalid JSON format in {self.data_file}")
            return []

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        """Safely converts a value to a float, returning a default if it's None or invalid."""
        if value is None:
            return default
        try:
            return float(value)
        except (ValueError, TypeError):
            return default

    def _safe_int(self, value: Any, default: int = 0) -> int:
        """Safely converts a value to an int, returning a default if it's None or invalid."""
        if value is None:
            return default
        try:
            return int(value)
        except (ValueError, TypeError):
            return default

    def process_data(self) -> List[Document]:
        """
        Transforms raw scraped data into a list of LangChain Documents with rich,
        structured metadata ready for vector store ingestion.
        """
        raw_data = self.load_scraped_data()
        if not raw_data:
            return []
            
        all_docs = []
        for item in raw_data:
            page_type = item.get('page_type', 'unknown')
            url = item.get('url', '')
            title = item.get('title', '')
            content_data = item.get('content', {})
            
            metadata = {
                "source": url,
                "title": title,
                "page_type": page_type,
            }
            
            text_to_chunk = ""

            if page_type == 'product' and 'product_details' in content_data:
                details = content_data['product_details']
                text_to_chunk = f"Product: {details.get('product_name', title)}\n"
                text_to_chunk += f"Theme: {details.get('product_theme', 'N/A')}\n"
                text_to_chunk += f"Description: {content_data.get('main_text', '')}"

                metadata.update({
                    "product_name": details.get('product_name'),
                    "product_theme": details.get('product_theme'),
                    "price": self._safe_float(details.get('product_price')),
                    "rating": self._safe_float(details.get('customer_rating')),
                    "availability": details.get('availability', 'Unknown'),
                    "pieces": self._safe_int(details.get('pieces'))
                })
            else:
                text_to_chunk = f"Page Title: {title}\n{content_data.get('main_text', '')}"

            chunks = self.text_splitter.split_text(text_to_chunk)
            for i, chunk_content in enumerate(chunks):
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_id'] = f"{url}_{i}"
                doc = Document(page_content=chunk_content, metadata=chunk_metadata)
                all_docs.append(doc)

        logger.info(f"Processed {len(raw_data)} raw items into {len(all_docs)} chunked documents.")
        return filter_complex_metadata(all_docs)


class LegoVectorStoreManager:
    """Manages the Chroma vector store with a resumable upsert process."""
    def __init__(self, region: str = "en-us"):
        self.persist_directory = f"./Vecto_DB/{region}_chroma_db"
        self.collection_name = f"lego_{region}_collection"
        
        # --- NEW: Path for the state file to track upserted documents ---
        self.upsert_state_path = os.path.join(self.persist_directory, 'upsert_state.json')
        
        self.embeddings = BedrockEmbeddings(
            credentials_profile_name=AWS_PROFILE_NAME,
            region_name="us-east-1",
            model_id="amazon.titan-embed-text-v1"
        )
        
        self.client = chromadb.PersistentClient(path=self.persist_directory, settings=Settings(anonymized_telemetry=False))
        self.vector_store = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        logger.info(f"Vector store manager initialized for region '{region}'.")

    # --- NEW: Method to load the IDs of already processed chunks ---
    def _load_upsert_state(self) -> set:
        """Loads the set of successfully upserted chunk IDs from the state file."""
        try:
            with open(self.upsert_state_path, 'r', encoding='utf-8') as f:
                processed_ids = set(json.load(f))
                logger.info(f"Loaded {len(processed_ids)} processed chunk IDs from state file.")
                return processed_ids
        except (FileNotFoundError, json.JSONDecodeError):
            logger.info("Upsert state file not found or invalid. Starting fresh.")
            return set()

    # --- NEW: Method to save the updated list of processed chunk IDs ---
    def _save_upsert_state(self, processed_ids: set):
        """Saves the complete set of processed chunk IDs to the state file."""
        os.makedirs(self.persist_directory, exist_ok=True)
        with open(self.upsert_state_path, 'w', encoding='utf-8') as f:
            json.dump(list(processed_ids), f, indent=2)

    # --- ENHANCED: upsert_documents now supports resuming ---
    def upsert_documents(self, documents: List[Document], batch_size: int = 500):
        """
        Updates or inserts documents into the vector store in batches, skipping already
        processed documents to allow for resuming.
        """
        if not documents:
            logger.warning("No documents provided for upsert.")
            return

        processed_ids = self._load_upsert_state()
        
        # Filter out documents that have already been processed
        docs_to_process = [
            doc for doc in documents if doc.metadata.get('chunk_id') not in processed_ids
        ]

        total_docs_to_process = len(docs_to_process)
        if total_docs_to_process == 0:
            logger.info("✅ All documents have already been processed. Nothing to do.")
            return

        logger.info(f"Starting upsert process for {total_docs_to_process} new/updated documents in batches of {batch_size}...")
        
        for i in range(0, total_docs_to_process, batch_size):
            batch = docs_to_process[i : i + batch_size]
            batch_ids = [doc.metadata['chunk_id'] for doc in batch]
            
            start_time = time.time()
            logger.info(f"  -> Upserting batch {i//batch_size + 1}/{(total_docs_to_process + batch_size - 1)//batch_size} "
                        f"({len(batch)} documents)...")
            
            try:
                self.vector_store.add_documents(documents=batch, ids=batch_ids)
                
                # If successful, update the state
                processed_ids.update(batch_ids)
                self._save_upsert_state(processed_ids)
                
                end_time = time.time()
                logger.info(f"  -> Batch completed and state saved in {end_time - start_time:.2f} seconds.")
            except Exception as e:
                logger.error(f"  -> An error occurred during batch upsert: {e}")
                logger.error("  -> The pipeline will stop. Rerun to resume from the last saved state.")
                raise # Stop the process on error

        logger.info(f"Successfully upserted all {total_docs_to_process} new documents.")


class LegoRAGSystem:
    """
    An advanced RAG system that handles various query types, manages conversation
    history, and provides context-aware, accurate responses with source links.
    """
    def __init__(self, vector_store: Chroma):
        self.vector_store = vector_store
        
        self.llm = ChatBedrock(
            credentials_profile_name=AWS_PROFILE_NAME,
            region_name="us-east-1",
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            model_kwargs={"max_tokens": 2048, "temperature": 0.2},
            streaming=True
        )
        
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.conversational_qa_chain = self._setup_conversational_chain()

    def _setup_conversational_chain(self):
        """Sets up the main conversational chain with memory and custom prompts."""
        
        condense_question_prompt = PromptTemplate.from_template(
            """Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question, in its original language.
            Chat History:
            {chat_history}
            Follow Up Input: {question}
            Standalone question:"""
        )
        question_generator = LLMChain(llm=self.llm, prompt=condense_question_prompt)

        qa_prompt = ChatPromptTemplate.from_template(
            """You are a helpful and enthusiastic LEGO expert assistant. Your goal is to provide accurate, detailed, and friendly answers based ONLY on the provided context.

            ### INSTRUCTIONS ###
            1.  Analyze the user's question and the provided context carefully.
            2.  If the context contains a direct answer (e.g., specific product details), format it clearly using Markdown. Include specifications like price, piece count, and availability if present.
            3.  **ALWAYS include a clickable Markdown link to the product or page using the 'source' from the metadata.** Example: [Product Name]({source})
            4.  If the context does not contain a direct answer but has related products, present them as helpful suggestions.
            5.  If the context is empty or irrelevant, politely state that you couldn't find the information and ask if they need help with something else.
            6.  For general conversation (e.g., "hello", "who are you?"), respond naturally and friendly. You are a LEGO assistant.

            ### CONTEXT ###
            {context}

            ### QUESTION ###
            {question}

            ### ANSWER ###
            """
        )
        doc_chain = StuffDocumentsChain(llm_chain=LLMChain(llm=self.llm, prompt=qa_prompt), document_variable_name="context")

        return ConversationalRetrievalChain(
            retriever=self._get_self_query_retriever(),
            question_generator=question_generator,
            combine_docs_chain=doc_chain,
            return_source_documents=True
        )

    def _get_self_query_retriever(self):
        """
        Sets up the self-querying retriever to handle metadata-based questions
        (e.g., filtering by price, rating, or theme).
        """
        metadata_field_info = [
            AttributeInfo(name="page_type", description="The type of the page, e.g., 'product', 'service', 'about-us'.", type="string"),
            AttributeInfo(name="product_name", description="The name of the LEGO product.", type="string"),
            AttributeInfo(name="product_theme", description="The theme or category of the LEGO product, e.g., 'Star Wars', 'Technic'.", type="string"),
            AttributeInfo(name="price", description="The price of the product in USD.", type="float"),
            AttributeInfo(name="rating", description="The customer rating of the product, from 0.0 to 5.0.", type="float"),
            AttributeInfo(name="pieces", description="The number of pieces in the LEGO set.", type="integer"),
        ]
        document_content_description = "Contains details and descriptions about LEGO products and informational pages."
        
        return SelfQueryRetriever.from_llm(
            self.llm,
            self.vector_store,
            document_content_description,
            metadata_field_info,
            verbose=True,
            search_kwargs={"k": 5}
        )

    async def ask_question(self, question: str) -> AsyncGenerator[str, None]:
        """Processes a user's question and streams the response."""
        
        small_talk = {
            "hi": "Hello! How can I help you with your LEGO questions today?",
            "hello": "Hello! How can I help you with your LEGO questions today?",
            "who are you": "I'm a LEGO expert assistant, here to help you find information about products, themes, and more!",
            "what can you do": "I can help you find details about specific LEGO sets, recommend products based on your criteria (like price or theme), and answer questions about LEGO policies. What are you looking for?"
        }
        if question.lower().strip() in small_talk:
            for char in small_talk[question.lower().strip()]:
                yield char
                await asyncio.sleep(0.01)
            return

        async for token in self.conversational_qa_chain.astream({"question": question, "chat_history": self.memory.chat_memory.messages}):
            if "answer" in token:
                yield token["answer"]


def run_data_pipeline(region="en-us"):
    """Function to run the full data processing and vector store update pipeline."""
    logger.info(f"--- Starting Data Pipeline Run for region: {region} ---")
    try:
        processor = LegoDataProcessor(region=region)
        documents = processor.process_data()
        
        if not documents:
            logger.info("✅ No data found to process. Pipeline run complete.")
            return

        vector_store_manager = LegoVectorStoreManager(region=region)
        vector_store_manager.upsert_documents(documents)
        
        logger.info(f"--- ✅ Data Pipeline Run for region '{region}' Completed Successfully ---")
    except Exception as e:
        logger.critical(f"A critical error occurred in the data pipeline: {e}", exc_info=True)


async def start_chat_interface(region="en-us"):
    """Initializes the RAG system and starts the interactive chat session."""
    logger.info(f"\n--- Initializing Chat Session for region: {region} ---")
    try:
        vector_store_manager = LegoVectorStoreManager(region=region)
        rag_system = LegoRAGSystem(vector_store_manager.vector_store)
        
        print("\n🧱 Welcome to the LEGO Expert Assistant! 🧱")
        print("I can help you find products, get recommendations, and more.")
        print("Try asking: 'Show me Star Wars sets under $100' or 'Is the Millennium Falcon in stock?'")
        print("Type 'exit' or 'quit' to end.")
        
        while True:
            question = await asyncio.to_thread(input, "\n🔷 You: ")
            if question.lower() in ['exit', 'quit']:
                print("\n👋 Thanks for chatting! Happy building!")
                break
            
            print("\n🤖 Assistant: ", end="", flush=True)
            async for token in rag_system.ask_question(question):
                print(token, end="", flush=True)
            print()

    except Exception as e:
        logger.critical(f"A critical error occurred in the chat interface: {e}", exc_info=True)


if __name__ == "__main__":
    # This must be called before any AWS clients are initialized.
    setup_aws_environment() 

    import argparse
    parser = argparse.ArgumentParser(description="Lego RAG Pipeline and Chatbot")
    parser.add_argument(
        'mode', 
        choices=['pipeline', 'chat'], 
        help="Run in 'pipeline' mode to update the data, or 'chat' mode to talk to the bot."
    )
    parser.add_argument(
        '--region',
        type=str,
        default="en-us",
        help="The region to process data for or chat with (e.g., 'en-us', 'en-in')."
    )
    args = parser.parse_args()

    if args.mode == 'pipeline':
        run_data_pipeline(region=args.region)
    elif args.mode == 'chat':
        asyncio.run(start_chat_interface(region=args.region))
