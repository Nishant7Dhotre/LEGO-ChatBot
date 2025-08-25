import asyncio
import logging
from logging.handlers import QueueHandler
import queue
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import uvicorn
from typing import Optional

# Import your existing modules and classes
from lego_crawler import LegoWebCrawler
from lego_rag_pipeline import run_data_pipeline, LegoRAGChatbot, LegoVectorStore

# --- Application State Management ---
app_state = {
    "status": "Idle",  # Can be "Idle", "Scraping", "Updating DB"
    "last_updated": "Never",
    "last_run_log": "No runs yet."
}

# --- Live Logging Setup ---
log_queue = asyncio.Queue()

class WebSocketLogHandler(logging.Handler):
    def __init__(self, queue: asyncio.Queue):
        super().__init__()
        self.queue = queue

    def emit(self, record):
        msg = self.format(record)
        try:
            self.queue.put_nowait(msg)
        except asyncio.QueueFull:
            pass

logger = logging.getLogger()
logger.setLevel(logging.INFO)
if not any(isinstance(h, WebSocketLogHandler) for h in logger.handlers):
    ws_handler = WebSocketLogHandler(log_queue)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ws_handler.setFormatter(formatter)
    logger.addHandler(ws_handler)


# --- FastAPI Application Setup ---
app = FastAPI(title="LEGO RAG Pipeline API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- NEW: Granular Background Tasks ---
async def run_scraper_only():
    """Runs only the web scraping part of the pipeline."""
    try:
        app_state["status"] = "Scraping"
        logger.info("Starting the web crawler...")
        crawler = LegoWebCrawler(config_path='./config/crawler_config.json')
        await crawler.crawl_website()
        logger.info("Web crawler finished.")
        app_state["status"] = "Idle"
        app_state["last_run_log"] = "Scraping completed successfully."
    except Exception as e:
        logger.error(f"An error occurred during scraping: {e}", exc_info=True)
        app_state["status"] = "Error"
        app_state["last_run_log"] = f"Scraping failed with error: {e}"

async def run_rag_update_only():
    """Runs only the RAG pipeline update part."""
    try:
        app_state["status"] = "Updating DB"
        logger.info("Starting the RAG data pipeline...")
        run_data_pipeline()
        logger.info("RAG data pipeline finished.")
        app_state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        app_state["status"] = "Idle"
        app_state["last_run_log"] = "RAG pipeline update completed successfully."
    except Exception as e:
        logger.error(f"An error occurred during the RAG update: {e}", exc_info=True)
        app_state["status"] = "Error"
        app_state["last_run_log"] = f"RAG update failed with error: {e}"

async def run_full_pipeline():
    """Chains the scraper and the RAG pipeline."""
    await run_scraper_only()
    # If scraping didn't result in an error, proceed to update the DB
    if app_state["status"] != "Error":
        await run_rag_update_only()
    logger.info("Full pipeline update process completed.")


# --- API Endpoints ---

@app.get("/api/status")
async def get_status():
    return app_state

@app.post("/api/run-pipeline")
async def trigger_full_pipeline(background_tasks: BackgroundTasks):
    if app_state["status"] != "Idle":
        return {"status": "error", "message": "A task is already running."}
    background_tasks.add_task(run_full_pipeline)
    return {"status": "success", "message": "Full pipeline run started."}

@app.post("/api/run-scraper")
async def trigger_scraper(background_tasks: BackgroundTasks):
    if app_state["status"] != "Idle":
        return {"status": "error", "message": "A task is already running."}
    background_tasks.add_task(run_scraper_only)
    return {"status": "success", "message": "Scraper run started."}

@app.post("/api/run-rag-update")
async def trigger_rag_update(background_tasks: BackgroundTasks):
    if app_state["status"] != "Idle":
        return {"status": "error", "message": "A task is already running."}
    background_tasks.add_task(run_rag_update_only)
    return {"status": "success", "message": "RAG DB update started."}


@app.websocket("/ws/logs")
async def websocket_logs(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            log_message = await log_queue.get()
            await websocket.send_text(log_message)
            log_queue.task_done()
    except WebSocketDisconnect:
        logger.info("Log viewer client disconnected.")
    except Exception as e:
        logger.error(f"Error in log websocket: {e}")

# --- Chatbot Initialization and WebSocket ---
chatbot: Optional[LegoRAGChatbot] = None

@app.on_event("startup")
def startup_event():
    global chatbot
    logger.info("Server starting up... Initializing chatbot.")
    try:
        vector_store_manager = LegoVectorStore()
        vector_store_manager.initialize_embeddings()
        vector_store = vector_store_manager.load_existing_vector_store()
        if vector_store:
            chatbot = LegoRAGChatbot(vector_store)
            logger.info("✅ Chatbot initialized successfully.")
        else:
            logger.warning("Could not load vector store. Chatbot is NOT available.")
    except Exception as e:
        logger.error(f"FATAL: Could not initialize chatbot on startup: {e}", exc_info=True)


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    if not chatbot:
        await websocket.send_text("Error: Chatbot is not available. Please run the data pipeline first.")
        await websocket.close()
        return
        
    try:
        while True:
            question = await websocket.receive_text()
            async for token in chatbot.ask_question_stream(question):
                await websocket.send_text(token)
            await websocket.send_text("[END_OF_STREAM]")
    except WebSocketDisconnect:
        logger.info("Chat client disconnected.")
    except Exception as e:
        logger.error(f"Error in chat websocket: {e}", exc_info=True)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
