from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import json
import os
from datetime import datetime
import logging
import boto3
from botocore.exceptions import ClientError, TokenRetrievalError
from dotenv import load_dotenv
from contextlib import asynccontextmanager


# Load .env
# Explicit .env file path
env_path = os.path.join(os.path.dirname(__file__), 'credentials/.env')
load_dotenv(dotenv_path=env_path)
print("env_path=", env_path)

# Import our custom classes
from lego_rag_pipeline import LegoDataProcessor, LegoVectorStore, LegoRAGChatbot, load_processed_docs

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting LEGO RAG Chatbot API...")
    initialize_chatbot()
    yield

app = FastAPI(title="LEGO RAG Chatbot API", version="1.0.0", lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    session_id: str
    timestamp: str

class ProductRecommendationRequest(BaseModel):
    query: str
    age_range: Optional[str] = None
    theme: Optional[str] = None
    max_results: Optional[int] = 5

class ProductRecommendationResponse(BaseModel):
    recommendations: List[Dict[str, Any]]
    query: str
    timestamp: str

class CrawlRequest(BaseModel):
    max_pages: Optional[int] = 100
    recrawl: Optional[bool] = False

class SystemStatus(BaseModel):
    status: str
    vector_store_size: int
    last_crawl: Optional[str] = None
    last_update: Optional[str] = None
    aws_status: str

# Global variables
chatbot = None
vector_store_manager = None
crawl_status = {"status": "idle", "progress": 0, "message": ""}

def check_aws_credentials():
    """Check if AWS credentials are properly configured from .env file"""
    try:
        aws_access_key_id = os.getenv("aws_access_key_id")
        aws_secret_access_key = os.getenv("aws_secret_access_key")
        region_name = os.getenv("AWS_REGION", "us-east-1")
        
        if not aws_access_key_id or not aws_secret_access_key:
            logger.error("Missing AWS credentials in .env file")
            return False
            
        credentials = {
            "aws_access_key_id": aws_access_key_id,
            "aws_secret_access_key": aws_secret_access_key,
            "region_name": region_name,
        }
        
        aws_session_token = os.getenv("aws_session_token")
        if aws_session_token:
            credentials["aws_session_token"] = aws_session_token
        
        bedrock_client = boto3.client('bedrock', **credentials)
        bedrock_client.list_foundation_models()
        
        bedrock_runtime_client = boto3.client('bedrock-runtime', **credentials)
        
        logger.info("✅ AWS Bedrock connection successful")
        return True
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'UnauthorizedOperation':
            logger.error("❌ AWS Bedrock access denied. Please check your IAM permissions.")
        elif error_code == 'InvalidUserID.NotFound':
            logger.error("❌ AWS credentials are invalid.")
        else:
            logger.error(f"❌ AWS Bedrock ClientError: {str(e)}")
        return False
    except TokenRetrievalError as e:
        logger.error(f"❌ AWS token retrieval failed: {str(e)}")
        return False
    except Exception as e:
        logger.error(f"❌ AWS Bedrock connection failed: {str(e)}")
        return False

def initialize_chatbot():
    """Initialize the chatbot by loading existing vector store or setting up for later creation"""
    global chatbot, vector_store_manager
    
    try:
        if not os.path.exists(".env"):
            logger.warning("No .env file found. Please create a .env file with your AWS credentials.")
            return False
        
        if not check_aws_credentials():
            logger.error("AWS credentials not configured properly.")
            return False
        
        vector_store_manager = LegoVectorStore()
        vector_store_manager.initialize_embeddings(use_bedrock=True)
        
        vector_store = None
        store_type = None
        if os.path.exists("./chroma_db"):
            store_type = "chroma"
            vector_store = vector_store_manager.load_existing_vector_store(store_type="chroma")
        elif os.path.exists("./faiss_db"):
            store_type = "faiss"
            vector_store = vector_store_manager.load_existing_vector_store(store_type="faiss")
        
        if vector_store:
            if os.path.exists("lego_processed_docs.json"):
                processed_docs = load_processed_docs("lego_processed_docs.json")
                documents = vector_store_manager.create_documents_from_processed_data(processed_docs)
                logger.info(f"✅ Loaded {len(documents)} documents from existing vector store ({store_type})")
            else:
                logger.warning("No processed data found despite existing vector store.")
                return False
            
            chatbot = LegoRAGChatbot(vector_store)
            logger.info(f"✅ Chatbot initialized successfully with {len(documents)} documents")
            return True
        else:
            logger.info("No existing vector store found. Admin must create vector database.")
            return False
            
    except Exception as e:
        logger.error(f"❌ Failed to initialize chatbot: {str(e)}")
        return False

@app.get("/", response_class=HTMLResponse)
async def get_chat_interface():
    """Serve the chat interface with admin tab"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>LEGO RAG Chatbot</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
            .container { max-width: 1000px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .header { text-align: center; color: #d50000; margin-bottom: 30px; }
            .tabs { display: flex; margin-bottom: 20px; border-bottom: 2px solid #ddd; }
            .tab { padding: 10px 20px; cursor: pointer; background: #f8f9fa; border: 1px solid #ddd; border-bottom: none; margin-right: 5px; }
            .tab.active { background: white; border-bottom: 2px solid white; margin-bottom: -2px; }
            .tab-content { display: none; }
            .tab-content.active { display: block; }
            .status-indicator { padding: 10px; margin-bottom: 20px; border-radius: 5px; text-align: center; font-weight: bold; }
            .status-ok { background-color: #d4edda; color: #155724; }
            .status-error { background-color: #f8d7da; color: #721c24; }
            .status-warning { background-color: #fff3cd; color: #856404; }
            .chat-container { height: 400px; overflow-y: auto; border: 1px solid #ddd; padding: 15px; margin-bottom: 20px; background-color: #fafafa; }
            .message { margin: 10px 0; padding: 10px; border-radius: 5px; }
            .user-message { background-color: #e3f2fd; text-align: right; }
            .bot-message { background-color: #f3e5f5; }
            .input-group { display: flex; gap: 10px; margin-bottom: 10px; }
            .input-group input { flex: 1; padding: 10px; border: 1px solid #ddd; border-radius: 5px; }
            .input-group button { padding: 10px 20px; background-color: #d50000; color: white; border: none; border-radius: 5px; cursor: pointer; }
            .input-group button:hover { background-color: #b71c1c; }
            .input-group button:disabled { background-color: #ccc; cursor: not-allowed; }
            .sources { margin-top: 10px; font-size: 0.9em; color: #666; }
            .source-item { margin: 5px 0; padding: 5px; background-color: #f0f0f0; border-radius: 3px; }
            .admin-section { background-color: #f8f9fa; padding: 15px; margin: 10px 0; border-radius: 5px; border: 1px solid #ddd; }
            .admin-buttons { display: flex; gap: 10px; flex-wrap: wrap; }
            .admin-button { padding: 10px 15px; border: none; border-radius: 5px; cursor: pointer; font-weight: bold; }
            .admin-button.crawl { background-color: #ff6f00; color: white; }
            .admin-button.status { background-color: #2e7d32; color: white; }
            .admin-button.danger { background-color: #d32f2f; color: white; }
            .admin-button.create { background-color: #0288d1; color: white; }
            .progress-bar { width: 100%; height: 20px; background-color: #f0f0f0; border-radius: 10px; overflow: hidden; margin: 10px 0; }
            .progress-fill { height: 100%; background-color: #4caf50; transition: width 0.3s ease; }
            .not-ready-message { background-color: #fff3cd; color: #856404; padding: 15px; border-radius: 5px; margin-bottom: 20px; }
            .env-info { background-color: #fff3cd; color: #856404; padding: 10px; border-radius: 5px; margin-bottom: 20px; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🧱 LEGO RAG Chatbot</h1>
                <p>Your AI assistant for LEGO products, themes, and building techniques</p>
            </div>
            
            <div class="env-info">
                <strong>Note:</strong> This application uses a .env file for AWS credentials. Make sure your .env file contains:
                <br>• aws_access_key_id=your_access_key
                <br>• aws_secret_access_key=your_secret_key
                <br>• AWS_REGION=us-east-1 (or your preferred region)
            </div>
            
            <div class="tabs">
                <div class="tab active" onclick="showTab('chat')">Chat</div>
                <div class="tab" onclick="showTab('admin')">Admin</div>
            </div>
            
            <!-- Chat Tab -->
            <div id="chat" class="tab-content active">
                <div id="statusIndicator" class="status-indicator">
                    Checking system status...
                </div>
                
                <div id="notReadyMessage" class="not-ready-message" style="display: none;">
                    <strong>System Not Ready:</strong> The vector database is not initialized. Please go to the Admin tab to create the vector database or contact your administrator.
                </div>
                
                <div class="chat-container" id="chatContainer">
                    <div class="message bot-message">
                        <strong>LEGO Assistant:</strong> Hi! I'm your LEGO expert assistant powered by AWS Bedrock. I can help you with:
                        <ul>
                            <li>Finding the perfect LEGO sets for any age or interest</li>
                            <li>Information about LEGO themes and products</li>
                            <li>Building techniques and tips</li>
                            <li>Pricing and availability</li>
                            <li>General LEGO knowledge</li>
                        </ul>
                        What would you like to know?
                    </div>
                </div>
                
                <div class="input-group">
                    <input type="text" id="questionInput" placeholder="Ask me about LEGO..." onkeypress="handleKeyPress(event)">
                    <button id="sendButton" onclick="sendMessage()">Send</button>
                </div>
                
                <div class="input-group" style="justify-content: center;">
                    <button onclick="getRecommendations()" class="admin-button crawl">
                        Get Product Recommendations
                    </button>
                </div>
            </div>
            
            <!-- Admin Tab -->
            <div id="admin" class="tab-content">
                <div class="admin-section">
                    <h3>🔧 System Management</h3>
                    <div class="admin-buttons">
                        <button onclick="getSystemStatus()" class="admin-button status">Check System Status</button>
                        <button onclick="checkAWSConnection()" class="admin-button status">Test AWS Connection</button>
                    </div>
                    <div id="systemStatusDisplay" style="margin-top: 10px; padding: 10px; background-color: #f0f0f0; border-radius: 5px; display: none;"></div>
                </div>
                
                <div class="admin-section">
                    <h3>🕸️ Web Crawling</h3>
                    <p>Crawl the LEGO website to gather data for the knowledge base.</p>
                    <div class="admin-buttons">
                        <button onclick="startCrawling()" class="admin-button crawl">Crawl LEGO Website</button>
                        <button onclick="getCrawlStatus()" class="admin-button status">Check Crawl Status</button>
                    </div>
                    <div id="crawlStatusDisplay" style="margin-top: 10px; padding: 10px; background-color: #f0f0f0; border-radius: 5px; display: none;"></div>
                    <div id="crawlProgress" style="display: none;">
                        <div class="progress-bar">
                            <div class="progress-fill" id="progressFill" style="width: 0%;"></div>
                        </div>
                        <p id="progressText">Preparing...</p>
                    </div>
                </div>
                
                <div class="admin-section">
                    <h3>📊 Vector Database Management</h3>
                    <p>Create or overwrite the vector database from processed data.</p>
                    <div class="admin-buttons">
                        <button onclick="createVectorStore()" class="admin-button create">Create/Overwrite Vector Database</button>
                        <button onclick="reinitializeChatbot()" class="admin-button status">Reinitialize Chatbot</button>
                    </div>
                </div>
                
                <div class="admin-section">
                    <h3>⚙️ Configuration</h3>
                    <p>Current configuration and environment status.</p>
                    <div class="admin-buttons">
                        <button onclick="checkEnvironment()" class="admin-button status">Check Environment</button>
                        <button onclick="showLogs()" class="admin-button status">View Logs</button>
                    </div>
                    <div id="environmentStatus" style="margin-top: 10px; padding: 10px; background-color: #f0f0f0; border-radius: 5px; display: none;"></div>
                </div>
                
                <div class="admin-section">
                    <h3>🔴 Danger Zone</h3>
                    <p>These actions will affect the system operation.</p>
                    <div class="admin-buttons">
                        <button onclick="clearVectorStore()" class="admin-button danger">Clear Vector Database</button>
                        <button onclick="resetSystem()" class="admin-button danger">Reset System</button>
                    </div>
                </div>
            </div>
        </div>

        <script>
            let systemReady = false;
            let crawlInterval = null;
            
            window.addEventListener('load', function() {
                checkSystemStatus();
            });
            
            function showTab(tabName) {
                const contents = document.querySelectorAll('.tab-content');
                contents.forEach(content => content.classList.remove('active'));
                
                const tabs = document.querySelectorAll('.tab');
                tabs.forEach(tab => tab.classList.remove('active'));
                
                document.getElementById(tabName).classList.add('active');
                event.target.classList.add('active');
                
                if (tabName === 'admin') {
                    getSystemStatus();
                }
            }
            
            async function checkSystemStatus() {
                try {
                    const response = await fetch('/status');
                    const data = await response.json();
                    
                    const statusIndicator = document.getElementById('statusIndicator');
                    const notReadyMessage = document.getElementById('notReadyMessage');
                    
                    if (data.status === 'running' && data.aws_status === 'connected') {
                        statusIndicator.className = 'status-indicator status-ok';
                        statusIndicator.textContent = `✅ System Ready - ${data.vector_store_size} documents loaded`;
                        notReadyMessage.style.display = 'none';
                        systemReady = true;
                    } else if (data.aws_status === 'disconnected') {
                        statusIndicator.className = 'status-indicator status-error';
                        statusIndicator.textContent = '❌ AWS Connection Failed - Check .env file';
                        notReadyMessage.style.display = 'block';
                        systemReady = false;
                    } else {
                        statusIndicator.className = 'status-indicator status-warning';
                        statusIndicator.textContent = '⚠️ Vector Database Not Initialized - Go to Admin tab to create';
                        notReadyMessage.style.display = 'block';
                        systemReady = false;
                    }
                    
                } catch (error) {
                    const statusIndicator = document.getElementById('statusIndicator');
                    statusIndicator.className = 'status-indicator status-error';
                    statusIndicator.textContent = '❌ Cannot connect to server';
                    notReadyMessage.style.display = 'block';
                    systemReady = false;
                }
            }
            
            async function sendMessage() {
                const input = document.getElementById('questionInput');
                const sendButton = document.getElementById('sendButton');
                const question = input.value.trim();
                
                if (!question) return;
                
                if (!systemReady) {
                    alert('The vector database is not initialized. Please go to the Admin tab to create the vector database or contact your administrator.');
                    return;
                }
                
                addMessage('user', question);
                input.value = '';
                
                sendButton.disabled = true;
                sendButton.textContent = 'Sending...';
                
                addMessage('bot', 'Thinking...', true);
                
                try {
                    const response = await fetch('/chat', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ question: question })
                    });
                    
                    const data = await response.json();
                    
                    removeLastMessage();
                    
                    if (response.ok) {
                        addMessage('bot', data.answer, false, data.sources);
                    } else {
                        addMessage('bot', `Error: ${data.detail || 'Unknown error occurred'}`);
                    }
                    
                } catch (error) {
                    removeLastMessage();
                    addMessage('bot', `Sorry, I encountered an error: ${error.message}`);
                } finally {
                    sendButton.disabled = false;
                    sendButton.textContent = 'Send';
                }
            }
            
            function addMessage(sender, message, isLoading = false, sources = []) {
                const chatContainer = document.getElementById('chatContainer');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${sender}-message`;
                
                if (isLoading) {
                    messageDiv.id = 'loading-message';
                }
                
                let sourcesHtml = '';
                if (sources && sources.length > 0) {
                    sourcesHtml = '<div class="sources"><strong>Sources:</strong>';
                    sources.forEach(source => {
                        sourcesHtml += `<div class="source-item">${source.content}</div>`;
                    });
                    sourcesHtml += '</div>';
                }
                
                messageDiv.innerHTML = `
                    <strong>${sender === 'user' ? 'You' : 'LEGO Assistant'}:</strong> 
                    ${message}
                    ${sourcesHtml}
                `;
                
                chatContainer.appendChild(messageDiv);
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
            
            function removeLastMessage() {
                const loadingMessage = document.getElementById('loading-message');
                if (loadingMessage) {
                    loadingMessage.remove();
                }
            }
            
            function handleKeyPress(event) {
                if (event.key === 'Enter') {
                    sendMessage();
                }
            }
            
            async function getRecommendations() {
                if (!systemReady) {
                    alert('The vector database is not initialized. Please go to the Admin tab to create the vector database or contact your administrator.');
                    return;
                }
                
                const query = prompt('What type of LEGO set are you looking for?');
                if (!query) return;
                
                const ageRange = prompt('Age range (optional, e.g., "8-12"):');
                const theme = prompt('Preferred theme (optional, e.g., "Star Wars"):');
                
                try {
                    const response = await fetch('/recommendations', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            query: query,
                            age_range: ageRange || null,
                            theme: theme || null
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        let recommendationText = `Here are some LEGO recommendations for "${query}":`;
                        data.recommendations.slice(0, 3).forEach((rec, index) => {
                            recommendationText += `\n\n${index + 1}. ${rec.content}`;
                        });
                        
                        addMessage('bot', recommendationText);
                    } else {
                        addMessage('bot', `Error getting recommendations: ${data.detail}`);
                    }
                    
                } catch (error) {
                    addMessage('bot', `Sorry, I could not get recommendations: ${error.message}`);
                }
            }
            
            async function getSystemStatus() {
                try {
                    const response = await fetch('/status');
                    const data = await response.json();
                    
                    const statusDisplay = document.getElementById('systemStatusDisplay');
                    statusDisplay.style.display = 'block';
                    statusDisplay.innerHTML = `
                        <strong>System Status:</strong><br>
                        • Status: ${data.status}<br>
                        • AWS Status: ${data.aws_status}<br>
                        • Vector Store Size: ${data.vector_store_size} documents<br>
                        • Last Update: ${data.last_update || 'Never'}
                    `;
                    
                    checkSystemStatus();
                } catch (error) {
                    alert('Error checking system status: ' + error.message);
                }
            }
            
            async function checkAWSConnection() {
                try {
                    const response = await fetch('/health');
                    const data = await response.json();
                    
                    const statusDisplay = document.getElementById('systemStatusDisplay');
                    statusDisplay.style.display = 'block';
                    statusDisplay.innerHTML = `
                        <strong>AWS Connection Status:</strong><br>
                        • Status: ${data.status}<br>
                        • AWS Bedrock: ${data.aws_bedrock}<br>
                        • .env File: ${data.env_file}<br>
                        • Timestamp: ${data.timestamp}
                    `;
                    
                } catch (error) {
                    alert('Error checking AWS connection: ' + error.message);
                }
            }
            
            async function startCrawling() {
                const maxPages = prompt('Maximum pages to crawl (default: 100):') || '100';
                const recrawl = confirm('Force recrawl existing data?');
                
                try {
                    const response = await fetch('/crawl', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            max_pages: parseInt(maxPages),
                            recrawl: recrawl
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        alert('Crawling started! Monitor progress in the status section.');
                        startCrawlMonitoring();
                    } else {
                        alert('Error starting crawl: ' + data.detail);
                    }
                    
                } catch (error) {
                    alert('Error starting crawl: ' + error.message);
                }
            }
            
            async function createVectorStore() {
                if (!confirm('This will create or overwrite the vector database. Continue?')) return;
                
                try {
                    const response = await fetch('/admin/create-vector-store', {
                        method: 'POST'
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        alert('Vector store created successfully! Reinitializing chatbot...');
                        await reinitializeChatbot();
                    } else {
                        alert('Error creating vector store: ' + data.detail);
                    }
                    
                } catch (error) {
                    alert('Error creating vector store: ' + error.message);
                }
            }
            
            function startCrawlMonitoring() {
                const progressDiv = document.getElementById('crawlProgress');
                progressDiv.style.display = 'block';
                
                crawlInterval = setInterval(async () => {
                    try {
                        const response = await fetch('/crawl/status');
                        const data = await response.json();
                        
                        const progressFill = document.getElementById('progressFill');
                        const progressText = document.getElementById('progressText');
                        
                        progressFill.style.width = data.progress + '%';
                        progressText.textContent = data.message;
                        
                        if (data.status === 'completed' || data.status === 'error') {
                            clearInterval(crawlInterval);
                            setTimeout(() => {
                                progressDiv.style.display = 'none';
                                checkSystemStatus();
                            }, 3000);
                        }
                        
                    } catch (error) {
                        clearInterval(crawlInterval);
                        progressDiv.style.display = 'none';
                        alert('Error monitoring crawl status: ' + error.message);
                    }
                }, 2000);
            }
            
            async function getCrawlStatus() {
                try {
                    const response = await fetch('/crawl/status');
                    const data = await response.json();
                    
                    const statusDisplay = document.getElementById('crawlStatusDisplay');
                    statusDisplay.style.display = 'block';
                    statusDisplay.innerHTML = `
                        <strong>Crawl Status:</strong><br>
                        • Status: ${data.status}<br>
                        • Progress: ${data.progress}%<br>
                        • Message: ${data.message}
                    `;
                    
                } catch (error) {
                    alert('Error checking crawl status: ' + error.message);
                }
            }
            
            async function reinitializeChatbot() {
                try {
                    const response = await fetch('/admin/reinitialize', {
                        method: 'POST'
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        alert('Chatbot reinitialized successfully!');
                        checkSystemStatus();
                    } else {
                        alert('Error reinitializing chatbot: ' + data.detail);
                    }
                    
                } catch (error) {
                    alert('Error reinitializing chatbot: ' + error.message);
                }
            }
            
            async function checkEnvironment() {
                try {
                    const response = await fetch('/admin/environment');
                    const data = await response.json();
                    
                    const statusDisplay = document.getElementById('environmentStatus');
                    statusDisplay.style.display = 'block';
                    statusDisplay.innerHTML = `
                        <strong>Environment Status:</strong><br>
                        • .env File: ${data.env_file_exists ? 'Found' : 'Missing'}<br>
                        • AWS Credentials: ${data.aws_configured ? 'Configured' : 'Not configured'}<br>
                        • Processed Data: ${data.processed_data_exists ? 'Available' : 'Missing'}<br>
                        • Vector Store: ${data.vector_store_exists ? 'Available' : 'Not created'}
                    `;
                    
                } catch (error) {
                    alert('Error checking environment: ' + error.message);
                }
            }
            
            async function showLogs() {
                try {
                    const response = await fetch('/admin/logs');
                    const data = await response.json();
                    
                    const logWindow = window.open('', '_blank');
                    logWindow.document.write(`
                        <html>
                            <head><title>System Logs</title></head>
                            <body>
                                <h2>System Logs</h2>
                                <pre>${data.logs}</pre>
                            </body>
                        </html>
                    `);
                    
                } catch (error) {
                    alert('Error retrieving logs: ' + error.message);
                }
            }
            
            async function clearVectorStore() {
                if (!confirm('This will delete the vector database. Are you sure?')) return;
                
                try {
                    const response = await fetch('/admin/clear-vector-store', {
                        method: 'POST'
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        alert('Vector store cleared successfully!');
                        checkSystemStatus();
                    } else {
                        alert('Error clearing vector store: ' + data.detail);
                    }
                    
                } catch (error) {
                    alert('Error clearing vector store: ' + error.message);
                }
            }
            
            async function resetSystem() {
                if (!confirm('This will reset the entire system. Are you sure?')) return;
                
                try {
                    const response = await fetch('/admin/reset', {
                        method: 'POST'
                    });
                    
                    const data = await response.json();
                    
                    if (response.ok) {
                        alert('System reset successfully!');
                        checkSystemStatus();
                    } else {
                        alert('Error resetting system: ' + data.detail);
                    }
                    
                } catch (error) {
                    alert('Error resetting system: ' + error.message);
                }
            }
        </script>
    </body>
    </html>
    """

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat requests"""
    if not chatbot:
        raise HTTPException(
            status_code=503, 
            detail="Vector database not initialized. Please use the Admin tab to create the vector database or contact your administrator."
        )
    
    try:
        response = chatbot.ask_question(request.question)
        
        return ChatResponse(
            answer=response["answer"],
            sources=response["sources"],
            session_id=request.session_id or "default",
            timestamp=datetime.now().isoformat()
        )
    except ClientError as e:
        logger.error(f"AWS Bedrock error: {str(e)}")
        raise HTTPException(
            status_code=503, 
            detail=f"AWS Bedrock service error: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Chat error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/recommendations", response_model=ProductRecommendationResponse)
async def get_recommendations(request: ProductRecommendationRequest):
    """Get product recommendations"""
    if not chatbot:
        raise HTTPException(
            status_code=503, 
            detail="Vector database not initialized. Please use the Admin tab to create the vector database or contact your administrator."
        )
    
    try:
        response = chatbot.get_product_recommendations(
            request.query,
            request.age_range,
            request.theme
        )
        
        return ProductRecommendationResponse(
            recommendations=response["recommendations"][:request.max_results],
            query=response["query"],
            timestamp=datetime.now().isoformat()
        )
    except ClientError as e:
        logger.error(f"AWS Bedrock error in recommendations: {str(e)}")
        raise HTTPException(
            status_code=503, 
            detail=f"AWS Bedrock service error: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Recommendations error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/admin/reinitialize")
async def reinitialize_chatbot():
    """Reinitialize the chatbot"""
    try:
        success = initialize_chatbot()
        if success:
            return {"message": "Chatbot reinitialized successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to reinitialize chatbot. Check AWS credentials and vector store.")
    except Exception as e:
        logger.error(f"Reinitialize error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reinitialize error: {str(e)}")

@app.post("/admin/create-vector-store")
async def create_vector_store_endpoint():
    """Create or overwrite the vector store"""
    global chatbot, vector_store_manager
    
    try:
        if not os.path.exists("lego_processed_docs.json"):
            raise HTTPException(status_code=400, detail="No processed data found. Please crawl the LEGO website first.")
        
        vector_store_manager = LegoVectorStore()
        vector_store_manager.initialize_embeddings(use_bedrock=True)
        
        processed_docs = load_processed_docs("lego_processed_docs.json")
        documents = vector_store_manager.create_documents_from_processed_data(processed_docs)
        
        store_type = "chroma"
        vector_store = vector_store_manager.create_vector_store(documents, store_type=store_type)
        
        chatbot = LegoRAGChatbot(vector_store)
        
        return {"message": f"Vector store ({store_type}) created successfully with {len(documents)} documents"}
    except Exception as e:
        logger.error(f"Create vector store error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error creating vector store: {str(e)}")

@app.get("/admin/environment")
async def check_environment():
    """Check environment status"""
    return {
        "env_file_exists": os.path.exists(".env"),
        "aws_configured": check_aws_credentials(),
        "processed_data_exists": os.path.exists("lego_processed_docs.json"),
        "vector_store_exists": os.path.exists("./chroma_db") or os.path.exists("./faiss_db")
    }

@app.get("/admin/logs")
async def get_logs():
    """Get system logs"""
    try:
        logs = "System logs would be displayed here.\n"
        logs += f"Current status: {'Ready' if chatbot else 'Not initialized'}\n"
        logs += f"AWS Status: {'Connected' if check_aws_credentials() else 'Disconnected'}\n"
        logs += f"Vector Store: {'Available' if (os.path.exists('./chroma_db') or os.path.exists('./faiss_db')) else 'Not available'}\n"
        logs += f"Timestamp: {datetime.now().isoformat()}\n"
        
        return {"logs": logs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving logs: {str(e)}")

@app.post("/admin/clear-vector-store")
async def clear_vector_store():
    """Clear the vector store"""
    global chatbot
    try:
        chatbot = None
        
        import shutil
        vector_store_dirs = ["chroma_db", "faiss_db"]
        for dir_name in vector_store_dirs:
            if os.path.exists(dir_name):
                shutil.rmtree(dir_name)
        
        return {"message": "Vector store cleared successfully"}
    except Exception as e:
        logger.error(f"Clear vector store error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error clearing vector store: {str(e)}")

@app.post("/admin/reset")
async def reset_system():
    """Reset the entire system"""
    global chatbot, crawl_status
    try:
        chatbot = None
        crawl_status = {"status": "idle", "progress": 0, "message": ""}
        
        files_to_remove = ["lego_processed_docs.json", "scraped_data.json"]
        for file_name in files_to_remove:
            if os.path.exists(file_name):
                os.remove(file_name)
        
        import shutil
        vector_store_dirs = ["chroma_db", "faiss_db"]
        for dir_name in vector_store_dirs:
            if os.path.exists(dir_name):
                shutil.rmtree(dir_name)
        
        return {"message": "System reset successfully"}
    except Exception as e:
        logger.error(f"Reset system error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error resetting system: {str(e)}")

@app.post("/crawl")
async def trigger_crawl(request: CrawlRequest, background_tasks: BackgroundTasks):
    """Trigger website crawling"""
    global crawl_status
    
    if not check_aws_credentials():
        raise HTTPException(
            status_code=503, 
            detail="AWS credentials not configured. Please check your .env file."
        )
    
    if crawl_status["status"] == "running":
        raise HTTPException(status_code=400, detail="Crawling already in progress")
    
    background_tasks.add_task(run_crawl_task, request.max_pages, request.recrawl)
    
    return {"message": "Crawling started", "max_pages": request.max_pages}

async def run_crawl_task(max_pages: int, recrawl: bool):
    """Background task for crawling"""
    global crawl_status, chatbot, vector_store_manager
    
    try:
        crawl_status = {"status": "running", "progress": 0, "message": "Starting crawl..."}
        
        from lego_crawler import LegoWebCrawler
        crawler = LegoWebCrawler()
        await crawler.crawl_website(max_pages=max_pages)
        
        crawl_status["message"] = "Processing data..."
        crawl_status["progress"] = 50
        
        processor = LegoDataProcessor()
        processed_docs = processor.process_scraped_data()
        processor.save_processed_data()
        
        crawl_status = {
            "status": "completed", 
            "progress": 100, 
            "message": f"Crawl completed successfully. Processed {len(processed_docs)} documents. Create vector store in Admin tab."
        }
        
    except ClientError as e:
        crawl_status = {
            "status": "error", 
            "progress": 0, 
            "message": f"AWS Bedrock error during crawl: {str(e)}"
        }
        logger.error(f"AWS Bedrock error in crawl task: {str(e)}")
    except Exception as e:
        crawl_status = {
            "status": "error", 
            "progress": 0, 
            "message": f"Crawl failed: {str(e)}"
        }
        logger.error(f"Crawl task error: {str(e)}")

@app.get("/crawl/status")
async def get_crawl_status():
    """Get crawling status"""
    return crawl_status

@app.get("/status", response_model=SystemStatus)
async def get_system_status():
    """Get system status"""
    vector_store_size = 0
    aws_status = "disconnected"
    
    if check_aws_credentials():
        aws_status = "connected"
    
    if chatbot and hasattr(chatbot.vector_store, '_collection'):
        try:
            vector_store_size = chatbot.vector_store._collection.count()
        except:
            vector_store_size = len(chatbot.vector_store.docstore._dict) if hasattr(chatbot.vector_store, 'docstore') else 0
    
    return SystemStatus(
        status="running" if chatbot and aws_status == "connected" else "not_initialized",
        vector_store_size=vector_store_size,
        last_update=datetime.now().isoformat(),
        aws_status=aws_status
    )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    aws_healthy = check_aws_credentials()
    env_file_exists = os.path.exists(".env")
    
    return {
        "status": "healthy" if aws_healthy else "degraded",
        "aws_bedrock": "connected" if aws_healthy else "disconnected",
        "env_file": "found" if env_file_exists else "missing",
        "timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)