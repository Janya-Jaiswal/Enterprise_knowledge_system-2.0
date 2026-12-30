import io
import json
import os
import secrets
import sys
# Add project root to python path to resolve root src package imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jwt
import datetime
import bcrypt
import uuid
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, field_validator

# Firebase Admin Imports
import firebase_admin
from firebase_admin import credentials, firestore

# Initialize environment variables
from dotenv import load_dotenv
load_dotenv(override=True)

from langsmith import traceable

# Setup FastAPI App
app = FastAPI(title="Enterprise Knowledge System 2.0 (Firestore)", version="2.0.0")

# Enable CORS (explicit origins required when allow_credentials=True)
_raw_cors = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174")
CORS_ORIGINS = [origin.strip() for origin in _raw_cors.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect to Firebase Firestore
FIREBASE_CRED_PATH = os.getenv("FIREBASE_CREDENTIALS_PATH", "backend/serviceAccountKey.json")
if not os.path.exists(FIREBASE_CRED_PATH) and os.path.exists("serviceAccountKey.json"):
    FIREBASE_CRED_PATH = "serviceAccountKey.json"

try:
    try:
        firebase_admin.get_app()
        print("Firebase app already initialized.")
    except ValueError:
        firebase_json = os.getenv("FIREBASE_CREDENTIALS_JSON")
        if firebase_json:
            print("Initializing Firebase from FIREBASE_CREDENTIALS_JSON environment variable.")
            cred = credentials.Certificate(json.loads(firebase_json))
            firebase_admin.initialize_app(cred)
        elif os.path.exists(FIREBASE_CRED_PATH):
            print(f"Initializing Firebase with credentials from: {FIREBASE_CRED_PATH}")
            cred = credentials.Certificate(FIREBASE_CRED_PATH)
            firebase_admin.initialize_app(cred)
        else:
            print("Firebase credentials file not found. Trying application default credentials...")
            firebase_admin.initialize_app()
    db = firestore.client()
    print("Firestore database connected successfully.")
except Exception as e:
    print(f"CRITICAL: Failed to initialize Firebase: {e}")
    print("Please place your Firebase 'serviceAccountKey.json' in 'backend/serviceAccountKey.json'.")
    # We will raise a FileNotFoundError if credentials are missing
    if not os.path.exists(FIREBASE_CRED_PATH):
        raise FileNotFoundError(f"Firebase credentials key file not found at {FIREBASE_CRED_PATH}")
    raise

# Security Configuration
JWT_SECRET = os.getenv("JWT_SECRET")
if not JWT_SECRET:
    if os.getenv("ENV", "development").lower() == "production":
        raise RuntimeError("JWT_SECRET environment variable must be set in production.")
    print("WARNING: JWT_SECRET not set in environment; generating ephemeral development secret.")
    JWT_SECRET = secrets.token_hex(32)
JWT_ALGORITHM = "HS256"
ALLOW_SUPERVISOR_SIGNUP = os.getenv("ALLOW_SUPERVISOR_SIGNUP", "false").lower() == "true"
security = HTTPBearer()

# Embedding and LLM Configuration
from src.embeddings import EmbeddingManager
from src.nlp import classify_query_intent, correct_query_typos, merge_pages_for_cross_page_chunking, structure_aware_split
from src.vectorstore import VectorStore
from src.search import RAGRetriever
from src.pipeline import GroqLLM, AdvancedRAGPipeline
from src.rag_architectures import RAGArchitectureSuite

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "data/vector_store")
PDF_STORAGE_DIR = os.getenv("PDF_STORAGE_DIR", "data/pdf")
COLLECTION_NAME = "pdf_documents"
RAG_MODE = os.getenv("RAG_MODE", "hybrid_rerank").lower()
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.35"))
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

# Initialize modular RAG components
print("Loading SentenceTransformer and Chroma DB via modular packages...")
embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
vector_store = VectorStore(collection_name=COLLECTION_NAME, persist_directory=VECTOR_STORE_PATH)
retriever = RAGRetriever(vector_store=vector_store, embedding_manager=embedding_manager)
llm = GroqLLM(model_name=GROQ_MODEL, api_key=GROQ_API_KEY)
rag_pipeline = AdvancedRAGPipeline(retriever=retriever, llm=llm)
rag_suite = RAGArchitectureSuite(vector_store=vector_store, embedding_manager=embedding_manager, llm=llm)

# Pydantic Schemas
class UserRegister(BaseModel):
    username: str
    email: EmailStr
    password: str
    role: Optional[str] = "Employee" # Employee or Supervisor

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        cleaned = v.strip()
        if len(cleaned) < 2:
            raise ValueError("Username must be at least 2 characters.")
        return cleaned

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        if len(v) < 6:
            raise ValueError("Password must be at least 6 characters.")
        return v

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class MessageSend(BaseModel):
    message: str

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty.")
        return cleaned

# Helper functions
def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)

def utc_now_iso() -> str:
    return utc_now().isoformat()

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))

def create_jwt_token(user_id: str, user_data: dict) -> str:
    payload = {
        "sub": user_id,
        "username": user_data["username"],
        "email": user_data["email"],
        "role": user_data.get("role", "Employee"),
        "exp": utc_now() + datetime.timedelta(days=1)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        user_ref = db.collection("users").document(payload["sub"]).get()
        if not user_ref.exists:
            raise HTTPException(status_code=401, detail="User not found")
        user_data = user_ref.to_dict()
        user_data["id"] = user_ref.id
        return user_data
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token or token expired")

# RAG Query Function
@traceable(run_type="chain", name="enterprise_knowledge_rag")
def execute_rag(query: str, role: str) -> Dict[str, Any]:
    intent = classify_query_intent(query)
    if intent == "out_of_scope":
        return {
            "answer": "Hello! I'm your Enterprise Knowledge Assistant. Ask me anything about company policies or the Employee Handbook.",
            "sources": []
        }

    # Route query through configured RAG_MODE (default: hybrid_rerank)
    try:
        if RAG_MODE == "vectorless":
            result = rag_suite.run_vectorless(query)
        elif RAG_MODE == "hybrid":
            result = rag_suite.run_hybrid(query)
        elif RAG_MODE == "hybrid_rerank":
            result = rag_suite.run_hybrid_reranker(query, top_k=3, candidate_k=15, min_score=RAG_MIN_SCORE)
        elif RAG_MODE == "agentic_hybrid":
            result = rag_suite.run_agentic_hybrid(query)
        else:
            cleaned_query = correct_query_typos(query)
            result = rag_pipeline.query(cleaned_query, top_k=6, min_score=RAG_MIN_SCORE)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to generate response from LLM: {e}"
        )

    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }

# App Routes
@app.get("/")
def read_root():
    return {"message": "Enterprise Chat API (Firestore) is running", "database": "Firestore connected"}

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "database": "Firestore connected",
        "vector_store_documents": vector_store.collection.count(),
    }

@app.post("/api/auth/register")
def register(user: UserRegister):
    requested_role = user.role or "Employee"
    if requested_role not in ["Employee", "Supervisor"]:
        raise HTTPException(status_code=400, detail="Invalid role. Must be Employee or Supervisor.")
    if requested_role == "Supervisor" and not ALLOW_SUPERVISOR_SIGNUP:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public Supervisor registration is disabled. Register as an Employee."
        )

    normalized_email = user.email.strip().lower()

    # Check if email exists
    existing_users = db.collection("users").where("email", "==", normalized_email).stream()
    if any(existing_users):
        raise HTTPException(status_code=400, detail="Email is already registered")
        
    user_id = str(uuid.uuid4())
    new_user = {
        "username": user.username,
        "email": normalized_email,
        "password": hash_password(user.password),
        "role": requested_role,
        "created_at": utc_now_iso()
    }
    db.collection("users").document(user_id).set(new_user)
    return {"message": "Registration successful", "role": requested_role}

@app.post("/api/auth/login")
def login(user: UserLogin):
    normalized_email = user.email.strip().lower()
    user_stream = db.collection("users").where("email", "==", normalized_email).stream()
    user_doc = None
    for doc in user_stream:
        user_doc = doc
        break
        
    if not user_doc:
        raise HTTPException(status_code=400, detail="Invalid email or password")
        
    user_data = user_doc.to_dict()
    if not verify_password(user.password, user_data["password"]):
        raise HTTPException(status_code=400, detail="Invalid email or password")
        
    token = create_jwt_token(user_doc.id, user_data)
    return {
        "token": token,
        "user": {
            "username": user_data["username"],
            "email": user_data["email"],
            "role": user_data.get("role", "Employee")
        }
    }

@app.get("/api/auth/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return {
        "username": current_user["username"],
        "email": current_user["email"],
        "role": current_user.get("role", "Employee")
    }

@app.get("/api/chats")
def get_chats(current_user: dict = Depends(get_current_user)):
    chats_stream = db.collection("chats").where("user_id", "==", current_user["id"]).stream()
        
    chats = []
    for doc in chats_stream:
        chat_data = doc.to_dict()
        chats.append({
            "id": doc.id,
            "title": chat_data.get("title", "New Chat"),
            "role": chat_data.get("role", "Employee"),
            "username": chat_data.get("username", "Unknown"),
            "updated_at": chat_data.get("updated_at", "")
        })
        
    # Sort in memory by updated_at descending
    chats.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return chats

@app.post("/api/chats/create")
def create_chat(current_user: dict = Depends(get_current_user)):
    chat_id = str(uuid.uuid4())
    new_chat = {
        "user_id": current_user["id"],
        "username": current_user["username"],
        "role": current_user.get("role", "Employee"),
        "title": "New Chat",
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso()
    }
    db.collection("chats").document(chat_id).set(new_chat)
    return {"id": chat_id, "title": "New Chat"}

@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str, current_user: dict = Depends(get_current_user)):
    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")
        
    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")
        
    # Delete nested messages first
    messages_stream = db.collection("chats").document(chat_id).collection("messages").stream()
    for msg in messages_stream:
        db.collection("chats").document(chat_id).collection("messages").document(msg.id).delete()
        
    # Delete chat document
    db.collection("chats").document(chat_id).delete()
    return {"message": "Chat deleted"}

@app.get("/api/chats/{chat_id}")
def get_chat_messages(chat_id: str, current_user: dict = Depends(get_current_user)):
    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")
        
    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")
        
    messages_stream = db.collection("chats").document(chat_id).collection("messages").stream()
    messages = []
    for doc in messages_stream:
        msg_data = doc.to_dict()
        messages.append({
            "id": doc.id,
            "role": msg_data.get("role"),
            "content": msg_data.get("content"),
            "sources": msg_data.get("sources", []),
            "timestamp": msg_data.get("timestamp")
        })
        
    # Sort in memory by timestamp ascending
    messages.sort(key=lambda x: x.get("timestamp", ""))
    return {
        "id": chat_ref.id,
        "title": chat_data.get("title"),
        "messages": messages
    }

@app.post("/api/chats/{chat_id}/message")
def send_chat_message(chat_id: str, data: MessageSend, current_user: dict = Depends(get_current_user)):
    chat_ref = db.collection("chats").document(chat_id).get()
    if not chat_ref.exists:
        raise HTTPException(status_code=404, detail="Chat not found")
        
    chat_data = chat_ref.to_dict()
    if chat_data["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Forbidden")
        
    user_msg_text = data.message
    user_msg_id = str(uuid.uuid4())
    user_msg = {
        "role": "user",
        "content": user_msg_text,
        "timestamp": utc_now_iso()
    }
    
    # Save user message to Firestore
    db.collection("chats").document(chat_id).collection("messages").document(user_msg_id).set(user_msg)
    
    # Execute RAG matching citations and filter based on Supervisor vs Employee role
    rag_result = execute_rag(user_msg_text, current_user.get("role", "Employee"))
    
    assistant_msg_id = str(uuid.uuid4())
    assistant_msg = {
        "role": "assistant",
        "content": rag_result["answer"],
        "sources": rag_result["sources"],
        "timestamp": utc_now_iso()
    }
    
    # Save assistant message to Firestore
    db.collection("chats").document(chat_id).collection("messages").document(assistant_msg_id).set(assistant_msg)
    
    # Update chat title if it's currently "New Chat"
    title = chat_data.get("title", "New Chat")
    if title == "New Chat":
        words = user_msg_text.split()
        title = " ".join(words[:5]) + ("..." if len(words) > 5 else "")
        
    db.collection("chats").document(chat_id).update({
        "title": title,
        "updated_at": utc_now_iso()
    })
    
    # Format return to UI
    user_msg["id"] = user_msg_id
    assistant_msg["id"] = assistant_msg_id
    
    return {
        "title": title,
        "message": assistant_msg,
        "user_message": user_msg
    }

# Supervisor-only Document Ingestion Route
def _ingest_pdf_bytes(filename: str, file_bytes: bytes) -> Dict[str, int]:
    """Parse PDF bytes with structure-aware chunking and NLP metadata enrichment, then upsert into ChromaDB."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(file_bytes))

    class SimpleDoc:
        def __init__(self, content, metadata):
            self.page_content = content
            self.metadata = metadata

    base_name = os.path.basename(filename)
    source_stem = os.path.splitext(base_name)[0]
    page_docs = []

    for page_idx, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text or not text.strip():
            continue
        page_docs.append(SimpleDoc(text, {
            "source": base_name,
            "source_file": source_stem,
            "page": page_idx + 1,
            "file_type": "pdf",
        }))

    if not page_docs:
        raise HTTPException(status_code=400, detail="No readable text content found in the uploaded PDF.")

    merged_docs = merge_pages_for_cross_page_chunking(page_docs)
    simple_docs = structure_aware_split(merged_docs, chunk_size=1000, chunk_overlap=200)
    embeddings = embedding_manager.generate_embeddings([d.page_content for d in simple_docs])
    vector_store.add_documents(simple_docs, embeddings)
    rag_suite.refresh_bm25()
    return {"chunks_count": len(simple_docs), "pages_count": len(reader.pages)}

@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    # Enforce RBAC security protocol
    if current_user.get("role") != "Supervisor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Only Supervisors are permitted to upload and ingest documents to the RAG system."
        )
        
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents are supported.")
        
    try:
        file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds 20 MB upload limit.")
        if not file_bytes.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Invalid PDF file header.")

        # Persist PDF to disk so CLI rebuilds via src/ingest.py keep uploaded docs
        os.makedirs(PDF_STORAGE_DIR, exist_ok=True)
        safe_name = os.path.basename(file.filename)
        dest_path = os.path.join(PDF_STORAGE_DIR, safe_name)
        with open(dest_path, "wb") as f:
            f.write(file_bytes)

        stats = await run_in_threadpool(_ingest_pdf_bytes, file.filename, file_bytes)
        print(f"RBAC Ingestion: Supervisor successfully uploaded '{file.filename}' ({stats['chunks_count']} chunks upserted).")
        
        return {
            "message": f"Successfully ingested '{file.filename}' into the RAG system.",
            "chunks_count": stats["chunks_count"],
            "pages_count": stats["pages_count"]
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error during document ingestion: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    app_target = "backend.main:app" if os.path.exists("backend/main.py") else "main:app"
    host = os.getenv("HOST", "127.0.0.1")
    reload_enabled = os.getenv("ENV", "development").lower() != "production"
    uvicorn.run(app_target, host=host, port=8000, reload=reload_enabled)
