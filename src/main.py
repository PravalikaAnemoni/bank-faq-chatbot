"""
FastAPI app exposing the RAG chatbot.
"""

import os
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

from .config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from .utils import load_documents, chunk_text
from .vector_store import VectorStore
from .rag_pipeline import RAGPipeline
from .doc_parser import parse_document  # You need to implement this

# Initialize FastAPI app
app = FastAPI(title="Bank FAQ RAG Chatbot")

# Global pipeline instance initialized at startup
rag_pipeline: RAGPipeline = None

# Request model for the /ask endpoint
class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
def startup_event():
    """
    Load documents, chunk them, and build the vector store + RAG pipeline.
    """
    global rag_pipeline

    print("🔧 Loading and chunking documents...")
    docs = load_documents(DATA_DIR)

    chunks, sources = [], []
    for fname, text in docs:
        for chunk in chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(chunk)
            sources.append(fname)

    print("📦 Building vector store...")
    vector_store = VectorStore()
    vector_store.build_index(chunks, sources)

    print("🤖 Initializing RAG pipeline...")
    rag_pipeline = RAGPipeline(vector_store=vector_store)
    print("✅ RAG pipeline ready.")

@app.post("/ask")
async def ask(request: QueryRequest):
    """
    Accept a query and return an answer with sources using the RAG pipeline.
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    result = rag_pipeline.answer(request.query)
    return result

@app.get("/health")
def health():
    """
    Health check endpoint.
    """
    return {"status": "ok"}

# Serve static files (frontend)
frontend_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="static")

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    content = await file.read()
    chunks = parse_document(content, ext)
    vector_store.add_documents(chunks, source=file.filename)
    return {"status": "uploaded", "chunks": len(chunks)}
