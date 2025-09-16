"""
Configuration for RAG chatbot.
"""

import os

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # HuggingFace model
FAISS_INDEX_PATH = os.path.join(os.path.dirname(__file__), '..', 'faiss_index')
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3