"""
Utility script to (re)build and persist the FAISS index from the data directory.
Usage:
    python -m bank-faq-chatbot.load_docs
"""

from src.utils import load_documents, chunk_text
from src.vector_store import VectorStore
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP, FAISS_INDEX_PATH


def main():
    docs = load_documents(DATA_DIR)
    chunks, sources = [], []
    for fname, text in docs:
        for chunk in chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(chunk)
            sources.append(fname)
    vs = VectorStore()
    vs.build_index(chunks, sources)
    vs.save(FAISS_INDEX_PATH)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents and saved to {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    main()
