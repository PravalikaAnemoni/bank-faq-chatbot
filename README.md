# Bank FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for banking FAQs using FastAPI, Hugging Face Sentence Transformers, and FAISS (with NumPy fallback).

## Features
- Indexes .txt, .pdf, and .docx documents in `data/`
- Embedding-based retrieval (FAISS if available, otherwise NumPy-based search)
- Simple local text-generation model for demo purposes
- REST API with FastAPI and static HTML UI

## Quickstart

1) Create and activate a virtual environment (recommended)

Windows (cmd):
```bat
python -m venv .venv
.venv\Scripts\activate
```

2) Install dependencies
```bash
pip install -r requirements.txt
```

3) Run the API server
```bash
uvicorn src.main:app --reload
```
Server runs at http://127.0.0.1:8000

4) Open the UI
- Navigate to http://127.0.0.1:8000/ to use the minimal web UI.
- Swagger docs: http://127.0.0.1:8000/docs

## Ask a question (API)

POST to `/ask` with JSON:
```json
{"query": "How do I open a savings account?"}
```

## Project Structure
```
bank-faq-chatbot/
├─ data/               # Place your .txt/.pdf/.docx knowledge base files here
├─ src/
│  ├─ main.py          # FastAPI app and startup indexing
│  ├─ rag_pipeline.py  # Retrieval + local LLM answering
│  ├─ utils.py         # Loading and chunking documents
│  ├─ vector_store.py  # FAISS/NumPy vector index
│  └─ static/index.html# Simple UI
├─ tests/
│  └─ test_rag_pipeline.py
├─ requirements.txt
├─ README.md
└─ LICENSE
```

## Notes
- On Windows, `faiss-cpu` may fail to install. The app will automatically fall back to a NumPy-based search so it can still run.
- You can customize the generation model in `src/rag_pipeline.py`.

## License
MIT