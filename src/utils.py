"""
Utility functions for loading documents and chunking text.
"""

import os
from typing import List, Tuple
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError
import docx
import re

def load_txt(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def load_pdf(path: str) -> str:
    try:
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except PdfReadError:
        print(f"Warning: Could not read PDF file {path}. Skipping.")
        return ""

def load_docx(path: str) -> str:
    doc = docx.Document(path)
    return "\n".join([para.text for para in doc.paragraphs])

def load_documents(data_dir: str) -> List[Tuple[str, str]]:
    """
    Loads all .txt, .pdf, .docx files from data_dir.
    Returns list of (filename, text) tuples.
    """
    docs = []
    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)
        if fname.endswith('.txt'):
            docs.append((fname, load_txt(fpath)))
        elif fname.endswith('.pdf'):
            docs.append((fname, load_pdf(fpath)))
        elif fname.endswith('.docx'):
            docs.append((fname, load_docx(fpath)))
    return docs

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Splits text into chunks with overlap.
    Ensures forward progress even if overlap >= chunk_size.
    """
    # Split by paragraphs
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    chunks = []
    i = 0
    while i < len(paragraphs):
        chunk = "\n".join(paragraphs[i:i+chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= len(paragraphs):
            break
        i += chunk_size - overlap if chunk_size > overlap else 1
    return chunks