"""
Vector store using FAISS and HuggingFace embeddings.
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
from .config import EMBEDDING_MODEL, FAISS_INDEX_PATH

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except Exception:
    faiss = None  # type: ignore
    FAISS_AVAILABLE = False

class VectorStore:
    def __init__(self, embedding_model: str = EMBEDDING_MODEL):
        self.model = SentenceTransformer(embedding_model)
        self.index = None
        self.text_chunks = []
        self.sources = []
        self._use_faiss = FAISS_AVAILABLE

    def embed(self, texts: List[str]) -> np.ndarray:
        # Disable progress bar for small batches to reduce noise
        show_bar = len(texts) > 8
        return np.array(self.model.encode(texts, show_progress_bar=show_bar))

    def build_index(self, chunks: List[str], sources: List[str]):
        self.text_chunks = chunks or []
        self.sources = sources or []
        if not self.text_chunks:
            # Initialize an empty index with a default dimension; will be replaced when data is added
            self.index = None
            return
        embeddings = self.embed(self.text_chunks)
        if self._use_faiss:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)
            self.index.add(embeddings)
        else:
            # Store embeddings matrix directly for numpy-based search
            self.index = embeddings

    def save(self, path: str = FAISS_INDEX_PATH):
        if self.index is None:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if self._use_faiss:
            faiss.write_index(self.index, path)
        else:
            np.save(f"{path}.npy", self.index)
        meta_path = f"{path}.meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"text_chunks": self.text_chunks, "sources": self.sources}, f)

    def load(self, path: str = FAISS_INDEX_PATH):
        if self._use_faiss and os.path.exists(path):
            self.index = faiss.read_index(path)
        else:
            npy_path = f"{path}.npy"
            if os.path.exists(npy_path):
                self.index = np.load(npy_path)
            else:
                self.index = None
        meta_path = f"{path}.meta.json"
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                self.text_chunks = meta.get("text_chunks", [])
                self.sources = meta.get("sources", [])
        else:
            # Fallback: ensure lists match index size
            if self._use_faiss and self.index is not None:
                ntotal = getattr(self.index, "ntotal", 0)
            elif self.index is not None:
                ntotal = self.index.shape[0]
            else:
                ntotal = 0
            self.text_chunks = self.text_chunks[:ntotal]
            self.sources = self.sources[:ntotal]

    def add_documents(self, chunks: list, source: str = "uploaded"):
        embeddings = self.model.encode(chunks)
        self.index.add(np.array(embeddings, dtype=np.float32))
        self.chunks.extend(chunks)
        self.sources.extend([source] * len(chunks))

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        if self.index is None:
            return []
        query = (query or "").strip()
        if not query:
            return []
        query_emb = self.embed([query])

        if self._use_faiss:
            ntotal = getattr(self.index, "ntotal", 0)
            if ntotal == 0:
                return []
            k = min(top_k, ntotal)
            D, I = self.index.search(query_emb, k)
            indices = I[0]
            distances = D[0]
        else:
            matrix = self.index  # numpy array (n_samples, dim)
            if matrix.size == 0:
                return []
            diffs = matrix - query_emb
            dists = np.sum(diffs * diffs, axis=1)
            k = min(top_k, dists.shape[0])
            if k <= 0:
                return []
            idx_part = np.argpartition(dists, kth=k-1)[:k]
            order = np.argsort(dists[idx_part])
            indices = idx_part[order]
            distances = dists[indices]

        results = []
        for idx, score in zip(indices, distances):
            if idx < 0 or idx >= len(self.text_chunks):
                continue
            results.append((self.text_chunks[idx], self.sources[idx], float(score)))
        return results