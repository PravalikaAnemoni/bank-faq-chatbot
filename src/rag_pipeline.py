"""
RAG pipeline: retrieval and LLM answer generation.
"""

from typing import Dict
from .vector_store import VectorStore
from .config import TOP_K
from transformers import pipeline

class RAGPipeline:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        # Small model for local/dev use
        self.llm = pipeline("text-generation", model="sshleifer/tiny-gpt2")

    def answer(self, query: str) -> Dict:
        query = (query or "").strip()
        if not query:
            return {"answer": "I'm sorry, I didn't understand the question.", "sources": [], "confidence": 0.0}

        # Retrieve top-k chunks
        retrieved = self.vector_store.search(query, top_k=TOP_K)

        # Join the retrieved chunks into context (cap at 1500 characters to be safe)
        context = "\n".join([chunk for chunk, _, _ in retrieved])[:1500]

        # Build prompt
        prompt = (
            f"Answer the following question based on the context below.\n"
            f"Context:\n{context}\n"
            f"Question: {query}\nAnswer:"
        )

        # Generate only the continuation and strip prompt from the output
        gen = self.llm(
            prompt,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7
        )[0]["generated_text"]
        # Extract continuation by removing the prompt prefix if present
        answer_text = gen[len(prompt):].strip() if gen.startswith(prompt) else gen.strip()

        # Collect sources
        sources = [src for _, src, _ in retrieved]

        # Simple confidence proxy from distances (smaller distance -> higher confidence)
        if retrieved:
            # Distance is L2; map to (0,1] via 1/(1+d), then take max
            import math
            conf = max(1.0 / (1.0 + max(1e-9, d)) for _, _, d in retrieved)
        else:
            conf = 0.0

        return {
            "answer": answer_text,
            "sources": sources,
            "confidence": float(conf)
        }
