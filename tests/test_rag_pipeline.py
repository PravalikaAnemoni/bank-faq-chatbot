import pytest
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore
from src.utils import load_documents, chunk_text
from src.config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP

@pytest.fixture(scope="module")
def rag_pipeline():
    docs = load_documents(DATA_DIR)
    chunks, sources = [], []
    for fname, text in docs:
        for chunk in chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(chunk)
            sources.append(fname)
    vs = VectorStore()
    vs.build_index(chunks, sources)
    return RAGPipeline(vs)


def test_answer_returns_dict(rag_pipeline):
    out = rag_pipeline.answer("What insurance options are available?")
    assert isinstance(out, dict)
    assert set(out.keys()) == {"answer", "sources", "confidence"}
    assert isinstance(out["answer"], str)
    assert isinstance(out["sources"], list)
    assert isinstance(out["confidence"], float)
    assert 0.0 <= out["confidence"] <= 1.0


def test_invalid_query_returns_friendly_message(rag_pipeline):
    out = rag_pipeline.answer("")
    assert out["answer"] == "I'm sorry, I didn't understand the question."
    assert out["sources"] == []
    assert out["confidence"] == 0.0