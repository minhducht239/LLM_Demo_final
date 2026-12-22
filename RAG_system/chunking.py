
import re
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

SCORE_THRESHOLD = 0.6

def cosine_simularity(vec1: list[float], vec2: list[float]) -> float:
    """Compute the cosine similarity between two vectors."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    return dot_product / (norm1 * norm2 + 1e-12)

def recursive_chunk(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)

def chunking(docs: list[dict]) -> list[dict]:
    chunks = []
    for doc in docs:
        for i, chunk in enumerate(recursive_chunk(doc["text"])):
            chunks.append({
                "text": chunk,
                "source": doc["source"],
                "page": doc["page"],
                "chunk_index": f'{doc["source"]}:{doc["page"]}:{i}'
            })
    return chunks
