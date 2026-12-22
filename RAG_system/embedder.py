import json
import os
from functools import lru_cache
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

@lru_cache(maxsize=1)
def get_client() -> OpenAIEmbeddings:
    """Embedding model client, created on first use."""
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        dimensions=1024,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

def embed_chunks(chunks: list[dict], batch_size: int = 64) -> list[dict]:
    client = get_client()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = client.embed_documents([c["text"] for c in batch])
        for c, vec in zip(batch, vectors):
            c["embedding"] = vec
    return chunks

def embed_query(query: str) -> list[float]:
    return get_client().embed_query(query)
