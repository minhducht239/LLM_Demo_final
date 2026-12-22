import json
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

client = OpenAIEmbeddings(
    model="text-embedding-3-small",
    dimensions=1024,
    api_key=os.getenv("OPENAI_API_KEY")
)

def embed_chunks(chunks: list[dict]) -> list[dict]:
    for c in chunks:
        c["embedding"] = client.embed_documents([c["text"]])[0]
    return chunks

def embed_query(query: str) -> list[float]:
    return client.embed_query(query)
