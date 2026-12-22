import json
from functools import lru_cache

import boto3
from botocore.exceptions import ClientError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Document
from dotenv import load_dotenv
import os

load_dotenv()


BUCKET = "roadmap-bucket-amz"
KEY = "embeddings/chunks_embedded.json"


@lru_cache(maxsize=1)
def get_s3():
    """S3 client, created on first use."""
    return boto3.client("s3", region_name="us-east-1")


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """Qdrant client, created on first use (endpoint from QDRANT_URL)."""
    url = os.getenv("QDRANT_URL")
    if not url:
        raise RuntimeError("QDRANT_URL is not set")
    return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=120)


def save_chunks(chunks: list[dict]) -> None:
    client = get_client()
    if not client.collection_exists("chunks_collection"):
        client.create_collection(
            collection_name="chunks_collection",
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )
    points = []
    for i, c in enumerate(chunks):
        point = PointStruct(
            id = i,
            vector = c["embedding"],
            payload = {
                "text": c["text"],
                "source": c["source"],
                "page": c["page"]
            }
        )
        points.append(point)
    BATCH = 64
    for start in range(0, len(points), BATCH):
        client.upsert(
            collection_name="chunks_collection",
            points=points[start:start + BATCH],
        )
    