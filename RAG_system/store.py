import json
from functools import lru_cache

import boto3
from botocore.exceptions import ClientError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, PayloadSchemaType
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


DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "ielts_pronunciation_chunks")


def save_chunks(
    chunks: list[dict],
    collection_name: str = DEFAULT_COLLECTION,
    *,
    recreate: bool = False,
) -> None:
    client = get_client()
    if recreate and client.collection_exists(collection_name):
        client.delete_collection(collection_name=collection_name)
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )
    # Ensure payload indexes exist for Qdrant Cloud filtering on doc_type and band
    for field_name, schema in (
        ("doc_type", PayloadSchemaType.KEYWORD),
        ("band", PayloadSchemaType.INTEGER),
        ("source", PayloadSchemaType.KEYWORD),
    ):
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema,
            )
        except Exception:
            pass

    points = []
    for i, c in enumerate(chunks):
        payload = {
            "text": c["text"],
            "source": c["source"],
            "page": c["page"],
            "chunk_index": c.get("chunk_index", f"{c['source']}:{c['page']}:{i}"),
            "doc_type": c.get("doc_type", "examiner_guideline"),
        }
        if c.get("band") is not None:
            payload["band"] = int(c["band"])
        points.append(PointStruct(id=i, vector=c["embedding"], payload=payload))

    BATCH = 64
    for start in range(0, len(points), BATCH):
        client.upsert(
            collection_name=collection_name,
            points=points[start:start + BATCH],
        )
    