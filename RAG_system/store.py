import json
import boto3
from botocore.exceptions import ClientError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Document
from dotenv import load_dotenv
import os

load_dotenv()


BUCKET = "roadmap-bucket-amz"
KEY = "embeddings/chunks_embedded.json"


s3 = boto3.client("s3", region_name="us-east-1")

client = QdrantClient(
    url="https://6a06de1c-5bdc-436b-ac98-26b651d6ab7b.us-west-1-0.aws.cloud.qdrant.io",
    api_key=os.getenv("QDRANT_API_KEY"),
    timeout=120,
)


def save_chunks(chunks: list[dict]) -> None:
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
    