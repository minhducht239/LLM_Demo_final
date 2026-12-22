from collections import Counter
import re, math

import numpy as np
from dotenv import load_dotenv
from RAG_system.embedder import embed_query
from qdrant_client import QdrantClient, models
import os
from functools import lru_cache

load_dotenv()

DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "ielts_pronunciation_chunks")

@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """Qdrant client, created on first use (endpoint from QDRANT_URL)."""
    url = os.getenv("QDRANT_URL")
    if not url:
        raise RuntimeError("QDRANT_URL is not set")
    return QdrantClient(
        url=url,
        api_key=os.getenv("QDRANT_API_KEY"),
        cloud_inference=True,
        timeout=60,  # default (~5s) is too short for scrolling full chunk payloads
    )

def build_index(chunks: list[dict]) -> np.ndarray:
    """Stack all chunk vectors into one matrix and L2-normalize each row."""
    matrix = np.array([c["embedding"] for c in chunks], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)

def tokenize(text):
    return re.findall(r"\w+", text.lower())

def sparse_retrieve(query: str, top_k: int = 10,
             min_score: float = 0.0, filters: list = None,
             collection_name: str = DEFAULT_COLLECTION) -> list[dict]:
    """Return the top_k chunks most similar to the query (cosine similarity)."""
    qfilter = None
    if filters:  # applied inside Qdrant, before ranking
        qfilter = models.Filter(must=[
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filters
        ])

    hits = get_client().query_points(
        collection_name=collection_name,
        query=embed_query(query),
        query_filter=qfilter,   
        limit=top_k,
        score_threshold=min_score or None,
        with_payload=True,
    ).points
 
    return [{"id": h.id, **h.payload, "score": h.score} for h in hits]

def load_data(collection_name: str = DEFAULT_COLLECTION):
    chunks, offset = [], None
    while True:
        points, offset = get_client().scroll(
            collection_name=collection_name,
            limit=64, offset=offset,  # smaller pages -> each request finishes within the timeout
            with_payload=True, with_vectors=False,
        )
        chunks += [{"id": p.id, **p.payload} for p in points]
        if offset is None:
            break
    return chunks

_BM25_INDEX: dict[str, dict] = {}

def fetch_band_descriptors(
    bands: list[int],
    collection_name: str = DEFAULT_COLLECTION,
) -> list[dict]:
    """Fetch clean Band 1..9 Pronunciation descriptor chunks directly from Qdrant."""
    if not bands:
        return []
    qfilter = models.Filter(
        must=[
            models.FieldCondition(key="doc_type", match=models.MatchValue(value="band_descriptor")),
            models.FieldCondition(key="band", match=models.MatchAny(any=[int(b) for b in bands])),
        ]
    )
    points, _ = get_client().scroll(
        collection_name=collection_name,
        scroll_filter=qfilter,
        limit=max(16, len(bands) * 2),
        with_payload=True,
        with_vectors=False,
    )
    docs = [{"id": p.id, **p.payload, "score": 1.0} for p in points]
    docs.sort(key=lambda d: int(d.get("band", 0)))
    return docs


def bm25(query: str, k1: float = 1.5, b: float = 0.75, top_k : int = 10,
         filters: list = None,
         collection_name: str = DEFAULT_COLLECTION) -> list[dict]:
    """Return the top_k chunks most similar to the query (BM25)."""
    if collection_name not in _BM25_INDEX:
        corpus = load_data(collection_name=collection_name)
        if not corpus:
            return []
        tf = [Counter(tokenize(c["text"])) for c in corpus]
        doc_len = [sum(t.values()) for t in tf]
        df = Counter(w for t in tf for w in t)
        n = len(corpus)
        _BM25_INDEX[collection_name] = dict(
            corpus=corpus,
            tf=tf,
            doc_len=doc_len,
            avgdl=sum(doc_len) / n,
            idf={w: math.log((n - df[w] + 0.5) / (df[w] + 0.5) + 1) for w in df},
        )
    idx = _BM25_INDEX[collection_name]
    corpus, tf = idx["corpus"], idx["tf"]
    doc_len, avgdl, idf = idx["doc_len"], idx["avgdl"], idx["idf"]

    q = tokenize(query)
    scores = []
    for c, t, dl in zip(corpus, tf, doc_len):
        if filters and not all(c.get(k) == v for k, v in filters):
            scores.append(0.0)
            continue
        s = 0.0
        for w in q:
            if w in t:
                f = t[w]
                s += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{**corpus[i], "score": scores[i]} for i in ranked if scores[i] > 0]

def hybrid_search(query: str, top_k: int = 4, k: int = 60,
                  filters: list = None,
                  collection_name: str = DEFAULT_COLLECTION):
    sparse_results = sparse_retrieve(query, filters=filters, collection_name=collection_name)
    bm25_results = bm25(query, filters=filters, collection_name=collection_name)

    fused, by_id = Counter(), {}
    for r in (sparse_results, bm25_results):
        for rank, h in enumerate(r):
            fused[h["id"]] += 1 / (rank + k + 1)  # reciprocal rank fusion
            by_id.setdefault(h["id"], h)

    return [{**by_id[i], "score": s} for i, s in fused.most_common(top_k)]