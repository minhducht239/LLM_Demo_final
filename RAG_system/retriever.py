from collections import Counter
import re, math

import numpy as np
from RAG_system.embedder import embed_query
from qdrant_client import QdrantClient, models
import os
from functools import lru_cache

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
             min_score: float = 0.0, filters: list = None) -> list[dict]:
    """Return the top_k chunks most similar to the query (cosine similarity)."""
    qfilter = None
    if filters:  # applied inside Qdrant, before ranking
        qfilter = models.Filter(must=[
            models.FieldCondition(key=k, match=models.MatchValue(value=v))
            for k, v in filters
        ])

    hits = get_client().query_points(
        collection_name="chunks_collection",
        query=embed_query(query),
        query_filter=qfilter,   
        limit=top_k,
        score_threshold=min_score or None,
        with_payload=True,
    ).points
 
    return [{"id": h.id, **h.payload, "score": h.score} for h in hits]

def load_data():
    chunks, offset = [], None
    while True:
        points, offset = get_client().scroll(
            collection_name="chunks_collection",
            limit=64, offset=offset,  # smaller pages -> each request finishes within the timeout
            with_payload=True, with_vectors=False,
        )
        chunks += [{"id": p.id, **p.payload} for p in points]
        if offset is None:
            break
    return chunks

_BM25_INDEX: dict = {}

def bm25(query: str, k1: float = 1.5, b: float = 0.75, top_k : int = 10) -> list[dict]:
    """Return the top_k chunks most similar to the query (BM25)."""
    if "corpus" not in _BM25_INDEX:
        corpus = load_data()
        tf = [Counter(tokenize(c["text"])) for c in corpus]
        doc_len = [sum(t.values()) for t in tf]
        df = Counter(w for t in tf for w in t)
        n = len(corpus)
        _BM25_INDEX.update(
            corpus=corpus,
            tf=tf,
            doc_len=doc_len,
            avgdl=sum(doc_len) / n,
            idf={w: math.log((n - df[w] + 0.5) / (df[w] + 0.5) + 1) for w in df},
        )
    corpus, tf = _BM25_INDEX["corpus"], _BM25_INDEX["tf"]
    doc_len, avgdl, idf = _BM25_INDEX["doc_len"], _BM25_INDEX["avgdl"], _BM25_INDEX["idf"]

    q = tokenize(query)
    scores = []
    for t, dl in zip(tf, doc_len):
        s = 0.0
        for w in q:
            if w in t:
                f = t[w]
                s += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{**corpus[i], "score": scores[i]} for i in ranked if scores[i] > 0]

def hybrid_search(query: str, top_k: int = 4, k: int = 60):
    sparse_results = sparse_retrieve(query)
    bm25_results = bm25(query)

    fused, by_id = Counter(), {}
    for r in (sparse_results, bm25_results):
        for rank, h in enumerate(r):
            fused[h["id"]] += 1 / (rank + k + 1)  # reciprocal rank fusion
            by_id.setdefault(h["id"], h)

    return [{**by_id[i], "score": s} for i, s in fused.most_common(top_k)]