
from pathlib import Path
import re
import numpy as np
import pymupdf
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

def extract_pronunciation_band_chunks(pdf_path: str | Path) -> list[dict]:
    """Table-aware chunker for IELTS Speaking Band Descriptors: 1 clean Pronunciation chunk per Band 1..9."""
    path = Path(pdf_path)
    chunks: list[dict] = []
    seen_bands: set[int] = set()
    with pymupdf.open(path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            for table in page.find_tables().tables:
                for row in table.extract():
                    if not row or len(row) < 2:
                        continue
                    band_cell = (row[0] or "").strip()
                    if not re.fullmatch(r"[1-9]", band_cell):
                        continue
                    band = int(band_cell)
                    pron_text = re.sub(r"\s+", " ", (row[-1] or "").strip())
                    if not pron_text or band in seen_bands:
                        continue
                    seen_bands.add(band)
                    chunks.append({
                        "text": f"IELTS Speaking Pronunciation — Band {band}: {pron_text}",
                        "source": path.name,
                        "page": page_num,
                        "chunk_index": f"{path.name}:band:{band}",
                        "doc_type": "band_descriptor",
                        "band": band,
                    })
    chunks.sort(key=lambda c: c["band"])
    return chunks

def chunking(docs: list[dict], doc_type: str = "examiner_guideline") -> list[dict]:
    chunks = []
    for doc in docs:
        for i, chunk in enumerate(recursive_chunk(doc["text"])):
            chunks.append({
                "text": chunk,
                "source": doc["source"],
                "page": doc["page"],
                "chunk_index": f'{doc["source"]}:{doc["page"]}:{i}',
                "doc_type": doc.get("doc_type", doc_type),
                "band": doc.get("band"),
            })
    return chunks
