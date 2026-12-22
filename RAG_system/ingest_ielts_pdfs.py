"""Ingest the 2 IELTS Pronunciation PDFs into Qdrant (`ielts_pronunciation_chunks`) with table-aware Band 1-9 chunking."""
from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

from RAG_system.chunking import chunking, extract_pronunciation_band_chunks
from RAG_system.embedder import embed_chunks
from RAG_system.generate import generate_text
from RAG_system.load_document import load_document
from RAG_system.retriever import fetch_band_descriptors, hybrid_search
from RAG_system.store import DEFAULT_COLLECTION, get_client as get_qdrant, save_chunks

DESCRIPTORS_PDF = ROOT / "ielts-speaking-band-descriptors.pdf"
GUIDELINES_PDF = ROOT / "The assessment of pronunciation and the new IELTS Pronunciation scale.pdf"


def ingest_pdfs(
    descriptors_pdf: Path = DESCRIPTORS_PDF,
    guidelines_pdf: Path = GUIDELINES_PDF,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    recreate: bool = True,
) -> dict:
    t0 = time.perf_counter()
    if not descriptors_pdf.exists():
        raise FileNotFoundError(f"Missing PDF: {descriptors_pdf}")
    if not guidelines_pdf.exists():
        raise FileNotFoundError(f"Missing PDF: {guidelines_pdf}")

    # 1. Table-aware Band 1..9 Pronunciation chunks (zero Fluency/Lexical/Grammar bleed)
    band_chunks = extract_pronunciation_band_chunks(descriptors_pdf)

    # 2. Recursive chunks for the 46-page examiner research report
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy2(guidelines_pdf, Path(tmp) / guidelines_pdf.name)
        guide_docs = load_document(tmp)
    t_load = time.perf_counter()

    guide_chunks = chunking(guide_docs, doc_type="examiner_guideline")
    all_chunks = band_chunks + guide_chunks
    t_chunk = time.perf_counter()

    all_chunks = embed_chunks(all_chunks)
    t_embed = time.perf_counter()

    save_chunks(all_chunks, collection_name=collection_name, recreate=recreate)
    t_store = time.perf_counter()

    info = get_qdrant().get_collection(collection_name)
    return {
        "collection": collection_name,
        "band_chunks": len(band_chunks),
        "guideline_pages": len(guide_docs),
        "guideline_chunks": len(guide_chunks),
        "total_chunks": len(all_chunks),
        "qdrant_points": info.points_count,
        "sec_load": round(t_load - t0, 2),
        "sec_chunk": round(t_chunk - t_load, 2),
        "sec_embed": round(t_embed - t_chunk, 2),
        "sec_store": round(t_store - t_embed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest IELTS PDFs (band-aware + hybrid RAG)")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument(
        "--query",
        default="What distinguishes Band 6 from Band 7 in IELTS Pronunciation, and how does Pronunciation differ from Fluency?",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if not args.skip_ingest:
        stats = ingest_pdfs(collection_name=args.collection, recreate=True)
        print("INGEST_STATS:", stats)

    bands = fetch_band_descriptors([5, 6, 7], collection_name=args.collection)
    print(f"\nBAND_DESCRIPTORS_FROM_QDRANT ({len(bands)}):")
    for b in bands:
        print(f"  Band {b['band']} ({b['source']} p.{b['page']}): {b['text'][:140]}...")

    hits = hybrid_search(
        args.query,
        top_k=args.top_k,
        filters=[("doc_type", "examiner_guideline")],
        collection_name=args.collection,
    )
    print(f"\nTOP_{len(hits)}_GUIDELINE_HITS:")
    for rank, h in enumerate(hits, start=1):
        snippet = h["text"].replace("\n", " ")[:160]
        print(f"  [{rank}] {h['source']} p.{h['page']} (rrf={h['score']:.4f}): {snippet}...")

    out = generate_text(args.query, bands + hits)
    print("\nGENERATED_ANSWER:")
    print(out["answer"])


if __name__ == "__main__":
    main()
