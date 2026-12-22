"""RAG retrieval for the IELTS pronunciation examiner.

Supports two modes:
  1. Qdrant Hybrid RAG (`ielts_pronunciation_chunks`, ingested by `RAG_system/`):
     - Band 1..9 Pronunciation descriptors (clean table-aware chunks `D1..D3`)
     - Examiner guidelines from Yates, Zielinski & Pryor (2011) via Dense + BM25 + RRF (`D4..D5`)
  2. Offline deterministic fallback over `data/rag_kb/` (zero network, used by offline mode & tests).
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def _target_bands_for_card(card: Any) -> list[int]:
    """Choose 3 adjacent integer bands covering card.suggested_band_range.

    Odd IELTS bands (3, 5, 7) are defined in terms of both neighboring even bands
    (e.g. Band 7 = 'all positive features of band 6, and some of band 8'), so we
    ensure both neighboring even bands are included whenever an odd band is in scope.
    """
    band_range = getattr(card, "suggested_band_range", None)
    if band_range and len(band_range) == 2:
        lo_f, hi_f = band_range
    else:
        center_f = float(getattr(card, "band_center", 6.0))
        lo_f, hi_f = center_f - 0.5, center_f + 0.5
    lo = max(1, int(math.floor(float(lo_f))))
    hi = min(9, int(math.ceil(float(hi_f))))
    bands = set(range(lo, hi + 1))
    if lo % 2 == 1 and lo > 1:
        bands.add(lo - 1)
    if hi % 2 == 1 and hi < 9:
        bands.add(hi + 1)
    if len(bands) < 3:
        center = max(2, min(8, round(float(card.band_center))))
        bands.update((center - 1, center, center + 1))
    return sorted(b for b in bands if 1 <= b <= 9)


def _build_rag_queries(card: Any, target_bands: list[int]) -> list[str]:
    """Build 2 concise English queries from an EvidenceCard for hybrid Qdrant + BM25 search."""
    band_str = " ".join(f"Band {b}" for b in target_bands)
    q_boundary = (
        f"IELTS Pronunciation {band_str} descriptors intelligibility "
        f"listener effort control phonological features"
    )
    feature_terms: list[str] = []
    if getattr(card, "confirmed_patterns", None):
        feature_terms.append("individual phonemes mispronounced clarity functional load")
    prosody_text = " ".join(getattr(card, "prosody_summary_lines", [])).lower()
    if "monotone=true" in prosody_text or "ngập ngừng" in getattr(card, "prosody_conclusion_vi", "").lower():
        feature_terms.append("stress rhythm intonation chunking pauses Pronunciation Fluency overlap")
    else:
        feature_terms.append("stress rhythm intonation chunking Pronunciation Fluency scale")
    q_features = "IELTS examiner assessment " + " ".join(feature_terms)
    return [q_boundary, q_features]


def _qdrant_env_ready() -> bool:
    return bool(os.getenv("QDRANT_URL") and os.getenv("OPENAI_API_KEY"))


class DeterministicIELTSRetriever:
    """B2 — Hybrid Qdrant + Structured KB Retriever for the IELTS Pronunciation Examiner.

    Always reads local structured helpers (`prosody_norms.json`, `pattern_notes.json`,
    `anchors.json`, and `ielts_band_descriptors.json` as offline fallback).
    When `use_qdrant_rag=True` (and QDRANT_URL + OPENAI_API_KEY are configured),
    replaces the static JSON rubric with live Band 1..9 descriptors + Yates et al. (2011)
    examiner guidelines retrieved from Qdrant (`D1..D5`).
    """

    def __init__(
        self,
        kb_dir: str | Path | None = None,
        *,
        use_qdrant_rag: bool = False,
        qdrant_collection: str | None = None,
    ):
        root = Path(__file__).resolve().parents[2]
        self.kb_dir = Path(kb_dir) if kb_dir is not None else (root / "data" / "rag_kb")
        self.descriptors = json.loads((self.kb_dir / "ielts_band_descriptors.json").read_text(encoding="utf-8"))
        self.prosody_norms = json.loads((self.kb_dir / "prosody_norms.json").read_text(encoding="utf-8"))
        self.pattern_notes = json.loads((self.kb_dir / "pattern_notes.json").read_text(encoding="utf-8"))
        self.anchors = json.loads((self.kb_dir / "anchors.json").read_text(encoding="utf-8"))
        self.use_qdrant_rag = bool(use_qdrant_rag)
        self.qdrant_collection = qdrant_collection or os.getenv("QDRANT_COLLECTION", "ielts_pronunciation_chunks")

    def _retrieve_qdrant_docs(self, card: Any, target_bands: list[int], guideline_k: int = 2) -> list[dict[str, Any]]:
        """Pull clean Band descriptors + hybrid-searched examiner guidelines from Qdrant."""
        from RAG_system.retriever import fetch_band_descriptors, hybrid_search

        band_docs = fetch_band_descriptors(target_bands, collection_name=self.qdrant_collection)
        if not band_docs:
            return []

        queries = _build_rag_queries(card, target_bands)
        seen_ids: set[Any] = {d.get("id") for d in band_docs}
        guideline_docs: list[dict[str, Any]] = []
        for q in queries:
            hits = hybrid_search(
                q,
                top_k=guideline_k + 2,
                filters=[("doc_type", "examiner_guideline")],
                collection_name=self.qdrant_collection,
            )
            for h in hits:
                hid = h.get("id")
                if hid in seen_ids:
                    continue
                seen_ids.add(hid)
                guideline_docs.append(h)
                if len(guideline_docs) >= guideline_k:
                    break
            if len(guideline_docs) >= guideline_k:
                break

        rag_docs: list[dict[str, Any]] = []
        for idx, raw in enumerate(band_docs + guideline_docs, start=1):
            rag_docs.append({
                "doc_id": f"D{idx}",
                "source": str(raw.get("source", "")),
                "page": int(raw.get("page", 0) or 0),
                "doc_type": str(raw.get("doc_type", "examiner_guideline")),
                "band": raw.get("band"),
                "score": round(float(raw.get("score", 0.0)), 4),
                "text": str(raw.get("text", "")).strip(),
            })
        return rag_docs

    def _format_rag_references_xml(self, rag_docs: list[dict[str, Any]]) -> str:
        lines = [
            '<rag_references warning="TÀI LIỆU QUY CHUẨN IELTS TRUY XUẤT TỪ QDRANT — DÙNG ĐỂ ĐỐI CHIẾU TIÊU CHÍ & TRÍCH DẪN BẰNG MÃ D1..Dk; KHÔNG PHẢI LỖI CỦA THÍ SINH NÀY">'
        ]
        for d in rag_docs:
            band_attr = f' band="{d["band"]}"' if d.get("band") is not None else ""
            excerpt = d["text"][:900]
            lines.append(
                f'  <doc id="{d["doc_id"]}" type="{d["doc_type"]}"{band_attr} '
                f'source="{d["source"]}" page="{d["page"]}">{excerpt}</doc>'
            )
        lines.append("</rag_references>")
        return "\n".join(lines)

    def retrieve_blocks(self, card: Any, *, use_qdrant: bool | None = None) -> dict[str, Any]:
        """Return XML-ready knowledge blocks + Qdrant RAG docs + anchor metadata for post-check."""
        target_bands = _target_bands_for_card(card)
        want_qdrant = self.use_qdrant_rag if use_qdrant is None else bool(use_qdrant)

        rag_docs: list[dict[str, Any]] = []
        rag_references_xml = ""
        rag_source = "local_kb"
        rubric_xml = ""

        if want_qdrant and _qdrant_env_ready():
            try:
                rag_docs = self._retrieve_qdrant_docs(card, target_bands, guideline_k=2)
                if rag_docs:
                    rag_references_xml = self._format_rag_references_xml(rag_docs)
                    rag_source = f"qdrant_hybrid:{self.qdrant_collection}"
            except Exception as exc:  # noqa: BLE001 - fall back cleanly to local KB on network issues
                LOGGER.warning("Qdrant RAG retrieval failed (%s); falling back to local KB.", exc)
                rag_docs = []

        # Local JSON rubric is used ONLY when Qdrant RAG is off or unavailable
        if not rag_docs:
            bands_map = self.descriptors.get("bands", {})
            rubric_lines = ["<rubric>"]
            for b in target_bands:
                entry = bands_map.get(str(b))
                if not entry:
                    continue
                rubric_lines.append(f"Band {entry['band']}: {entry['summary_vi']}")
                for ind, desc in entry["indicators"].items():
                    rubric_lines.append(f"  - {ind}: {desc}")
            rubric_lines.append("</rubric>")
            rubric_xml = "\n".join(rubric_lines)

        # 2. Prosody guide (chunking pauses & F0 intonation only; exclude speech/articulation speed)
        pros_lines = ["<prosody_guide>"]
        pros_lines.append(f"Nguồn chuẩn: {self.prosody_norms.get('metadata', {}).get('source', '')}")
        for metric_name, spec in self.prosody_norms.get("metrics", {}).items():
            if metric_name in ("speech_rate_wpm", "articulation_rate_sps"):
                continue
            pros_lines.append(
                f"- {metric_name}: P25={spec['p25']}, P50={spec['p50']}, P75={spec['p75']} | "
                f"thấp: {spec['labels_vi']['low']} | cao: {spec['labels_vi']['high']}"
            )
        pros_lines.append("</prosody_guide>")

        # 3. Exact lookup for each confirmed error_pattern
        notes_map = self.pattern_notes.get("patterns", {})
        pat_lines = ["<pattern_notes>"]
        if card.confirmed_patterns:
            for cp in card.confirmed_patterns:
                note = notes_map.get(cp.error_pattern) or notes_map.get("multi_phone")
                if not note:
                    continue
                pairs = ", ".join(note.get("minimal_pairs", [])[:3])
                drills = " | ".join(note.get("practice_sentences", [])[:2])
                pat_lines.append(
                    f"- {cp.pattern_id} ({cp.error_pattern} | FL={note.get('functional_load', cp.functional_load)}): "
                    f"{note['title_vi']}. Mẹo: {note['articulation_tip_vi']} "
                    f"Cặp tối thiểu: {pairs}. Câu mẫu: {drills}"
                )
        else:
            pat_lines.append("(Không có mẫu lỗi xác nhận để tra cứu.)")
        pat_lines.append("</pattern_notes>")

        # 4. Select 2 closest anchors by band distance + pattern overlap
        card_pats = {cp.error_pattern for cp in card.confirmed_patterns}
        anchor_list = self.anchors.get("anchors", [])
        ranked_anchors = sorted(
            anchor_list,
            key=lambda a: (
                abs(float(a["band"]) - float(card.band_center)),
                -len(card_pats & set(a.get("dominant_patterns", []))),
                0 if a.get("prosody_profile") == card.prosody_profile else 1,
            ),
        )[:2]

        anchor_lines = [
            '<anchor_examples warning="CHỈ HỌC CẤU TRÚC & ĐỘ KHẮT KHE — KHÔNG PHẢI THÍ SINH NÀY; CẤM CHÉP TỪ/TIMESTAMP/IPA TỪ ĐÂY">'
        ]
        anchor_forbidden_texts: list[str] = []
        for idx, anc in enumerate(ranked_anchors, start=1):
            ex = anc["example_output"]
            anchor_lines.append(f"--- Mẫu tham khảo {idx} (Band {anc['band']}) ---")
            anchor_lines.append(json.dumps(ex, ensure_ascii=False))
            anchor_forbidden_texts.append(ex.get("feedback_vi", ""))
            anchor_forbidden_texts.extend(ex.get("review_suggestions", []))
        anchor_lines.append("</anchor_examples>")

        return {
            "rubric_xml": rubric_xml,
            "rag_references_xml": rag_references_xml,
            "rag_docs": rag_docs,
            "rag_source": rag_source,
            "prosody_guide_xml": "\n".join(pros_lines),
            "pattern_notes_xml": "\n".join(pat_lines),
            "anchor_examples_xml": "\n".join(anchor_lines),
            "selected_anchor_ids": [a["id"] for a in ranked_anchors],
            "anchor_forbidden_texts": anchor_forbidden_texts,
        }
