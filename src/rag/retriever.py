"""TV2 — Rubric & Anchor RAG Retriever (L1-agnostic).

Day 1–2 starter uses deterministic keyword/band-aware retrieval over
`data/rag_kb/ielts_pronunciation_rubric.json`. TV2 extends this with
FAISS + `sentence-transformers/all-MiniLM-L6-v2` and Multi-L1 Anchor Bank.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.schemas import AcousticEvidenceReport


class RubricRAGRetriever:
    """Retrieves relevant IELTS Pronunciation Band Descriptors & Functional Load rules."""

    def __init__(self, kb_path: str | Path = "data/rag_kb/ielts_pronunciation_rubric.json"):
        self.kb_path = Path(kb_path)
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.kb: dict[str, Any] = json.load(f)

    def retrieve_context(
        self,
        evidence: AcousticEvidenceReport | None = None,
        estimated_band: float | None = None,
        top_k_bands: int = 3,
    ) -> str:
        """Return formatted rubric + functional load context tailored to the acoustic profile."""
        descriptors = self.kb.get("band_descriptors", [])
        if estimated_band is not None:
            ranked = sorted(descriptors, key=lambda d: abs(float(d["band"]) - estimated_band))
            selected = ranked[:top_k_bands]
        elif evidence is not None:
            # Heuristic band estimate from mispronounced word rate when LoRA is not used
            rate = evidence.mispronounced_word_rate
            approx_band = 8.0 if rate < 0.08 else (7.0 if rate < 0.15 else (6.0 if rate < 0.28 else 5.0))
            ranked = sorted(descriptors, key=lambda d: abs(float(d["band"]) - approx_band))
            selected = ranked[:top_k_bands]
        else:
            selected = descriptors

        lines = ["### Official IELTS Pronunciation Band Descriptors (Retrieved)"]
        for item in sorted(selected, key=lambda d: d["band"], reverse=True):
            lines.append(f"- **{item['title']}**: {item['criteria']} [Signals: {item['acoustic_signals']}]")

        lines.append("\n### L1-Agnostic Functional Load Guidelines")
        for rule in self.kb.get("functional_load_rules", []):
            lines.append(f"- [{rule['severity'].upper()} impact] {rule['rule']} -> {rule['ielts_impact']}")

        return "\n".join(lines)


class DeterministicIELTSRetriever:
    """B2 — Deterministic 4-file IELTS Knowledge Base Retriever (zero vector DB).

    Reads:
      - data/rag_kb/ielts_band_descriptors.json (3 adjacent bands around band_center)
      - data/rag_kb/prosody_norms.json          (empirical percentile descriptions)
      - data/rag_kb/pattern_notes.json          (exact lookup by error_pattern key)
      - data/rag_kb/anchors.json                (2 closest anchors by band & pattern overlap)
    """

    def __init__(self, kb_dir: str | Path | None = None):
        root = Path(__file__).resolve().parents[2]
        self.kb_dir = Path(kb_dir) if kb_dir is not None else (root / "data" / "rag_kb")
        self.descriptors = json.loads((self.kb_dir / "ielts_band_descriptors.json").read_text(encoding="utf-8"))
        self.prosody_norms = json.loads((self.kb_dir / "prosody_norms.json").read_text(encoding="utf-8"))
        self.pattern_notes = json.loads((self.kb_dir / "pattern_notes.json").read_text(encoding="utf-8"))
        self.anchors = json.loads((self.kb_dir / "anchors.json").read_text(encoding="utf-8"))

    def retrieve_blocks(self, card: Any) -> dict[str, Any]:
        """Return deterministic XML-ready knowledge blocks + anchor metadata for post-check."""
        # 1. Three adjacent integer bands around card.band_center
        center_int = max(2, min(8, round(float(card.band_center))))
        band_keys = [str(b) for b in (center_int - 1, center_int, center_int + 1)]
        bands_map = self.descriptors.get("bands", {})
        rubric_lines = ["<rubric>"]
        for bk in band_keys:
            entry = bands_map.get(bk)
            if not entry:
                continue
            rubric_lines.append(f"Band {entry['band']}: {entry['summary_vi']}")
            for ind, desc in entry["indicators"].items():
                rubric_lines.append(f"  - {ind}: {desc}")
        rubric_lines.append("</rubric>")

        # 2. Prosody guide
        pros_lines = ["<prosody_guide>"]
        pros_lines.append(f"Nguồn chuẩn: {self.prosody_norms.get('metadata', {}).get('source', '')}")
        for metric_name, spec in self.prosody_norms.get("metrics", {}).items():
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
            "rubric_xml": "\n".join(rubric_lines),
            "prosody_guide_xml": "\n".join(pros_lines),
            "pattern_notes_xml": "\n".join(pat_lines),
            "anchor_examples_xml": "\n".join(anchor_lines),
            "selected_anchor_ids": [a["id"] for a in ranked_anchors],
            "anchor_forbidden_texts": anchor_forbidden_texts,
        }
