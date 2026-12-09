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
