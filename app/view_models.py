"""Pure-Python UI view-model builder (no Streamlit import).

`build_view_model` turns a demo fixture case, its EvidenceCard and the examiner run
metadata into a JSON-serialisable dict that the UI renders without re-computing anything.
"""
from __future__ import annotations

import json
from pathlib import Path
from functools import lru_cache
from typing import Any

from src.llm.evidence_card import DEFAULT_PATTERN_NOTES


@lru_cache(maxsize=1)
def _pattern_notes() -> dict:
    try:
        data = json.loads(DEFAULT_PATTERN_NOTES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data.get("patterns", {}) if isinstance(data, dict) else {}


def _title_vi(pattern_key: str) -> str:
    note = _pattern_notes().get(pattern_key, {})
    return note.get("title_vi") or pattern_key


def _word_row(w) -> dict[str, Any]:
    return {
        "word": w.word,
        "start_sec": float(w.start_sec),
        "end_sec": float(w.end_sec),
        "canonical_ipa": w.canonical_ipa,
        "spoken_ipa": w.spoken_ipa,
        "error_type": w.error_type,
        "severity": w.severity,
        "phone_edit_ratio": None if w.phone_edit_ratio is None else float(w.phone_edit_ratio),
    }


def build_view_model(case, card, meta) -> dict:
    out = meta.output

    openpa = None
    if case.openpa is not None:
        op = case.openpa
        openpa = {
            "accuracy": float(op.accuracy),
            "fluency": float(op.fluency),
            "prosodic": float(op.prosodic),
            "total": float(op.total),
        }

    patterns = []
    for cp in card.confirmed_patterns:
        words = []
        for ex in cp.examples:
            if ex["word"] not in words:
                words.append(ex["word"])
        patterns.append({
            "id": cp.pattern_id,
            "pattern": cp.error_pattern,
            "title_vi": _title_vi(cp.error_pattern),
            "load": cp.functional_load,
            "occurrences": int(cp.occurrences),
            "words": words,
            "examples": [
                {
                    "word": ex["word"],
                    "start_sec": float(ex["start_sec"]),
                    "end_sec": float(ex["end_sec"]),
                    "canonical_ipa": ex["canonical_ipa"],
                    "spoken_ipa": ex["spoken_ipa"],
                }
                for ex in cp.examples
            ],
        })

    raw_total = len(case.issues) + len(case.review_words)
    confirmed_n = sum(int(cp.occurrences) for cp in card.confirmed_patterns)
    review_n = len(card.review_only)
    filtering = {
        "confirmed_words": confirmed_n,
        "review_words": review_n,
        "dropped_words": max(0, raw_total - confirmed_n - review_n),
        "raw_total": raw_total,
    }

    violations_first = list(meta.violations_first_try)
    rag_docs = list(getattr(meta, "rag_docs", []) or [])
    rag_by_id = {d["doc_id"]: d for d in rag_docs if isinstance(d, dict) and d.get("doc_id")}
    rag_citations = []
    for c in getattr(out, "rag_citations", []) or []:
        ref = rag_by_id.get(c.doc_id, {})
        rag_citations.append({
            "doc_id": c.doc_id,
            "supports": c.supports,
            "source": ref.get("source", ""),
            "page": ref.get("page", 0),
            "doc_type": ref.get("doc_type", ""),
            "band": ref.get("band"),
        })

    postcheck = {
        "backend": meta.backend_used,
        "rag_source": getattr(meta, "rag_source", "local_kb"),
        "passed_first_try": bool(meta.passed_first_try),
        "retries": int(meta.retries_used),
        "violations": violations_first,
        "final_violations": list(meta.final_violations),
        "latency_sec": float(meta.latency_sec),
        "anchor_ids": list(meta.selected_anchor_ids),
        "band_clamped": any(v.startswith("band_out_of_range") for v in violations_first),
    }

    return {
        "sample": Path(case.audio_file).name,
        "audio_file": case.audio_file,
        "band": float(out.pronunciation_band),
        "band_range": [float(x) for x in card.suggested_band_range],
        "band_center": float(card.band_center),
        "openpa": openpa,
        "indicators": [
            {
                "indicator": i.indicator,
                "status": i.status,
                "judgement": i.judgement,
                "evidence_ids": list(i.evidence_ids),
                "doc_ids": list(getattr(i, "doc_ids", []) or []),
            }
            for i in out.indicator_assessment
        ],
        "rag_source": getattr(meta, "rag_source", "local_kb"),
        "rag_docs": rag_docs,
        "rag_citations": rag_citations,
        "patterns": patterns,
        "review": [
            {
                "word": r["word"],
                "start_sec": float(r["start_sec"]),
                "end_sec": float(r["end_sec"]),
                "note": r["note"],
            }
            for r in card.review_only
        ],
        "priority": [{"id": p.id, "why": p.why} for p in out.priority_patterns],
        "prosody_lines": list(card.prosody_summary_lines),
        "prosody_conclusion": card.prosody_conclusion_vi,
        "data_quality_note": card.data_quality_note,
        "feedback_vi": out.feedback_vi,
        "rubric_justification": out.rubric_justification,
        "drills": list(out.practice_drills),
        "postcheck": postcheck,
        "filtering": filtering,
        "raw_flagged": [_word_row(w) for w in list(case.issues) + list(case.review_words)],
    }


def vm_to_json(vm: dict) -> str:
    return json.dumps(vm, ensure_ascii=False, indent=2)
