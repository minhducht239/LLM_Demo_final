"""Persist stage-by-stage outputs for every live web demo upload/recording."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any

from src.llm.examiner import SYSTEM_PROMPT

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_WEB_RUNS_DIR = ROOT_DIR / "outputs" / "web_runs"


def _runs_root(base_dir: str | Path | None = None) -> Path:
    if base_dir is not None:
        return Path(base_dir)
    env_dir = os.environ.get("WEB_RUNS_DIR")
    return Path(env_dir) if env_dir else DEFAULT_WEB_RUNS_DIR


def _safe_stem(name: str) -> str:
    stem = Path(name or "live_clip").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return (cleaned or "live_clip")[:40]


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_live_run(
    *,
    audio_bytes: bytes,
    audio_name: str,
    extension: str,
    assessment: Any,
    confirmed_words: list[Any] | None = None,
    review_words: list[Any] | None = None,
    card: Any | None = None,
    meta: Any | None = None,
    vm: dict[str, Any] | None = None,
    error: str | None = None,
    base_dir: str | Path | None = None,
) -> Path:
    """Save every pipeline stage's output into `outputs/web_runs/<ts>_<stem>_<hash8>/`."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest = sha256(audio_bytes).hexdigest()[:8]
    run_dir = _runs_root(base_dir) / f"{ts}_{_safe_stem(audio_name)}_{digest}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 01. Raw uploaded/recorded audio
    ext = (extension or "wav").lstrip(".").lower()
    (run_dir / f"01_audio.{ext}").write_bytes(audio_bytes)

    # 02. Phase A — Acoustic Grounding Engine (Whisper + KoelLabs + Praat + OpenPA)
    phase_a = {
        "audio_name": audio_name,
        "extension": ext,
        "audio_sha256": sha256(audio_bytes).hexdigest(),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "scoring_source": getattr(assessment, "scoring_source", None),
        "band_range": list(assessment.band_range) if getattr(assessment, "band_range", None) else None,
        "reason": getattr(assessment, "reason", ""),
        "openpa": getattr(assessment, "openpa", None),
        "openpa_words": getattr(assessment, "openpa_words", []),
        "evidence": getattr(assessment, "evidence", None),
        "raw_issues": getattr(assessment, "issues", []),
        "raw_review_words": getattr(assessment, "review_words", []),
    }
    _write_json(run_dir / "02_acoustic_phase_a.json", phase_a)

    # 03 & 04. Stage A6 Filtering + Stage B1 EvidenceCard (JSON + XML)
    if card is not None:
        card_payload = {
            "sample_id": card.sample_id,
            "duration_sec": card.duration_sec,
            "scored_words": card.scored_words,
            "suggested_band_range": list(card.suggested_band_range),
            "band_center": card.band_center,
            "openpa": card.openpa,
            "confirmed_words_after_filter": confirmed_words or [],
            "review_words_after_filter": review_words or [],
            "confirmed_patterns": card.confirmed_patterns,
            "review_only": card.review_only,
            "prosody_summary_lines": card.prosody_summary_lines,
            "prosody_conclusion_vi": card.prosody_conclusion_vi,
            "prosody_profile": card.prosody_profile,
            "asr_confidence": card.asr_confidence,
            "data_quality_note": card.data_quality_note,
        }
        _write_json(run_dir / "03_filtered_evidence_card.json", card_payload)
        (run_dir / "04_evidence_card.xml").write_text(card.rendered_xml, encoding="utf-8")

    # 05, 06, 07. Stage B2 RAG + Stage B3 Prompt & LLM Output + Stage B4 Post-Check
    if meta is not None:
        rag_payload = {
            "rag_source": getattr(meta, "rag_source", "local_kb"),
            "selected_anchor_ids": list(getattr(meta, "selected_anchor_ids", []) or []),
            "rag_docs": list(getattr(meta, "rag_docs", []) or []),
        }
        _write_json(run_dir / "05_rag_retrieved.json", rag_payload)

        user_prompt = getattr(meta, "user_prompt", "") or ""
        prompt_text = (
            "=== SYSTEM_PROMPT ===\n"
            + SYSTEM_PROMPT
            + "\n\n=== USER_PROMPT ===\n"
            + user_prompt
            + "\n"
        )
        (run_dir / "06_llm_prompt.txt").write_text(prompt_text, encoding="utf-8")

        llm_payload = {
            "backend_used": meta.backend_used,
            "rag_source": getattr(meta, "rag_source", "local_kb"),
            "passed_first_try": meta.passed_first_try,
            "retries_used": meta.retries_used,
            "violations_first_try": list(meta.violations_first_try),
            "final_violations": list(meta.final_violations),
            "latency_sec": meta.latency_sec,
            "error": error,
            "output": meta.output,
        }
        _write_json(run_dir / "07_llm_output_and_postcheck.json", llm_payload)

    # 08. Final UI View Model
    if vm is not None:
        _write_json(run_dir / "08_view_model.json", vm)

    return run_dir
