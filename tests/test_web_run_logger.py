"""Unit tests for saving stage-by-stage live web demo outputs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from app.view_models import build_view_model
from src.demo.fixture_loader import load_fixture_cases, run_case
from src.demo.run_logger import save_live_run
from src.llm.evidence_filter import filter_flagged_words
from src.llm.examiner import IELTSLLMExaminer

FIXTURE = Path(__file__).parent / "fixtures" / "demo_results.json"


def test_save_live_run_writes_all_eight_stage_artifacts(tmp_path):
    case = load_fixture_cases(FIXTURE)[0]
    confirmed, review = filter_flagged_words(case.issues, case.review_words)
    card, meta = run_case(case, IELTSLLMExaminer(backend="fallback"))
    vm = build_view_model(case, card, meta)
    assessment = SimpleNamespace(
        band_range=card.suggested_band_range,
        reason="",
        issues=case.issues,
        review_words=case.review_words,
        evidence=case.report,
        openpa=case.openpa,
        openpa_words=[],
        scoring_source="openpa_calibrated_band",
    )

    out_dir = save_live_run(
        audio_bytes=b"RIFF\x00\x00\x00\x00WAVE",
        audio_name="suitcase_hjk.wav",
        extension="wav",
        assessment=assessment,
        confirmed_words=confirmed,
        review_words=review,
        card=card,
        meta=meta,
        vm=vm,
        base_dir=tmp_path,
    )

    expected = [
        "01_audio.wav",
        "02_acoustic_phase_a.json",
        "03_filtered_evidence_card.json",
        "04_evidence_card.xml",
        "05_rag_retrieved.json",
        "06_llm_prompt.txt",
        "07_llm_output_and_postcheck.json",
        "08_view_model.json",
    ]
    for fname in expected:
        assert (out_dir / fname).exists(), f"Missing {fname}"

    phase_a = json.loads((out_dir / "02_acoustic_phase_a.json").read_text(encoding="utf-8"))
    assert phase_a["audio_name"] == "suitcase_hjk.wav"
    assert phase_a["evidence"]["transcript"] == case.report.transcript

    prompt_txt = (out_dir / "06_llm_prompt.txt").read_text(encoding="utf-8")
    assert "=== SYSTEM_PROMPT ===" in prompt_txt
    assert "<candidate_report" in prompt_txt

    post = json.loads((out_dir / "07_llm_output_and_postcheck.json").read_text(encoding="utf-8"))
    assert post["backend_used"] == "deterministic_fallback"
    assert post["output"]["pronunciation_band"] == meta.output.pronunciation_band


def test_save_live_run_handles_rejected_phase_a_clip(tmp_path):
    assessment = SimpleNamespace(
        band_range=None,
        reason="Đoạn thu quá ngắn (< 3s)",
        issues=[],
        review_words=[],
        evidence=None,
        openpa=None,
        openpa_words=[],
        scoring_source="rejected",
    )
    out_dir = save_live_run(
        audio_bytes=b"FAKEWAV",
        audio_name="short_clip.wav",
        extension="wav",
        assessment=assessment,
        base_dir=tmp_path,
    )
    assert (out_dir / "01_audio.wav").exists()
    phase_a = json.loads((out_dir / "02_acoustic_phase_a.json").read_text(encoding="utf-8"))
    assert phase_a["band_range"] is None
    assert "quá ngắn" in phase_a["reason"]
    assert not (out_dir / "07_llm_output_and_postcheck.json").exists()
