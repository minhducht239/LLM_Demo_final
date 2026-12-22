"""Acceptance: offline demo pipeline  demo_results.json -> EvidenceCard -> examiner -> post-check."""
import json
from pathlib import Path

from src.demo.fixture_loader import FixtureCase, load_fixture_cases, run_case
from src.llm.examiner import IELTSLLMExaminer
from src.llm.validate import validate_examiner_output
from src.rag.retriever import DeterministicIELTSRetriever

FIXTURE = Path(__file__).parent / "fixtures" / "demo_results.json"


def test_loads_three_cases_with_typed_evidence():
    cases = load_fixture_cases(FIXTURE)
    assert [c.audio_file for c in cases] == ["suitcase_hjk.wav", "suitcase_hqtv.wav", "suitcase_pnv.wav"]
    c = cases[0]
    assert isinstance(c, FixtureCase)
    assert c.report.prosody.speech_rate_wpm == 131.9
    assert c.openpa.total == 7.1368
    assert {w.word for w in c.issues} >= {"rush", "rushed"}
    assert all(w.error_type != "none" for w in c.issues)


def test_every_case_runs_offline_and_passes_postcheck():
    for case in load_fixture_cases(FIXTURE):
        card, meta = run_case(case)  # default backend: deterministic fallback, no network
        assert meta.backend_used == "deterministic_fallback"
        lo, hi = card.suggested_band_range
        assert lo - 0.5 <= meta.output.pronunciation_band <= hi + 0.5
        res = validate_examiner_output(meta.output.model_dump(), card,
                                       DeterministicIELTSRetriever().retrieve_blocks(card)["anchor_forbidden_texts"])
        assert res.valid, (case.audio_file, res.violations)
        assert meta.output.feedback_vi.strip()


def test_hqtv_is_flagged_low_asr_quality_in_card():
    case = [c for c in load_fixture_cases(FIXTURE) if c.audio_file == "suitcase_hqtv.wav"][0]
    card, _ = run_case(case)
    assert "độ tin cậy asr" in card.data_quality_note.lower()


def test_bad_llm_output_is_sanitized_not_returned_raw():
    case = load_fixture_cases(FIXTURE)[0]
    card, _ = run_case(case)
    bad = {
        "pronunciation_band": 9.0, "band_range_used": [8.0, 9.0],
        "indicator_assessment": [{"indicator": "control", "evidence_ids": ["P99"], "judgement": "x", "status": "assessed"}],
        "rubric_justification": "x", "priority_patterns": [{"id": "P99", "why": "x"}],
        "review_suggestions": [], "feedback_vi": "Lỗi ở `elephant` (99.90s).", "practice_drills": [],
    }
    examiner = IELTSLLMExaminer(llm_fn=lambda s, u, t: json.dumps(bad))
    meta = examiner.examine(card)
    assert not meta.passed_first_try and meta.retries_used == 1
    lo, hi = card.suggested_band_range
    assert lo - 0.5 <= meta.output.pronunciation_band <= hi + 0.5
    assert "elephant" not in meta.output.feedback_vi
    assert all(p.id != "P99" for p in meta.output.priority_patterns)
