"""Acceptance: UI view-model is pure data (testable without Streamlit) and the app boots offline."""
from pathlib import Path

import pytest

from app.view_models import build_view_model
from src.demo.fixture_loader import load_fixture_cases, run_case

FIXTURE = Path(__file__).parent / "fixtures" / "demo_results.json"
ROOT = Path(__file__).resolve().parents[1]


def _vm(i: int = 0):
    case = load_fixture_cases(FIXTURE)[i]
    card, meta = run_case(case)
    return case, card, meta, build_view_model(case, card, meta)


def test_view_model_sections_and_types():
    case, card, meta, vm = _vm()
    assert vm["sample"] == "suitcase_hjk.wav"
    assert vm["band"] == meta.output.pronunciation_band
    assert vm["band_range"] == list(card.suggested_band_range)
    assert [r["indicator"] for r in vm["indicators"]] == [i.indicator for i in meta.output.indicator_assessment]
    assert {"id", "pattern", "load", "occurrences", "words"} <= set(vm["patterns"][0])
    assert vm["review"] and {"word", "start_sec", "note"} <= set(vm["review"][0])
    assert {"backend", "passed_first_try", "retries", "violations", "latency_sec"} <= set(vm["postcheck"])
    assert len(vm["prosody_lines"]) >= 2
    assert all("wpm" not in line.lower() and "sps" not in line.lower() for line in vm["prosody_lines"])
    assert vm["openpa"]["total"] == pytest.approx(7.1368)


def test_view_model_words_only_come_from_the_card():
    case, card, meta, vm = _vm(2)
    allowed = {ex["word"] for p in card.confirmed_patterns for ex in p.examples} | {r["word"] for r in card.review_only}
    shown = {w for row in vm["patterns"] for w in row["words"]} | {r["word"] for r in vm["review"]}
    assert shown <= allowed


def test_all_three_clips_build():
    for i in range(3):
        assert _vm(i)[3]["band"] >= 1.0


def test_streamlit_app_boots_offline_with_ielts_band_metric():
    at = pytest.importorskip("streamlit.testing.v1").AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("IELTS" in m.label for m in at.metric)
