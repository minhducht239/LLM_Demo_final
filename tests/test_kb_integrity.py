"""Acceptance: knowledge base is complete, single-scale (IELTS) and legacy rubric is gone (strategy §6)."""
import json
from collections import Counter
from pathlib import Path

from src.llm.validate import IELTSExaminerOutput

KB = Path(__file__).resolve().parents[1] / "data" / "rag_kb"


def _anchors() -> list[dict]:
    return json.loads((KB / "anchors.json").read_text(encoding="utf-8"))["anchors"]


def test_at_least_six_anchors_two_or_three_profiles_for_bands_5_6_7():
    anchors = _anchors()
    assert len(anchors) >= 6
    per_band = Counter(int(a["band"]) for a in anchors)
    for band in (5, 6, 7):
        assert 2 <= per_band[band] <= 3, per_band


def test_anchor_schema_and_source_notes():
    ids = set()
    for a in _anchors():
        assert a["id"] not in ids
        ids.add(a["id"])
        assert "authored by team" in a["source_note"]
        assert a["dominant_patterns"] and a["prosody_profile"]
        IELTSExaminerOutput.model_validate(a["example_output"])
        assert a["example_output"]["pronunciation_band"] == a["band"]


def test_anchor_patterns_exist_in_pattern_notes():
    notes = json.loads((KB / "pattern_notes.json").read_text(encoding="utf-8"))["patterns"]
    for a in _anchors():
        for p in a["dominant_patterns"]:
            assert p in notes, f"{a['id']}: {p} has no pattern note"


def test_anchors_do_not_reuse_demo_clip_words():
    demo_words = {"suitcase", "rushed", "wrong", "preschool"}
    blob = json.dumps(_anchors(), ensure_ascii=False).lower()
    assert not any(w in blob for w in demo_words)


def test_legacy_rubric_and_retriever_removed():
    assert not (KB / "ielts_pronunciation_rubric.json").exists()
    import src.rag.retriever as r
    assert not hasattr(r, "RubricRAGRetriever")
    assert hasattr(r, "DeterministicIELTSRetriever")


def test_requirements_drop_unused_vector_stack():
    req = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "faiss" not in req and "sentence-transformers" not in req
    assert "requests" in req or "ollama" in req
