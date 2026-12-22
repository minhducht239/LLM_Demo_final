"""Acceptance: CEFR removed from user-facing output & config (ADR 0003); IELTS band range instead."""
import dataclasses
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NO_CEFR = [
    "src/pronunciation.py", "src/acoustic/openpa_scorer.py", "src/llm/local_feedback.py",
    "configs/config.yaml", "README.md", "demo_bundle/README.md", "GLOSSARY.md", "app/streamlit_app.py",
]


def test_no_cefr_mentions_outside_adr():
    offenders = {}
    for rel in NO_CEFR:
        text = (ROOT / rel).read_text(encoding="utf-8")
        hits = [m.group(0) for m in re.finditer(r"(?i)cefr|\b[ABC][12]\b(?=\s*(?:/|–|-|,|\)|$))", text)]
        if hits:
            offenders[rel] = hits[:3]
    assert not offenders, offenders


def test_pronunciation_result_exposes_ielts_band_range_not_level():
    from src.pronunciation import PronunciationResult
    names = {f.name for f in dataclasses.fields(PronunciationResult)}
    assert "level" not in names
    assert "band_range" in names


def test_config_points_to_new_kb_and_has_no_cefr_cutoffs():
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    assert (ROOT / cfg["rag"]["kb_path"]).is_dir()
    assert "ielts_pronunciation_rubric.json" not in cfg["rag"]["kb_path"]
    assert "minimum_total_scores" not in cfg.get("openpa", {})
    assert "maximum_mean_phone_edit_ratios" not in cfg["pronunciation_reference"]
