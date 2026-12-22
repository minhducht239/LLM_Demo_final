"""Acceptance: cluster-aware error_pattern keys (strategy §4 A6) exist and have KB notes."""
import json
from pathlib import Path

from src.acoustic.segmental import _infer_pattern_key

KB = Path(__file__).resolve().parents[1] / "data" / "rag_kb" / "pattern_notes.json"


def _notes() -> dict:
    return json.loads(KB.read_text(encoding="utf-8"))["patterns"]


def test_final_cluster_deletion_key_names_the_cluster():
    # "rushed" /ɹ ʌ ʃ t/ -> spoken without the final /ʃ t/ cluster
    key = _infer_pattern_key(("ɹ", "ʌ", "ʃ", "t"), ("ɹ", "ʌ"), "deletion", changed=3)
    assert key == "del_final_cluster:ʃt"


def test_onset_cluster_reduction_key_names_the_cluster():
    # "stop" /s t ɑ p/ -> spoken /t ɑ p/
    key = _infer_pattern_key(("s", "t", "ɑ", "p"), ("t", "ɑ", "p"), "deletion", changed=0)
    assert key == "cluster_onset:st"


def test_single_final_deletion_and_substitution_keys_unchanged():
    assert _infer_pattern_key(("w", "eɪ", "z"), ("w", "eɪ"), "deletion", changed=2) == "del_final:z"
    assert _infer_pattern_key(("ɹ", "ʌ", "ʃ"), ("ɹ", "ɑ", "ʃ"), "substitution", changed=1) == "sub:ʌ>ɑ"


def test_new_keys_have_complete_pattern_notes():
    notes = _notes()
    for key in ("del_final_cluster:ʃt", "del_final_cluster:st", "cluster_onset:st", "cluster_onset:str"):
        assert key in notes, f"missing KB note for {key}"
    for key, note in notes.items():
        for field in ("title_vi", "functional_load", "articulation_tip_vi", "minimal_pairs", "practice_sentences"):
            assert note.get(field), f"{key}: empty field {field}"
        assert note["functional_load"] in {"low", "medium", "high"}
        assert len(note["practice_sentences"]) >= 2
