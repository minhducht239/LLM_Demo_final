"""Acceptance: post-check (strategy §8) catches unknown words/timestamps and sanitizes them."""
from src.llm.evidence_card import ConfirmedPattern, EvidenceCard
from src.llm.validate import validate_examiner_output


def _card() -> EvidenceCard:
    return EvidenceCard(
        sample_id="t", duration_sec=60.0, scored_words=100, openpa=None,
        suggested_band_range=(6.0, 7.0), band_center=6.5,
        confirmed_patterns=[ConfirmedPattern(
            pattern_id="P1", error_pattern="sub:ʌ>ɑ", functional_load="medium", occurrences=2,
            examples=[{"word": "rush", "start_sec": 34.26, "end_sec": 34.68,
                       "canonical_ipa": "ɹ ʌ ʃ", "spoken_ipa": "ɹ ɑ ʃ"}],
        )],
        review_only=[{"word": "suitcase", "start_sec": 40.08, "end_sec": 41.0, "note": "x"}],
        prosody_summary_lines=[], prosody_conclusion_vi="", prosody_profile="moderate_natural",
        asr_confidence=0.91, data_quality_note="", rendered_xml="<candidate_report/>",
    )


def _out(feedback: str, **over) -> dict:
    base = {
        "pronunciation_band": 6.5, "band_range_used": [6.0, 7.0],
        "indicator_assessment": [{"indicator": "control", "evidence_ids": ["P1"],
                                  "judgement": "ok", "status": "assessed"}],
        "rubric_justification": "ok", "priority_patterns": [{"id": "P1", "why": "lặp"}],
        "review_suggestions": ["nghe lại suitcase 40.08s"], "feedback_vi": feedback,
        "practice_drills": ["a"],
    }
    base.update(over)
    return base


def test_clean_output_passes():
    res = validate_examiner_output(_out("Lỗi P1 ở `rush` (34.26s) lặp lại."), _card())
    assert res.valid, res.violations


def test_unknown_quoted_word_is_a_violation():
    res = validate_examiner_output(_out("Bạn nói sai `elephant` ở 34.26s."), _card())
    assert not res.valid
    assert any(v.startswith("unknown_words_in_feedback") for v in res.violations)


def test_unknown_timestamp_is_a_violation():
    res = validate_examiner_output(_out("Lỗi P1 ở `rush` (12.30s)."), _card())
    assert any(v.startswith("unknown_timestamps_in_feedback") for v in res.violations)


def test_sanitize_removes_bad_words_timestamps_and_ids_so_output_revalidates():
    bad = _out(
        "Lỗi ở `elephant` (99.90s) và `rush` (34.26s).",
        priority_patterns=[{"id": "P1", "why": "x"}, {"id": "P9", "why": "y"}],
    )
    res = validate_examiner_output(bad, _card(), sanitize=True)
    assert res.output is not None
    assert "elephant" not in res.output.feedback_vi and "99.90" not in res.output.feedback_vi
    assert [p.id for p in res.output.priority_patterns] == ["P1"]
    again = validate_examiner_output(res.output.model_dump(), _card())
    assert again.valid, again.violations


def test_band_outside_range_is_clamped_only_when_sanitizing():
    hi = _out("Lỗi P1 ở `rush`.", pronunciation_band=9.0)
    assert not validate_examiner_output(hi, _card()).valid
    res = validate_examiner_output(hi, _card(), sanitize=True)
    assert res.band_clamped and res.output.pronunciation_band == 7.5


# --- adversarial gaps found by independent review ---------------------------------------
import re


def test_curly_and_guillemet_quoted_unknown_words_are_caught():
    for fb in ("Bạn nói sai “elephant” ở 34.26s.", "Bạn nói sai «elephant» ở 34.26s."):
        res = validate_examiner_output(_out(fb), _card())
        assert any(v.startswith("unknown_words_in_feedback") for v in res.violations), fb


def test_comma_decimal_and_integer_second_timestamps_are_caught():
    for fb in ("Lỗi `rush` ở 99,5 s.", "Lỗi `rush` ở giây thứ 99.", "Lỗi `rush` tại 99s."):
        res = validate_examiner_output(_out(fb), _card())
        assert any(v.startswith("unknown_timestamps_in_feedback") for v in res.violations), fb


def test_integer_second_near_a_known_timestamp_is_allowed():
    res = validate_examiner_output(_out("Lỗi `rush` ở khoảng giây thứ 34."), _card())
    assert res.valid, res.violations


def test_sanitize_leaves_readable_text_without_dangling_connectors():
    bad = _out("Lỗi ở `elephant` (99.90s) và `rush` (34.26s), tại giây thứ 99 và 12,5 s nữa.")
    out = validate_examiner_output(bad, _card(), sanitize=True).output
    assert out is not None
    assert not re.search(r"\b(và|ở|tại)\s*[,.]", out.feedback_vi), out.feedback_vi
    assert "99" not in out.feedback_vi and "12,5" not in out.feedback_vi
    assert validate_examiner_output(out.model_dump(), _card()).valid


def test_forged_band_range_used_is_overwritten_by_the_card_range():
    res = validate_examiner_output(_out("Lỗi P1 ở `rush`.", band_range_used=[1.0, 9.0]), _card(), sanitize=True)
    assert tuple(res.output.band_range_used) == (6.0, 7.0)
