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


def test_speed_comments_are_flagged_and_prompt_omits_speech_rate():
    from src.rag.retriever import DeterministicIELTSRetriever

    res = validate_examiner_output(_out("Tốc độ nói 131.9 wpm khá tự nhiên, lỗi P1 ở `rush`."), _card())
    assert not res.valid
    assert any(v.startswith("speed_comment_in_feedback") for v in res.violations)

    blocks = DeterministicIELTSRetriever().retrieve_blocks(_card())
    assert "speech_rate_wpm" not in blocks["prosody_guide_xml"]
    assert "articulation_rate_sps" not in blocks["prosody_guide_xml"]


def test_rag_doc_id_validation_catches_unknown_and_missing_citations():
    bad_missing = _out("Lỗi P1 ở `rush` (34.26s).")
    res_miss = validate_examiner_output(bad_missing, _card(), allowed_doc_ids=["D1", "D2", "D3"])
    assert not res_miss.valid
    assert any(v.startswith("missing_rag_grounding") for v in res_miss.violations)

    bad_id = _out(
        "Lỗi P1 ở `rush` (34.26s).",
        rag_citations=[{"doc_id": "D9", "supports": "Bịa nguồn"}],
    )
    res_bad = validate_examiner_output(bad_id, _card(), allowed_doc_ids=["D1", "D2"], sanitize=True)
    assert any(v.startswith("unknown_rag_doc_id") for v in res_bad.violations)
    assert res_bad.output is not None and res_bad.output.rag_citations == []

    good = _out(
        "Lỗi P1 ở `rush` (34.26s).",
        rag_citations=[{"doc_id": "D1", "supports": "Khớp mô tả Band 6 Pronunciation"}],
    )
    res_ok = validate_examiner_output(good, _card(), allowed_doc_ids=["D1", "D2"])
    assert res_ok.valid, res_ok.violations


def test_band_aware_pdf_chunker_extracts_nine_clean_pronunciation_bands():
    from pathlib import Path
    from RAG_system.chunking import extract_pronunciation_band_chunks
    from src.rag.retriever import _target_bands_for_card

    pdf = Path(__file__).resolve().parents[1] / "ielts-speaking-band-descriptors.pdf"
    if pdf.exists():
        chunks = extract_pronunciation_band_chunks(pdf)
        assert [c["band"] for c in chunks] == list(range(1, 10))
        assert all(c["doc_type"] == "band_descriptor" for c in chunks)
        # Ensure Band 6 Pronunciation is not contaminated by Fluency & Coherence column
        band6 = next(c for c in chunks if c["band"] == 6)
        assert "Uses a range of phonological features" in band6["text"]
        assert "self-correction" not in band6["text"]

    # Odd band 7 inside [6.0, 7.0] pulls neighboring even band 8 automatically
    assert _target_bands_for_card(_card()) == [6, 7, 8]
