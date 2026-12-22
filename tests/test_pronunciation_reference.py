import json
from pathlib import Path
from unittest.mock import Mock

from src.acoustic.openpa_scorer import (
    OpenPAResult,
    OpenPAUtteranceScore,
    OpenPAWordScore,
    split_words_into_chunks,
)
from src.acoustic.segmental import (
    _CTC_EQUIVALENTS,
    _ENGLISH_PHONES,
    _dictionary_pronunciations,
    _fit_pronunciation,
    is_function_word,
)
from src.asr.transcriber import WordTimestamp
from src.llm.evidence_card import map_openpa_to_ielts_range
from src.llm.local_feedback import generate_feedback
from src.pronunciation import PronunciationAssessor
from src.schemas import AcousticEvidenceReport


def test_low_coverage_preserves_evidence_without_assigning_a_band():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    issue = next(word for word in report.words if word.error_type != "none")
    report = report.model_copy(update={"words": [issue]})

    result = PronunciationAssessor(builder=Mock()).assess_evidence(report)

    assert result.band_range is None
    assert result.issues == [issue]


def test_sufficient_evidence_returns_ielts_band_range():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    report = report.model_copy(update={
        "words": [word.model_copy(update={"phone_edit_ratio": 0.17}) for word in report.words],
    })

    result = PronunciationAssessor(builder=Mock()).assess_evidence(report)

    assert result.band_range == (6.0, 7.0)
    assert result.issues == [word for word in report.words if word.error_type != "none"]


def test_acoustic_disagreement_is_reviewable_without_claiming_a_substitution():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    word = report.words[0].model_copy(update={
        "canonical_ipa": "θ ɪ ŋ k",
        "spoken_ipa": "s ɪ",
        "phone_edit_ratio": 0.75,
    })
    report = report.model_copy(update={"words": [word]})

    result = PronunciationAssessor(builder=Mock()).assess_evidence(report)

    assert result.band_range is None
    assert result.issues == []
    assert result.review_words == [word]


def test_koellabs_75_non_special_ipa_tokens_are_fully_mapped():
    koellabs_tokens = [
        "n", "t", "s", "sʰ", "a", "ɪ", "ĩ", "l", "ə", "ə̥", "ə̃", "d", "ɛ", "e", "k",
        "i", "ĩ", "m", "o", "oʊ̃", "oʊ", "p", "z", "b", "v", "f", "j", "r", "u", "w",
        "ɔ", "æ", "ʊ", "ɒ", "ɾ", "ɾ̃", "ʃ", "h", "θ", "θʰ", "eɪ", "ŋ", "ŋ̍", "ð", "ɡ",
        "ɜ", "aɪ", "aɪ̃", "ʌ", "x", "əʊ", "n̩", "ɑ", "ʒ", "dʒ", "l̩", "ɑ̃", "β", "aʊ",
        "ɨ", "ʔ", "ɛ̃", "ɔɪ", "ɣ", "kʰ", "ɹ", "ɝ", "tʃ", "pʰ", "ɦ", "ɚ", "ʉ", "æ̃",
        "ʊ̃", "m̩",
    ]
    unmapped = [tok for tok in koellabs_tokens if tok not in _ENGLISH_PHONES and tok not in _CTC_EQUIVALENTS]
    assert unmapped == []


def test_uk_non_rhotic_variant_and_final_consonant_deletion():
    # UK non-rhotic "car" /k ɑ/ should match CMUdict ["K", "AA1", "R"]
    car_variants = _dictionary_pronunciations([["K", "AA1", "R"]], include_uk_non_rhotic=True)
    assert ("k", "ɑ") in car_variants
    assert _fit_pronunciation(car_variants, ("k", "ɑ")) == (("k", "ɑ"), "none", None)

    # Final consonant deletion: "like" /l aɪ k/ spoken as /l aɪ/
    like_variants = _dictionary_pronunciations([["L", "AY1", "K"]])
    assert _fit_pronunciation(like_variants, ("l", "aɪ")) == (("l", "aɪ", "k"), "deletion", 2)

    assert is_function_word("The")
    assert not is_function_word("comfortable")


def test_openpa_chunking_and_ielts_band_mapping():
    words = [
        WordTimestamp(word=f"word{i}", start_sec=i * 1.0, end_sec=i * 1.0 + 0.6, confidence=0.95)
        for i in range(40)
    ]
    # Insert a clear pause between word 19 and 20
    words[20] = WordTimestamp(word="word20", start_sec=21.2, end_sec=21.8, confidence=0.95)
    for i in range(21, 40):
        words[i] = WordTimestamp(word=f"word{i}", start_sec=21.2 + (i - 20) * 1.0, end_sec=21.8 + (i - 20) * 1.0, confidence=0.95)

    chunks = split_words_into_chunks(words, total_duration_sec=42.0, max_chunk_sec=28.0, pause_threshold_sec=0.25)
    assert len(chunks) == 2
    assert all((end - start) <= 28.0 for start, end, _ in chunks)

    assert map_openpa_to_ielts_range(8.8)[0] == (7.5, 8.5)
    assert map_openpa_to_ielts_range(7.4)[0] == (6.0, 7.0)
    assert map_openpa_to_ielts_range(6.0)[0] == (5.0, 6.0)
    assert map_openpa_to_ielts_range(4.2)[0] == (3.5, 4.5)


def test_openpa_scoring_integrates_with_evidence_gate():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    report_ok = report.model_copy(update={
        "words": [word.model_copy(update={"phone_edit_ratio": 0.17}) for word in report.words],
    })
    openpa_res = OpenPAResult(
        transcript=report.transcript,
        utterance=OpenPAUtteranceScore(accuracy=7.5, fluency=8.1, prosodic=6.4, total=7.3),
        words=[OpenPAWordScore(word="think", accuracy=5.2, total=5.5)],
    )

    assessor = PronunciationAssessor(builder=Mock(), use_openpa=False)
    result = assessor.assess_evidence(report_ok, openpa_result=openpa_res)
    assert result.band_range == (6.0, 7.0)
    assert result.scoring_source == "openpa"
    assert result.openpa == openpa_res.utterance

    # Insufficient evidence must still abstain even if OpenPA result is passed.
    report_low = report.model_copy(update={"words": report.words[:2]})
    abstained = assessor.assess_evidence(report_low, openpa_result=openpa_res)
    assert abstained.band_range is None
    assert abstained.openpa is None


def test_local_feedback_grounds_openpa_ipa_and_prosody(monkeypatch):
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    issues = [word for word in report.words if word.error_type != "none"]
    openpa = OpenPAUtteranceScore(accuracy=7.6, fluency=8.0, prosodic=5.8, total=7.1)

    # Ensure deterministic fallback without requiring local Ollama or HF weights in unit tests.
    monkeypatch.setattr("src.llm.local_feedback._ollama_select_choices", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.llm.local_feedback._hf_select_choices", lambda *args, **kwargs: None)
    text = generate_feedback(issues, prosody=report.prosody, openpa=openpa)

    assert "Tổng quan OpenPA" in text
    assert "Ngữ điệu & nhịp điệu (5.8/10)" in text
    assert "Ngữ điệu (Praat)" in text
    assert issues[0].word in text


def test_stage3_openpa_fusion_promotes_multi_phone_content_errors():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    updated_words = []
    target_word = None
    for w in report.words:
        if w.error_type == "none" and len(w.word) >= 4 and target_word is None:
            target_word = w.word
            updated_words.append(
                w.model_copy(
                    update={
                        "canonical_ipa": "k ʌ m f t ə b ə l",
                        "spoken_ipa": "k ʌ m f ə b ə",
                        "phone_edit_ratio": 0.45,
                        "asr_confidence": 0.95,
                    }
                )
            )
        else:
            updated_words.append(w.model_copy(update={"phone_edit_ratio": 0.10}))
    assert target_word is not None
    report_ok = report.model_copy(update={"words": updated_words})
    openpa_res = OpenPAResult(
        transcript=report.transcript,
        utterance=OpenPAUtteranceScore(accuracy=7.2, fluency=7.6, prosodic=7.4, total=7.3),
        words=[
            OpenPAWordScore(
                word=w.word.lower(),
                accuracy=7.2 if w.word == target_word else 9.5,
                total=7.2 if w.word == target_word else 9.5,
            )
            for w in updated_words
        ],
    )

    assessor = PronunciationAssessor(builder=Mock(), use_openpa=False)
    result = assessor.assess_evidence(report_ok, openpa_result=openpa_res)
    promoted = [w for w in result.issues if w.word == target_word]
    assert len(promoted) == 1
    assert promoted[0].error_type == "multiple"
    assert promoted[0].severity == "high"


def test_evidence_card_retriever_and_postcheck_validation():
    from src.llm.evidence_card import build_evidence_card
    from src.llm.examiner import IELTSLLMExaminer
    from src.llm.validate import validate_examiner_output
    from src.rag.retriever import DeterministicIELTSRetriever

    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    issue1 = report.words[1].model_copy(
        update={
            "word": "rush",
            "start_sec": 34.26,
            "end_sec": 34.68,
            "canonical_ipa": "ɹ ʌ ʃ",
            "spoken_ipa": "ɹ ɑ ʃ",
            "error_type": "substitution",
            "severity": "medium",
            "error_detail": "Tentative phone substitution /ʌ/ → /ɑ/",
            "error_pattern": "sub:ʌ>ɑ",
        }
    )
    review1 = report.words[2].model_copy(
        update={"word": "suitcase", "start_sec": 40.08, "end_sec": 41.00, "error_type": "none", "error_detail": "OpenPA 5.8/10"}
    )
    openpa = OpenPAUtteranceScore(accuracy=7.9, fluency=7.2, prosodic=7.1, total=7.14)
    card = build_evidence_card(report, [issue1], [review1], openpa)

    assert card.suggested_band_range == (6.0, 7.0)
    assert len(card.confirmed_patterns) == 1
    assert card.confirmed_patterns[0].pattern_id == "P1"
    assert card.confirmed_patterns[0].error_pattern == "sub:ʌ>ɑ"
    assert "<candidate_report" in card.rendered_xml

    retriever = DeterministicIELTSRetriever()
    blocks = retriever.retrieve_blocks(card)
    assert "<rubric>" in blocks["rubric_xml"]
    assert "sub:ʌ>ɑ" in blocks["pattern_notes_xml"]
    assert len(blocks["selected_anchor_ids"]) == 2

    # Post-check catches fabricated evidence ID + out-of-range band + unknown timestamp
    bad_payload = {
        "pronunciation_band": 8.5,
        "band_range_used": [6.0, 7.0],
        "indicator_assessment": [
            {"indicator": "control", "evidence_ids": ["P99"], "judgement": "Lỗi nặng", "status": "assessed"}
        ],
        "rubric_justification": "Test",
        "priority_patterns": [{"id": "P99", "why": "Fake"}],
        "review_suggestions": [],
        "feedback_vi": "Thí sinh mắc lỗi rõ tại 99.99s trên từ không có trong thẻ.",
        "practice_drills": ["Drill 1"],
    }
    res = validate_examiner_output(bad_payload, card, blocks["anchor_forbidden_texts"], sanitize=True)
    assert not res.valid
    assert any("invalid_evidence_ids" in v for v in res.violations)
    assert any("band_out_of_range" in v for v in res.violations)
    assert any("unknown_timestamps_in_feedback" in v for v in res.violations)
    assert res.output is not None
    assert res.output.pronunciation_band == 7.5  # clamped to 7.0 + 0.5
    assert res.output.priority_patterns == []    # invalid P99 stripped

    # Examiner retry loop recovers cleanly on attempt 2
    good_payload = {
        "pronunciation_band": 6.5,
        "band_range_used": [6.0, 7.0],
        "indicator_assessment": [
            {"indicator": "control", "evidence_ids": ["P1"], "judgement": "Lặp lại P1", "status": "assessed"}
        ],
        "rubric_justification": "Khớp Band 6.5.",
        "priority_patterns": [{"id": "P1", "why": "Độ tải chức năng trung bình"}],
        "review_suggestions": ["suitcase 40.08s"],
        "feedback_vi": "Bài nói đạt khoảng Band 6.5 với lỗi P1 tại 34.26s.",
        "practice_drills": ["He was in a rush to cut the budget."],
    }
    calls = {"n": 0}

    def fake_llm(sys_p: str, usr_p: str, temp: float) -> str:
        calls["n"] += 1
        return json.dumps(bad_payload if calls["n"] == 1 else good_payload, ensure_ascii=False)

    meta = IELTSLLMExaminer(retriever=retriever, llm_fn=fake_llm).examine(card)
    assert calls["n"] == 2
    assert meta.retries_used == 1
    assert not meta.passed_first_try
    assert meta.final_violations == []
    assert meta.output.pronunciation_band == 6.5
