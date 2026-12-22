import json
from pathlib import Path
from unittest.mock import Mock

from src.acoustic.openpa_scorer import (
    OpenPAResult,
    OpenPAUtteranceScore,
    OpenPAWordScore,
    map_openpa_to_cefr,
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
from src.llm.local_feedback import generate_feedback
from src.pronunciation import PronunciationAssessor
from src.schemas import AcousticEvidenceReport


def test_low_coverage_preserves_evidence_without_assigning_a_level():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    issue = next(word for word in report.words if word.error_type != "none")
    report = report.model_copy(update={"words": [issue]})

    result = PronunciationAssessor(builder=Mock()).assess_evidence(report)

    assert result.level is None
    assert result.issues == [issue]


def test_sufficient_evidence_returns_cefr_level():
    fixture = Path(__file__).parent / "mocks" / "sample_evidence.json"
    report = AcousticEvidenceReport.model_validate(json.loads(fixture.read_text(encoding="utf-8")))
    report = report.model_copy(update={
        "words": [word.model_copy(update={"phone_edit_ratio": 0.17}) for word in report.words],
    })

    result = PronunciationAssessor(builder=Mock()).assess_evidence(report)

    assert result.level == "B2"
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

    assert result.level is None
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


def test_openpa_chunking_and_cefr_mapping():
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

    assert map_openpa_to_cefr(8.8) == "C1"
    assert map_openpa_to_cefr(7.4) == "B2"
    assert map_openpa_to_cefr(6.0) == "B1"
    assert map_openpa_to_cefr(4.2) == "A2"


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
    assert result.level == "B2"
    assert result.scoring_source == "openpa"
    assert result.openpa == openpa_res.utterance

    # Insufficient evidence must still abstain even if OpenPA result is passed.
    report_low = report.model_copy(update={"words": report.words[:2]})
    abstained = assessor.assess_evidence(report_low, openpa_result=openpa_res)
    assert abstained.level is None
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
