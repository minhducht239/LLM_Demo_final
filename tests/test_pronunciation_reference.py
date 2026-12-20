import json
from pathlib import Path
from unittest.mock import Mock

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
