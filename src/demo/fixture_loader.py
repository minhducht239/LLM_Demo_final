"""Offline loader: demo_results.json -> typed evidence -> EvidenceCard -> examiner (no network)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.acoustic.openpa_scorer import OpenPAUtteranceScore
from src.llm.evidence_filter import filter_flagged_words
from src.llm.evidence_card import EvidenceCard, build_evidence_card
from src.llm.examiner import ExaminerRunMeta, IELTSLLMExaminer
from src.schemas import AcousticEvidenceReport, ProsodySummary, WordPronunciationDetail

_WORD_FIELDS = set(WordPronunciationDetail.model_fields)
_PROSODY_FIELDS = set(ProsodySummary.model_fields)


@dataclass
class FixtureCase:
    sample_id: str
    audio_file: str
    report: AcousticEvidenceReport
    issues: list[WordPronunciationDetail]
    review_words: list[WordPronunciationDetail]
    openpa: OpenPAUtteranceScore | None
    word_count_scored: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def _word(d: dict) -> WordPronunciationDetail:
    return WordPronunciationDetail(**{k: v for k, v in d.items() if k in _WORD_FIELDS and v is not None})


def _case(entry: dict) -> FixtureCase:
    audio_file = entry["audio_file"]
    issues = [_word(w) for w in entry.get("issues", [])]
    review = [_word(w) for w in entry.get("review_words", [])]
    words = issues + review
    prosody = ProsodySummary(**{k: v for k, v in entry["prosody"].items() if k in _PROSODY_FIELDS})
    scored = entry.get("word_count_scored") or len(words) or 1
    avg_gop = sum(w.gop_score for w in words) / len(words) if words else 0.0
    rate = min(1.0, len(issues) / scored) if scored else 0.0
    sample_id = Path(audio_file).stem
    report = AcousticEvidenceReport(
        sample_id=sample_id,
        audio_path=audio_file,
        transcript=entry["transcript"],
        avg_asr_confidence=entry["avg_asr_confidence"],
        avg_gop_score=avg_gop,
        mispronounced_word_rate=rate,
        words=words,
        prosody=prosody,
    )
    op = entry.get("openpa")
    openpa = (
        OpenPAUtteranceScore(accuracy=op["accuracy"], fluency=op["fluency"],
                             prosodic=op["prosodic"], total=op["total"])
        if op else None
    )
    return FixtureCase(sample_id, audio_file, report, issues, review, openpa,
                       entry.get("word_count_scored") or None, entry)


def load_fixture_cases(path: str | Path) -> list[FixtureCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [_case(e) for e in data]


def run_case(case: FixtureCase, examiner: IELTSLLMExaminer | None = None) -> tuple[EvidenceCard, ExaminerRunMeta]:
    confirmed, review = filter_flagged_words(case.issues, case.review_words)
    card = build_evidence_card(case.report, confirmed, review, case.openpa,
                               scored_words=case.word_count_scored)
    examiner = examiner or IELTSLLMExaminer(backend="fallback")
    return card, examiner.examine(card)
