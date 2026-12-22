"""A6 evidence filters (docs/llm-examiner-strategy.md section 4), shared by live and offline paths.

Pure functions: no I/O. A flagged word is either kept as confirmed, demoted to review-only,
or dropped as transcription-scheme noise. Review words are never promoted to confirmed.
"""
from __future__ import annotations

import re
from typing import Iterable, Literal, Mapping, Sequence

from src.acoustic.segmental import _IGNORED_VOWEL_PAIRS, align_phonemes
from src.schemas import WordPronunciationDetail

_OPENPA_RE = re.compile(r"OpenPA[^0-9]*(\d+(?:\.\d+)?)/10")

Action = Literal["keep", "review", "drop"]


def parse_openpa_word_score(error_detail: str | None) -> float | None:
    m = _OPENPA_RE.search(error_detail or "")
    return float(m.group(1)) if m else None


def _only_low_load_vowel_noise(word: WordPronunciationDetail) -> bool:
    """True when an ignorable vowel pair is substituted and at most one other edit remains."""
    canon, spoken = word.canonical_ipa.split(), word.spoken_ipa.split()
    if not canon or not spoken:
        return False
    plain = align_phonemes(canon, spoken)
    if not any(op.op == "substitution" and (op.canonical, op.spoken) in _IGNORED_VOWEL_PAIRS for op in plain):
        return False
    residual = [op for op in align_phonemes(canon, spoken, allow_allophones=True) if op.op != "match"]
    return len(residual) <= 1


def classify_issue(
    word: WordPronunciationDetail,
    *,
    openpa_score: float | None = None,
    asr_min: float = 0.90,
    openpa_word_min: float = 8.0,
    edit_min: float = 0.5,
) -> tuple[Action, str | None]:
    """Return (action, reason). `openpa_score` overrides the score parsed from error_detail."""
    if _only_low_load_vowel_noise(word):
        return "drop", None
    if word.asr_confidence < asr_min:
        return "review", f"ASR conf thấp ({word.asr_confidence:.2f})"
    if len(word.canonical_ipa.split()) <= 2 and word.error_type == "deletion":
        return "review", "từ ngắn <= 2 âm vị"
    score = openpa_score if openpa_score is not None else parse_openpa_word_score(word.error_detail)
    edit = word.phone_edit_ratio or 0.0
    if score is not None and score >= openpa_word_min and edit >= edit_min:
        return "review", f"tín hiệu mâu thuẫn (OpenPA {score:.1f}/10 vs edit {edit:.2f})"
    return "keep", None


def filter_flagged_words(
    issues: Sequence[WordPronunciationDetail],
    review_words: Iterable[WordPronunciationDetail],
    *,
    asr_min: float = 0.90,
    openpa_word_min: float = 8.0,
    edit_min: float = 0.5,
    openpa_scores: Mapping[tuple[float, float], float] | None = None,
) -> tuple[list[WordPronunciationDetail], list[WordPronunciationDetail]]:
    """Split flagged words into (confirmed, review). `openpa_scores` maps (start, end) -> 0-10 score."""
    confirmed: list[WordPronunciationDetail] = []
    demoted: list[WordPronunciationDetail] = []
    for iss in issues:
        action, reason = classify_issue(
            iss,
            openpa_score=(openpa_scores or {}).get((iss.start_sec, iss.end_sec)),
            asr_min=asr_min, openpa_word_min=openpa_word_min, edit_min=edit_min,
        )
        if action == "keep":
            confirmed.append(iss)
        elif action == "review":
            demoted.append(iss.model_copy(update={"error_detail": reason}))
    confirmed_keys = {(w.word, w.start_sec) for w in confirmed}
    review: list[WordPronunciationDetail] = []
    seen: set[tuple[str, float]] = set()
    for w in [*demoted, *review_words]:
        key = (w.word, w.start_sec)
        if key in seen or key in confirmed_keys:
            continue
        seen.add(key)
        review.append(w)
    return confirmed, review
