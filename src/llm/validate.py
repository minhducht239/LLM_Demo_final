"""B4 — Deterministic Python Post-Check & Sanitizer for IELTS LLM Examiner Output.

Implements all 6 validation rules from llm-examiner-strategy.md §8 without calling an LLM:
  1. Strict JSON & Pydantic schema validation (IELTSExaminerOutput)
  2. Every evidence_id in indicator_assessment & priority_patterns exists in CONFIRMED_PATTERNS
  3. Every timestamp mentioned in feedback_vi matches an actual timestamp in the EvidenceCard
     and every word quoted in feedback_vi (`backticks` or "quotes") appears in the EvidenceCard
  4. Zero anchor leakage (6-gram overlap & synthetic anchor-timestamp check)
  5. pronunciation_band within [band_range[0] - 0.5, band_range[1] + 0.5] (snapped to 0.5)
  6. review_suggestions does not claim REVIEW_ONLY items as confirmed errors
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import string
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.llm.evidence_card import EvidenceCard


class IndicatorAssessmentItem(BaseModel):
    indicator: Literal[
        "range_of_features",
        "control",
        "stress_rhythm_intonation",
        "chunking",
        "intelligibility",
        "l1_accent_effect",
    ]
    evidence_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    judgement: str
    status: Literal["assessed", "insufficient_data"] = "assessed"


class PriorityPatternItem(BaseModel):
    id: str
    why: str


class RagCitationItem(BaseModel):
    doc_id: str
    supports: str


class IELTSExaminerOutput(BaseModel):
    pronunciation_band: float = Field(..., ge=1.0, le=9.0)
    band_range_used: tuple[float, float]
    indicator_assessment: list[IndicatorAssessmentItem] = Field(default_factory=list)
    rubric_justification: str
    rag_citations: list[RagCitationItem] = Field(default_factory=list)
    priority_patterns: list[PriorityPatternItem] = Field(default_factory=list)
    review_suggestions: list[str] = Field(default_factory=list)
    feedback_vi: str
    practice_drills: list[str] = Field(default_factory=list)

    @field_validator("pronunciation_band")
    @classmethod
    def snap_half_band(cls, v: float) -> float:
        return round(float(v) * 2.0) / 2.0


@dataclass
class ValidationResult:
    valid: bool
    output: IELTSExaminerOutput | None
    violations: list[str] = field(default_factory=list)
    band_clamped: bool = False


def extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence:
        text = fence.group(1)
    else:
        s = text.find("{")
        e = text.rfind("}")
        if s != -1 and e > s:
            text = text[s:e + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def _word_ngrams(text: str, n: int = 6) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-zà-ỹ0-9]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _extract_timestamps(text: str) -> list[float]:
    return [float(m) for m in re.findall(r"\b(\d{1,3}\.\d{1,2})\s*(?:s|giây)\b", text.lower())]


_PUNCT = string.punctuation + "“”‘’«»—–…"
# Timestamp mention core (no surrounding parens). Alternatives, in priority order:
#   dec  : decimal seconds, '.' or ',' separator, e.g. 34.26s, 12,5 s, 12.30 giây
#   int  : integer seconds, e.g. 99s, 40 s, 99 giây
#   int2 : 'giây thứ 99', 'giây 99'
#   int3 : 'thứ 99 giây'
_TS_CORE = (
    r"(?<![\d.,])(?P<dec>\d{1,3}[.,]\d{1,2})\s*(?:s|giây)\b"
    r"|(?<![\d.,])(?P<int>\d{1,3})\s*(?:s|giây)\b"
    r"|\bgiây\s+(?:thứ\s+)?(?P<int2>\d{1,3})(?![\d.,]\d)"
    r"|\bthứ\s+(?P<int3>\d{1,3})\s+giây\b"
)
# A quoted span: `word`, "word", “word”, ‘word’ or «word»; optionally followed by its timestamp e.g. (34.26s)
_QUOTED_RE = re.compile(
    r"(?P<q>`[^`\n]+`|\"[^\"\n]+\"|“[^”\n]+”|‘[^’\n]+’|«[^»\n]+»)"
    r"(?P<ts>\s*\(\s*(?:" + _TS_CORE + r")\s*\))?",
    re.I,
)
# A timestamp mention, optionally wrapped in parentheses, e.g. (12.30s) or 99 giây
_TS_RE = re.compile(r"(?P<lp>\(\s*)?(?:" + _TS_CORE + r")(?(lp)\s*\))", re.I)
# Integer-second mentions are accepted within this many seconds of a card timestamp
_INT_TS_TOLERANCE = 1.0
_DEC_TS_TOLERANCE = 0.15
# Sentinel marking a removed span during sanitizing (private-use char, never in model text)
_MARK = "\ue000"
_CONNECTORS = r"(?:và|ở|tại|giây thứ|giây|thứ|khoảng|lúc|hoặc|với)"


def _ts_mentions(text: str) -> list[tuple[float, bool]]:
    """All timestamp mentions in text as (seconds, is_decimal)."""
    out: list[tuple[float, bool]] = []
    for m in _TS_RE.finditer(text.lower()):
        if m.group("dec") is not None:
            out.append((float(m.group("dec").replace(",", ".")), True))
        else:
            out.append((float(m.group("int") or m.group("int2") or m.group("int3")), False))
    return out


def _is_known_ts(ts: float, is_decimal: bool, allowed: Sequence[float]) -> bool:
    tol = _DEC_TS_TOLERANCE if is_decimal else _INT_TS_TOLERANCE
    return any(abs(ts - ref) <= tol for ref in allowed)


def _extract_timestamps(text: str) -> list[float]:
    return [ts for ts, _ in _ts_mentions(text)]


def _norm_tokens(text: str) -> list[str]:
    tokens = (tok.strip(_PUNCT).lower() for tok in text.split())
    return [t for t in tokens if t]


def _card_words(card: EvidenceCard) -> set[str]:
    words: set[str] = set()
    for cp in card.confirmed_patterns:
        for ex in cp.examples:
            words.update(_norm_tokens(str(ex.get("word", ""))))
    for r in card.review_only:
        words.update(_norm_tokens(str(r.get("word", ""))))
    return words


def _quoted_inner(m: re.Match[str]) -> str:
    return m.group("q")[1:-1]


def _unknown_quoted_words(text: str, known: set[str]) -> list[str]:
    unknown: list[str] = []
    for m in _QUOTED_RE.finditer(text):
        unknown.extend(w for w in _norm_tokens(_quoted_inner(m)) if w not in known)
    return unknown


def _collapse_punct(m: re.Match[str]) -> str:
    run = m.group(0)
    if re.fullmatch(r"(.)\1+", run):  # genuine "..." or "!!" is kept as written
        return run
    strong = [c for c in run if c in ".!?"]
    return strong[-1] if strong else run[0]


def _sanitize_feedback(text: str, known: set[str], allowed_ts: Sequence[float]) -> str:
    """Remove quoted words not in the card and unknown timestamps, then tidy the leftover Vietnamese.

    Removed spans become a sentinel; connectors (và, ở, tại, giây thứ, ...) left dangling before a
    sentinel, punctuation or end of text are dropped too, then spacing and punctuation are repaired.
    """
    def repl_quoted(m: re.Match[str]) -> str:
        if any(w not in known for w in _norm_tokens(_quoted_inner(m))):
            return _MARK
        return m.group(0)

    def repl_ts(m: re.Match[str]) -> str:
        if m.group("dec") is not None:
            ts, dec = float(m.group("dec").replace(",", ".")), True
        else:
            ts, dec = float(m.group("int") or m.group("int2") or m.group("int3")), False
        return m.group(0) if _is_known_ts(ts, dec, allowed_ts) else _MARK

    out = _QUOTED_RE.sub(repl_quoted, text)
    out = _TS_RE.sub(repl_ts, out)
    if _MARK not in out:
        return out.strip()

    dangling = re.compile(
        rf"\b{_CONNECTORS}[ \t]*(?=\s*(?:{_MARK}|[.,;:!?]|$))", re.I
    )
    prev = None
    while prev != out:  # e.g. "tại giây thứ [M]": strip connectors layer by layer
        prev = out
        out = dangling.sub("", out)
    out = re.sub(rf"[ \t]*{_MARK}[ \t]*", " ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
    out = re.sub(r"[.,;:!?](?:[ \t]*[.,;:!?])+", _collapse_punct, out)
    out = re.sub(r"[ \t]*\n[ \t]*", "\n", out)
    return out.strip()


def validate_examiner_output(
    raw_or_dict: str | dict[str, Any],
    card: EvidenceCard,
    anchor_forbidden_texts: Sequence[str] = (),
    *,
    allowed_doc_ids: Sequence[str] = (),
    sanitize: bool = False,
) -> ValidationResult:
    """Validate (and optionally sanitize on final retry) examiner output against EvidenceCard."""
    violations: list[str] = []
    if isinstance(raw_or_dict, str):
        parsed = extract_json_object(raw_or_dict)
    else:
        parsed = raw_or_dict

    if parsed is None:
        return ValidationResult(valid=False, output=None, violations=["invalid_json: không phân tích được đối tượng JSON"])

    # Normalize band_range_used if missing
    if "band_range_used" not in parsed or not isinstance(parsed.get("band_range_used"), (list, tuple)) or len(parsed["band_range_used"]) != 2:
        parsed = {**parsed, "band_range_used": list(card.suggested_band_range)}

    try:
        model_out = IELTSExaminerOutput.model_validate(parsed)
    except ValidationError as exc:
        return ValidationResult(valid=False, output=None, violations=[f"schema_error: {exc.errors()[0]['msg']}"])

    valid_ids = {cp.pattern_id for cp in card.confirmed_patterns}
    allowed_timestamps = [
        ex["start_sec"] for cp in card.confirmed_patterns for ex in cp.examples
    ] + [
        ex["end_sec"] for cp in card.confirmed_patterns for ex in cp.examples
    ] + [
        r["start_sec"] for r in card.review_only
    ] + _extract_timestamps("\n".join(card.prosody_summary_lines))

    # Rule 2: All evidence_ids must exist in CONFIRMED_PATTERNS
    bad_ids: list[str] = []
    for ind in model_out.indicator_assessment:
        for eid in ind.evidence_ids:
            if eid not in valid_ids:
                bad_ids.append(eid)
    for pp in model_out.priority_patterns:
        if pp.id not in valid_ids:
            bad_ids.append(pp.id)
    if bad_ids:
        violations.append(f"invalid_evidence_ids: {sorted(set(bad_ids))} không nằm trong CONFIRMED_PATTERNS {sorted(valid_ids)}")
        if sanitize:
            for ind in model_out.indicator_assessment:
                ind.evidence_ids = [eid for eid in ind.evidence_ids if eid in valid_ids]
            model_out.priority_patterns = [pp for pp in model_out.priority_patterns if pp.id in valid_ids]

    # Rule 3: Timestamps cited in feedback_vi must exist in card
    unknown_ts = [
        ts for ts, is_dec in _ts_mentions(model_out.feedback_vi)
        if not _is_known_ts(ts, is_dec, allowed_timestamps)
    ]
    if unknown_ts:
        violations.append(f"unknown_timestamps_in_feedback: {unknown_ts}")

    # Rule 3b: Words quoted in feedback_vi (`...` or "...") must appear in the EvidenceCard
    known_words = _card_words(card)
    unknown_words = sorted(set(_unknown_quoted_words(model_out.feedback_vi, known_words)))
    if unknown_words:
        violations.append(f"unknown_words_in_feedback: {unknown_words}")

    if sanitize and (unknown_ts or unknown_words):
        model_out.feedback_vi = _sanitize_feedback(model_out.feedback_vi, known_words, allowed_timestamps)

    # Rule 4: Anchor n-gram leak check (6-gram exact copy from anchor feedback)
    fb_ngrams = _word_ngrams(model_out.feedback_vi, n=6)
    anchor_ngrams: set[tuple[str, ...]] = set()
    for txt in anchor_forbidden_texts:
        anchor_ngrams |= _word_ngrams(txt, n=6)
    # Numeric echoes (e.g. "khoảng gợi ý 6.0–7.0") are shared scale vocabulary, not copied anchor prose.
    leaked = {g for g in (fb_ngrams & anchor_ngrams) if sum(t.isdigit() for t in g) < 2}
    if leaked:
        violations.append(f"anchor_leak: phát hiện {len(leaked)} cụm 6-gram sao chép từ anchor")

    # Rule 4b: band_range_used is copied from the card, never trusted from the model
    card_range = tuple(card.suggested_band_range)
    if any(abs(a - b) > 0.5 for a, b in zip(model_out.band_range_used, card_range)):
        violations.append(f"band_range_mismatch: {tuple(model_out.band_range_used)} != {card_range}")
        if sanitize:
            model_out.band_range_used = card_range

    # Rule 5: Band within suggested range +- 0.5
    lo = max(1.0, card.suggested_band_range[0] - 0.5)
    hi = min(9.0, card.suggested_band_range[1] + 0.5)
    band_clamped = False
    if not (lo <= model_out.pronunciation_band <= hi):
        violations.append(f"band_out_of_range: {model_out.pronunciation_band} ngoài [{lo:.1f}, {hi:.1f}]")
        if sanitize:
            clamped = min(hi, max(lo, model_out.pronunciation_band))
            model_out.pronunciation_band = round(clamped * 2.0) / 2.0
            band_clamped = True

    # Rule 6: review_suggestions must not claim confirmed errors
    forbidden_claim = re.compile(r"\b(sai chắc chắn|lỗi xác nhận|phát âm sai)\b", flags=re.I)
    for sug in model_out.review_suggestions:
        if forbidden_claim.search(sug):
            violations.append(f"review_claimed_as_error: '{sug}'")

    # Rule 7: Do not comment on speaking speed (WPM / SPS / tốc độ nói) — outside Pronunciation scope
    speed_re = re.compile(
        r"(tốc độ\s*(?:nói|phát âm|đọc|chậm|nhanh|vừa phải|tự nhiên|hợp lý|hiện tại)?|\bwpm\b|\bsps\b|từ/phút|âm tiết/giây)",
        flags=re.I,
    )
    texts_to_check = [model_out.feedback_vi, model_out.rubric_justification] + [
        ind.judgement for ind in model_out.indicator_assessment
    ]
    speed_hits = sorted({m.group(0).strip() for txt in texts_to_check for m in speed_re.finditer(txt)})
    if speed_hits:
        violations.append(f"speed_comment_in_feedback: không nhận xét tốc độ nói ({speed_hits})")

    # Rule 8: RAG citation grounding when Qdrant <rag_references> docs are provided
    valid_doc_ids = set(allowed_doc_ids)
    if valid_doc_ids:
        bad_doc_ids: list[str] = []
        for ind in model_out.indicator_assessment:
            for did in ind.doc_ids:
                if did not in valid_doc_ids:
                    bad_doc_ids.append(did)
        for cit in model_out.rag_citations:
            if cit.doc_id not in valid_doc_ids:
                bad_doc_ids.append(cit.doc_id)
        if bad_doc_ids:
            violations.append(
                f"unknown_rag_doc_id: {sorted(set(bad_doc_ids))} không nằm trong <rag_references> {sorted(valid_doc_ids)}"
            )
            if sanitize:
                for ind in model_out.indicator_assessment:
                    ind.doc_ids = [did for did in ind.doc_ids if did in valid_doc_ids]
                model_out.rag_citations = [c for c in model_out.rag_citations if c.doc_id in valid_doc_ids]

        cited_valid = {c.doc_id for c in model_out.rag_citations if c.doc_id in valid_doc_ids}
        if not cited_valid:
            violations.append(
                f"missing_rag_grounding: chưa trích dẫn tài liệu RAG nào trong {sorted(valid_doc_ids)}"
            )

    return ValidationResult(
        valid=len(violations) == 0,
        output=model_out,
        violations=violations,
        band_clamped=band_clamped,
    )
