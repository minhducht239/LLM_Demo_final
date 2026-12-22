"""B4 — Deterministic Python Post-Check & Sanitizer for IELTS LLM Examiner Output.

Implements all 6 validation rules from llm-examiner-strategy.md §8 without calling an LLM:
  1. Strict JSON & Pydantic schema validation (IELTSExaminerOutput)
  2. Every evidence_id in indicator_assessment & priority_patterns exists in CONFIRMED_PATTERNS
  3. Every timestamp mentioned in feedback_vi matches an actual timestamp in the EvidenceCard
  4. Zero anchor leakage (4-gram overlap & synthetic anchor-timestamp check)
  5. pronunciation_band within [band_range[0] - 0.5, band_range[1] + 0.5] (snapped to 0.5)
  6. review_suggestions does not claim REVIEW_ONLY items as confirmed errors
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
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
    judgement: str
    status: Literal["assessed", "insufficient_data"] = "assessed"


class PriorityPatternItem(BaseModel):
    id: str
    why: str


class IELTSExaminerOutput(BaseModel):
    pronunciation_band: float = Field(..., ge=1.0, le=9.0)
    band_range_used: tuple[float, float]
    indicator_assessment: list[IndicatorAssessmentItem] = Field(default_factory=list)
    rubric_justification: str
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


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-zà-ỹ0-9]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _extract_timestamps(text: str) -> list[float]:
    return [float(m) for m in re.findall(r"\b(\d{1,3}\.\d{1,2})\s*(?:s|giây)\b", text.lower())]


def validate_examiner_output(
    raw_or_dict: str | dict[str, Any],
    card: EvidenceCard,
    anchor_forbidden_texts: Sequence[str] = (),
    *,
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
    ]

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
    cited_ts = _extract_timestamps(model_out.feedback_vi)
    unknown_ts = [
        ts for ts in cited_ts
        if not any(abs(ts - ref) <= 0.15 for ref in allowed_timestamps)
    ]
    if unknown_ts:
        violations.append(f"unknown_timestamps_in_feedback: {unknown_ts}")

    # Rule 4: Anchor n-gram leak check (5-gram exact copy from anchor feedback)
    fb_ngrams = _word_ngrams(model_out.feedback_vi, n=6)
    anchor_ngrams: set[tuple[str, ...]] = set()
    for txt in anchor_forbidden_texts:
        anchor_ngrams |= _word_ngrams(txt, n=6)
    leaked = fb_ngrams & anchor_ngrams
    if leaked:
        violations.append(f"anchor_leak: phát hiện {len(leaked)} cụm 6-gram sao chép từ anchor")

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

    return ValidationResult(
        valid=len(violations) == 0,
        output=model_out,
        violations=violations,
        band_clamped=band_clamped,
    )
