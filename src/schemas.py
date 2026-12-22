"""Locked Interface Contracts (Pydantic v2 Schemas) shared across TV1, TV2, TV3, and TV4.

Contract 1: AcousticEvidenceReport (TV1 -> TV2, TV3, TV4)
Contract 2: LoRAScoreResult        (TV3 -> TV2, TV4)
Contract 3: ExaminerOutput         (TV2 -> TV3, TV4)
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Contract 1: Acoustic & Phonetic Evidence Report (Owner: TV1)
# ---------------------------------------------------------------------------

class WordPronunciationDetail(BaseModel):
    word: str = Field(..., description="Orthographic word from ASR transcript")
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    asr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    canonical_ipa: str = Field(..., description="Expected dictionary/G2P IPA")
    spoken_ipa: str = Field(..., description="Observed spoken IPA from acoustic model")
    gop_score: float = Field(..., description="Goodness of Pronunciation log-posterior score (higher is better)")
    phone_edit_ratio: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Normalized phone edit distance from a plausible dictionary pronunciation",
    )
    error_type: Literal["none", "substitution", "deletion", "insertion", "multiple"] = "none"
    severity: Literal["none", "low", "medium", "high"] = Field(
        default="none",
        description="L1-agnostic functional-load severity impacting intelligibility",
    )
    error_detail: Optional[str] = Field(
        default=None,
        description="Compact diagnostic description, e.g. 'deletion of final /t/'",
    )
    error_pattern: Optional[str] = Field(
        default=None,
        description="Normalized pattern key for deterministic KB lookup, e.g. 'sub:ʌ>ɑ', 'del_final:t'",
    )


class PitchPoint(BaseModel):
    time_sec: float = Field(..., ge=0.0)
    f0_hz: float = Field(..., ge=0.0)


class ProsodySummary(BaseModel):
    duration_sec: float = Field(..., gt=0.0)
    f0_mean_hz: float = Field(..., ge=0.0)
    f0_std_st: float = Field(..., ge=0.0, description="Pitch variation in semitones")
    f0_range_st: float = Field(..., ge=0.0, description="5th-95th percentile pitch range in semitones")
    is_monotone: bool = Field(..., description="True when pitch variation falls below natural threshold")
    speech_rate_wpm: float = Field(..., ge=0.0)
    articulation_rate_sps: float = Field(..., ge=0.0, description="Syllables per second excluding pauses")
    pause_count: int = Field(..., ge=0)
    avg_pause_sec: float = Field(..., ge=0.0)
    npvi_rhythm: float = Field(..., ge=0.0, description="Normalized Pairwise Variability Index for stress-timed rhythm")
    pitch_contour: list[PitchPoint] = Field(default_factory=list)


class AcousticEvidenceReport(BaseModel):
    sample_id: str = Field(..., description="Unique utterance or session identifier")
    audio_path: Optional[str] = None
    transcript: str = Field(..., min_length=1)
    avg_asr_confidence: float = Field(..., ge=0.0, le=1.0)
    avg_gop_score: float
    mispronounced_word_rate: float = Field(..., ge=0.0, le=1.0)
    words: list[WordPronunciationDetail] = Field(default_factory=list)
    prosody: ProsodySummary


# ---------------------------------------------------------------------------
# Contract 2: PEFT/LoRA Acoustic Scorer Output (Owner: TV3)
# ---------------------------------------------------------------------------

class LoRARawScores(BaseModel):
    accuracy: float = Field(..., ge=0.0, le=10.0)
    prosody: float = Field(..., ge=0.0, le=10.0)
    fluency: float = Field(..., ge=0.0, le=10.0)
    completeness: float = Field(..., ge=0.0, le=10.0)
    total: float = Field(..., ge=0.0, le=10.0)


class LoRAScoreResult(BaseModel):
    sample_id: str
    model_name: str = "microsoft/wavlm-base-plus+lora"
    raw_scores_0_10: LoRARawScores
    calibrated_ielts_band: float = Field(..., ge=0.0, le=9.0)
    confidence_interval: tuple[float, float] = Field(
        default=(0.0, 9.0),
        description="(lower_band, upper_band) calibration interval",
    )

    @field_validator("calibrated_ielts_band")
    @classmethod
    def validate_half_band(cls, v: float) -> float:
        return round(v * 2.0) / 2.0


# ---------------------------------------------------------------------------
# Contract 3: Groq LLM Pronunciation Examiner Output (Owner: TV2)
# ---------------------------------------------------------------------------

ConfigID = Literal["B0", "B1", "P1", "P2", "P3", "P4", "P5", "P6"]


class PronunciationSubScores(BaseModel):
    segmental_accuracy: float = Field(..., ge=0.0, le=9.0)
    stress_and_rhythm: float = Field(..., ge=0.0, le=9.0)
    intonation: float = Field(..., ge=0.0, le=9.0)
    intelligibility: float = Field(..., ge=0.0, le=9.0)


class PronunciationEvidenceItem(BaseModel):
    word: str
    timestamp_sec: Optional[tuple[float, float]] = None
    expected_ipa: Optional[str] = None
    spoken_ipa: Optional[str] = None
    issue_category: Literal["segmental", "word_stress", "intonation", "rhythm_chunking", "intelligibility"]
    impact_on_intelligibility: Literal["low", "medium", "high"]
    explanation: str


class ExaminerOutput(BaseModel):
    sample_id: str
    config_id: ConfigID
    model_name: str
    pronunciation_band: float = Field(..., ge=0.0, le=9.0)
    sub_scores: PronunciationSubScores
    evidence: list[PronunciationEvidenceItem] = Field(default_factory=list)
    rubric_justification: str = Field(..., description="Alignment with official IELTS Pronunciation Band Descriptors")
    feedback: str = Field(..., description="Actionable L1-agnostic coaching feedback")
    practice_drills: list[str] = Field(default_factory=list, description="Targeted practice sentences/minimal pairs")
    latency_sec: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("pronunciation_band")
    @classmethod
    def snap_to_ielts_half_band(cls, v: float) -> float:
        return round(v * 2.0) / 2.0


class ExperimentRunRecord(BaseModel):
    """Single logged record saved to JSONL checkpoint during Ablation Study."""
    sample_id: str
    dataset: str
    l1_group: Optional[str] = None
    config_id: ConfigID
    human_score: float
    predicted_score: float
    examiner_output: Optional[ExaminerOutput] = None
    latency_sec: float = 0.0
