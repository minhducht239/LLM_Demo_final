"""TV3 — LoRA Scorer inference & 0-10 -> IELTS Band (0.0-9.0) calibration (Contract 2)."""

from __future__ import annotations

from src.schemas import LoRARawScores, LoRAScoreResult


def calibrate_so762_to_ielts(total_score_0_10: float) -> float:
    """Baseline monotonic mapping from speechocean762 (0-10) to IELTS Band (0.0-9.0, 0.5 step).

    TV3 replaces this with fitted Linear/Isotonic Regression on Mini IELTS Validation Set on Day 5.
    """
    clamped = max(0.0, min(10.0, total_score_0_10))
    raw_band = 3.0 + (clamped / 10.0) * 6.0  # Maps 0->3.0, 5->6.0, 10->9.0
    return round(min(9.0, max(0.0, raw_band)) * 2.0) / 2.0


def build_lora_result(sample_id: str, scores_5: list[float], model_name: str = "microsoft/wavlm-base-plus+lora") -> LoRAScoreResult:
    raw = LoRARawScores(
        accuracy=round(float(scores_5[0]), 2),
        prosody=round(float(scores_5[1]), 2),
        fluency=round(float(scores_5[2]), 2),
        completeness=round(float(scores_5[3]), 2),
        total=round(float(scores_5[4]), 2),
    )
    band = calibrate_so762_to_ielts(raw.total)
    return LoRAScoreResult(
        sample_id=sample_id,
        model_name=model_name,
        raw_scores_0_10=raw,
        calibrated_ielts_band=band,
        confidence_interval=(max(0.0, band - 0.5), min(9.0, band + 0.5)),
    )
