"""B1 — Deterministic Evidence Card builder (Python only, zero LLM).

Transforms validated acoustic evidence (OpenPA 0-10 + Stage 3/A6 filtered patterns +
Praat prosody percentiles) into a compact, ID-indexed `<candidate_report>` card so
the IELTS LLM Examiner never consumes noisy raw JSON.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Sequence

from src.acoustic.openpa_scorer import OpenPAUtteranceScore
from src.schemas import AcousticEvidenceReport, WordPronunciationDetail


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PROSODY_NORMS = ROOT_DIR / "data" / "rag_kb" / "prosody_norms.json"
DEFAULT_PATTERN_NOTES = ROOT_DIR / "data" / "rag_kb" / "pattern_notes.json"
_FL_RANK = {"high": 3, "medium": 2, "low": 1}
_WORD_PUNCT = ' ".,!?;:()[]“”'


@dataclass(frozen=True)
class ConfirmedPattern:
    pattern_id: str          # "P1", "P2", ...
    error_pattern: str       # e.g. "sub:ʌ>ɑ", "del_final:t", "multi_phone"
    functional_load: str     # "high" | "medium" | "low"
    occurrences: int
    examples: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceCard:
    sample_id: str
    duration_sec: float
    scored_words: int
    openpa: OpenPAUtteranceScore | None
    suggested_band_range: tuple[float, float]
    band_center: float
    confirmed_patterns: list[ConfirmedPattern]
    review_only: list[dict]
    prosody_summary_lines: list[str]
    prosody_conclusion_vi: str
    prosody_profile: str
    asr_confidence: float
    data_quality_note: str
    rendered_xml: str


def map_openpa_to_ielts_range(total_score_0_10: float) -> tuple[tuple[float, float], float]:
    """Provisional, uncalibrated mapping from OpenPA total (0-10) -> IELTS band interval."""
    s = float(total_score_0_10)
    if s >= 8.5:
        return (7.5, 8.5), 8.0
    if s >= 7.8:
        return (7.0, 8.0), 7.5
    if s >= 7.1:
        return (6.0, 7.0), 6.5
    if s >= 6.4:
        return (5.5, 6.5), 6.0
    if s >= 5.5:
        return (5.0, 6.0), 5.5
    if s >= 4.5:
        return (4.0, 5.0), 4.5
    return (3.5, 4.5), 4.0


def _clean_word(word: str) -> str:
    return word.strip(_WORD_PUNCT) or word


def _infer_error_pattern(issue: WordPronunciationDetail) -> str:
    if issue.error_pattern:
        return issue.error_pattern
    detail = issue.error_detail or ""
    m_sub = re.search(r"/([^/]+)/\s*→\s*/([^/]+)/", detail)
    if m_sub:
        return f"sub:{m_sub.group(1)}>{m_sub.group(2)}"
    m_del = re.search(r"final consonant\s*/([^/]+)/", detail, flags=re.I)
    if m_del:
        return f"del_final:{m_del.group(1)}"
    if issue.error_type == "deletion":
        canon = issue.canonical_ipa.split()
        if canon:
            return f"del_final:{canon[-1]}"
    return "multi_phone"


def _percentile_band_label(value: float, spec: dict) -> tuple[str, str]:
    p10, p25, p50, p75, p90 = spec["p10"], spec["p25"], spec["p50"], spec["p75"], spec["p90"]
    if value <= p10:
        return "<= P10", "low"
    if value <= p25:
        return "P10–P25", "low"
    if value <= p50:
        return "P25–P50", "mid"
    if value <= p75:
        return "P50–P75", "mid"
    if value <= p90:
        return "P75–P90", "high"
    return ">= P90", "high"


def build_evidence_card(
    report: AcousticEvidenceReport,
    issues: Sequence[WordPronunciationDetail],
    review_words: Sequence[WordPronunciationDetail],
    openpa: OpenPAUtteranceScore | None = None,
    *,
    prosody_norms_path: Path = DEFAULT_PROSODY_NORMS,
    pattern_notes_path: Path = DEFAULT_PATTERN_NOTES,
    max_patterns: int = 5,
    band_range: tuple[float, float] | None = None,
    scored_words: int | None = None,
) -> EvidenceCard:
    """Build deterministic EvidenceCard & rendered `<candidate_report>` block."""
    norms = json.loads(prosody_norms_path.read_text(encoding="utf-8")) if prosody_norms_path.is_file() else {}
    pnotes = json.loads(pattern_notes_path.read_text(encoding="utf-8")).get("patterns", {}) if pattern_notes_path.is_file() else {}

    # 1. Group confirmed issues by error_pattern -> assign deterministic IDs P1..P5
    grouped: dict[str, list[WordPronunciationDetail]] = defaultdict(list)
    for iss in issues:
        pat = _infer_error_pattern(iss)
        grouped[pat].append(iss)

    ranked_groups = []
    for pat, items in grouped.items():
        fl = pnotes.get(pat, {}).get("functional_load")
        if not fl:
            severities = [w.severity for w in items]
            fl = "high" if "high" in severities else ("medium" if "medium" in severities else "low")
        ranked_groups.append((pat, fl, items))

    ranked_groups.sort(key=lambda g: (-_FL_RANK.get(g[1], 1), -len(g[2]), g[0]))
    confirmed_patterns: list[ConfirmedPattern] = []
    for idx, (pat, fl, items) in enumerate(ranked_groups[:max_patterns], start=1):
        items_sorted = sorted(items, key=lambda w: w.start_sec)
        examples = [
            {
                "word": _clean_word(w.word),
                "start_sec": round(w.start_sec, 2),
                "end_sec": round(w.end_sec, 2),
                "canonical_ipa": w.canonical_ipa,
                "spoken_ipa": w.spoken_ipa,
            }
            for w in items_sorted[:3]
        ]
        confirmed_patterns.append(
            ConfirmedPattern(
                pattern_id=f"P{idx}",
                error_pattern=pat,
                functional_load=fl,
                occurrences=len(items),
                examples=examples,
            )
        )

    # 2. Format REVIEW_ONLY items (never claimed as confirmed errors)
    review_only = [
        {
            "word": _clean_word(w.word),
            "start_sec": round(w.start_sec, 2),
            "end_sec": round(w.end_sec, 2),
            "note": w.error_detail or (f"edit={w.phone_edit_ratio:.2f}" if w.phone_edit_ratio is not None else "tín hiệu chưa rõ"),
        }
        for w in sorted(review_words, key=lambda x: x.start_sec)[:5]
    ]

    # 3. Prosody percentile interpretation (deterministic)
    p = report.prosody
    metrics_cfg = norms.get("metrics", {})
    dur_min = max(p.duration_sec / 60.0, 1e-3)
    pauses_pm = p.pause_count / dur_min

    wpm_pct, wpm_zone = _percentile_band_label(p.speech_rate_wpm, metrics_cfg["speech_rate_wpm"]) if "speech_rate_wpm" in metrics_cfg else ("N/A", "mid")
    pause_pct, pause_zone = _percentile_band_label(p.avg_pause_sec, metrics_cfg["avg_pause_sec"]) if "avg_pause_sec" in metrics_cfg else ("N/A", "mid")
    ppm_pct, ppm_zone = _percentile_band_label(pauses_pm, metrics_cfg["pauses_per_min"]) if "pauses_per_min" in metrics_cfg else ("N/A", "mid")
    f0_pct, f0_zone = _percentile_band_label(p.f0_std_st, metrics_cfg["f0_std_st"]) if "f0_std_st" in metrics_cfg else ("N/A", "mid")

    prosody_lines = [
        f"speech_rate {p.speech_rate_wpm:.1f} wpm -> {wpm_pct} | articulation {p.articulation_rate_sps:.2f} sps",
        f"pauses {p.pause_count} lần ({pauses_pm:.1f}/phút -> {ppm_pct}), TB {p.avg_pause_sec:.2f}s -> {pause_pct}",
        f"f0_std {p.f0_std_st:.2f} st -> {f0_pct} (monotone={p.is_monotone})",
    ]

    conclusions: list[str] = []
    if wpm_zone == "low" or pause_zone == "high" or ppm_zone == "high":
        conclusions.append("có dấu hiệu tốc độ chậm hoặc ngập ngừng/dừng dài giữa cụm")
        prosody_profile = "slow_halting" if wpm_zone == "low" and pause_zone == "high" else "slow_pauses"
    else:
        conclusions.append("không có dấu hiệu ngập ngừng kéo dài bất thường")
        prosody_profile = "fluent_balanced" if wpm_zone in ("mid", "high") and pause_zone == "low" else "moderate_natural"

    if p.is_monotone or f0_zone == "low":
        conclusions.append("biến thiên cao độ thấp (hơi đều giọng)")
    else:
        conclusions.append("biến thiên cao độ ở mức tự nhiên")
    prosody_conclusion_vi = "; ".join(conclusions)

    # 4. Score anchor -> provisional IELTS band range
    if openpa is not None:
        band_range, band_center = map_openpa_to_ielts_range(openpa.total)
        score_line = (
            f"OpenPA (0–10): total {openpa.total:.1f} | accuracy {openpa.accuracy:.1f} | "
            f"fluency {openpa.fluency:.1f} | prosodic {openpa.prosodic:.1f}"
        )
    else:
        if band_range is not None:
            band_range = (float(band_range[0]), float(band_range[1]))
            band_center = round((band_range[0] + band_range[1]) / 2 * 2) / 2
            score_line = "OpenPA: không khả dụng (dùng khoảng band từ phân tích âm vị)"
        else:
            band_range, band_center = (5.0, 6.0), 5.5
            score_line = "OpenPA: không khả dụng (dùng khoảng tham chiếu mặc định)"

    # 5. Data quality note
    if scored_words is None:
        scored_words = len([w for w in report.words if w.phone_edit_ratio is not None])
    quality_flags = [f"asr_conf {report.avg_asr_confidence:.2f}", f"scored_words {scored_words}"]
    if p.duration_sec < 35.0 or scored_words < 40:
        quality_flags.append("clip ngắn — hạn chế kết luận mạnh")
    if report.avg_asr_confidence < 0.86:
        quality_flags.append("độ tin cậy ASR trung bình — ưu tiên bằng chứng chắc chắn")
    quality_flags.append("KHÔNG đánh giá từ vựng/ngữ pháp")
    data_quality_note = " | ".join(quality_flags)

    # 6. Render `<candidate_report>` XML card
    lines = [
        f'<candidate_report id="{report.sample_id}" duration="{p.duration_sec:.1f}s" scored_words="{scored_words}">',
        "SCORE_ANCHOR",
        f"  {score_line}",
        f"  Band IELTS gợi ý: {band_range[0]:.1f}–{band_range[1]:.1f} (chưa hiệu chỉnh trên nhãn giám khảo; không được lệch quá ±0.5 ngoài khoảng này)",
        "",
        "CONFIRMED_PATTERNS (chỉ được trích dẫn các mục ở đây bằng ID)",
    ]
    if confirmed_patterns:
        for cp in confirmed_patterns:
            ex_txt = " ; ".join(
                f"{ex['word']} [{ex['start_sec']:.2f}–{ex['end_sec']:.2f}s] /{ex['canonical_ipa']}/→[{ex['spoken_ipa']}]"
                for ex in cp.examples
            )
            lines.append(
                f"  {cp.pattern_id} {cp.error_pattern} | {ex_txt} | lặp {cp.occurrences} lần | functional_load={cp.functional_load}"
            )
    else:
        lines.append("  (Không có mẫu lỗi âm vị nào đủ điều kiện xác nhận mạnh.)")

    lines.append("")
    lines.append("REVIEW_ONLY (tín hiệu mâu thuẫn hoặc chưa chắc chắn; chỉ gợi ý nghe lại, KHÔNG kết luận lỗi)")
    if review_only:
        rev_txt = " ; ".join(f"{r['word']} [{r['start_sec']:.2f}s] ({r['note']})" for r in review_only)
        lines.append(f"  {rev_txt}")
    else:
        lines.append("  (Không có)")

    lines.append("")
    lines.append("PROSODY (quy đổi theo phân vị thực nghiệm)")
    for pl in prosody_lines:
        lines.append(f"  {pl}")
    lines.append(f"  Kết luận tất định: {prosody_conclusion_vi}")
    lines.append("")
    lines.append("DATA_QUALITY")
    lines.append(f"  {data_quality_note}")
    lines.append("</candidate_report>")

    return EvidenceCard(
        sample_id=report.sample_id,
        duration_sec=p.duration_sec,
        scored_words=scored_words,
        openpa=openpa,
        suggested_band_range=band_range,
        band_center=band_center,
        confirmed_patterns=confirmed_patterns,
        review_only=review_only,
        prosody_summary_lines=prosody_lines,
        prosody_conclusion_vi=prosody_conclusion_vi,
        prosody_profile=prosody_profile,
        asr_confidence=report.avg_asr_confidence,
        data_quality_note=data_quality_note,
        rendered_xml="\n".join(lines),
    )
