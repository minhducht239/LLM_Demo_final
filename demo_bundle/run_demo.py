"""Chạy demo end-to-end toàn bộ pipeline 6 tầng trên các file âm thanh trong demo_bundle/audio/."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.llm.local_feedback import generate_feedback
from src.pronunciation import PronunciationAssessor


BUNDLE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BUNDLE_DIR / "audio"
OUTPUT_DIR = BUNDLE_DIR / "outputs"
SUPPORTED_EXTS = {".wav", ".mp3", ".m4a", ".flac"}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(
        p for p in AUDIO_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not audio_files:
        raise SystemExit(f"Không tìm thấy file âm thanh nào trong {AUDIO_DIR}")

    assessor = PronunciationAssessor()
    json_records: list[dict] = []
    text_blocks: list[str] = []

    for wav in audio_files:
        t0 = time.perf_counter()
        result = assessor.assess(wav)
        assess_sec = round(time.perf_counter() - t0, 2)

        t1 = time.perf_counter()
        prosody = result.evidence.prosody if result.evidence is not None else None
        feedback = generate_feedback(result.issues, prosody=prosody, openpa=result.openpa)
        feedback_sec = round(time.perf_counter() - t1, 2)

        record = {
            "audio_file": wav.name,
            "assess_time_sec": assess_sec,
            "feedback_time_sec": feedback_sec,
            "scoring_source": result.scoring_source,
            "cefr_reference_level": result.level,
            "reason": result.reason,
            "openpa": asdict(result.openpa) if result.openpa is not None else None,
            "transcript": result.evidence.transcript if result.evidence is not None else None,
            "avg_asr_confidence": result.evidence.avg_asr_confidence if result.evidence is not None else None,
            "word_count_scored": len(result.evidence.words) if result.evidence is not None else 0,
            "prosody": (
                {
                    "duration_sec": prosody.duration_sec,
                    "f0_mean_hz": prosody.f0_mean_hz,
                    "f0_std_st": prosody.f0_std_st,
                    "f0_range_st": prosody.f0_range_st,
                    "is_monotone": prosody.is_monotone,
                    "speech_rate_wpm": prosody.speech_rate_wpm,
                    "articulation_rate_sps": prosody.articulation_rate_sps,
                    "pause_count": prosody.pause_count,
                    "avg_pause_sec": prosody.avg_pause_sec,
                    "npvi_rhythm": prosody.npvi_rhythm,
                }
                if prosody is not None
                else None
            ),
            "issues": [issue.model_dump() for issue in result.issues],
            "review_words": [word.model_dump() for word in result.review_words],
            "feedback_vi": feedback,
        }
        json_records.append(record)

        lines = [
            "=" * 72,
            f"FILE: {wav.name} | assess={assess_sec:.2f}s | feedback={feedback_sec:.2f}s",
            f"SCORING_SOURCE: {result.scoring_source} | CEFR_REF: {result.level}",
        ]
        if result.openpa is not None:
            lines.append(
                f"OPENPA (0-10): total={result.openpa.total:.2f}, "
                f"accuracy={result.openpa.accuracy:.2f}, "
                f"fluency={result.openpa.fluency:.2f}, "
                f"prosodic={result.openpa.prosodic:.2f}"
            )
        if prosody is not None:
            lines.append(
                f"PROSODY (Praat): duration={prosody.duration_sec:.1f}s, "
                f"F0_mean={prosody.f0_mean_hz:.1f}Hz, F0_std={prosody.f0_std_st:.2f}st "
                f"(monotone={prosody.is_monotone}), WPM={prosody.speech_rate_wpm:.0f}, "
                f"pauses={prosody.pause_count} (avg={prosody.avg_pause_sec:.2f}s), "
                f"nPVI={prosody.npvi_rhythm:.1f}"
            )
        if result.evidence is not None:
            lines.append(f"TRANSCRIPT: {result.evidence.transcript}")
        lines.append(f"ISSUES ({len(result.issues)}):")
        for iss in result.issues:
            lines.append(
                f"  - {iss.word} [{iss.start_sec:.2f}-{iss.end_sec:.2f}s] "
                f"/{iss.canonical_ipa}/ -> [{iss.spoken_ipa}] "
                f"({iss.error_type}, {iss.severity}, {iss.error_detail})"
            )
        if result.review_words:
            review_str = ", ".join(
                f"{w.word.strip(' .,!?;:')} [{w.start_sec:.2f}-{w.end_sec:.2f}s, {w.error_detail or f'edit={w.phone_edit_ratio}'}]"
                for w in result.review_words
            )
            lines.append(f"REVIEW_WORDS: {review_str}")
        lines.append("FEEDBACK (VI):")
        lines.append(feedback)
        block = "\n".join(lines)
        text_blocks.append(block)
        print(block, flush=True)

    json_path = OUTPUT_DIR / "demo_results.json"
    txt_path = OUTPUT_DIR / "demo_results.txt"
    json_path.write_text(json.dumps(json_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    txt_path.write_text("\n\n".join(text_blocks) + "\n", encoding="utf-8")
    print(f"\nĐã lưu kết quả tại:\n- {json_path}\n- {txt_path}", flush=True)


if __name__ == "__main__":
    main()
