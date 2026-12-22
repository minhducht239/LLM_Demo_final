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

from src.llm.evidence_card import build_evidence_card
from src.llm.examiner import IELTSLLMExaminer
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
    examiner = IELTSLLMExaminer(backend="auto")
    json_records: list[dict] = []
    text_blocks: list[str] = []

    for wav in audio_files:
        t0 = time.perf_counter()
        result = assessor.assess(wav)
        assess_sec = round(time.perf_counter() - t0, 2)

        prosody = result.evidence.prosody if result.evidence is not None else None
        card = None
        ex_meta = None
        if result.evidence is not None and result.band_range is not None:
            card = build_evidence_card(result.evidence, result.issues, result.review_words, result.openpa)
            ex_meta = examiner.examine(card, temperature=0.0)

        record = {
            "audio_file": wav.name,
            "assess_time_sec": assess_sec,
            "examiner_time_sec": ex_meta.latency_sec if ex_meta is not None else 0.0,
            "examiner_backend": ex_meta.backend_used if ex_meta is not None else None,
            "postcheck_passed_first_try": ex_meta.passed_first_try if ex_meta is not None else None,
            "postcheck_retries": ex_meta.retries_used if ex_meta is not None else None,
            "scoring_source": result.scoring_source,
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
            "evidence_card_xml": card.rendered_xml if card is not None else None,
            "ielts_examiner": ex_meta.output.model_dump() if ex_meta is not None else None,
        }
        json_records.append(record)

        lines = [
            "=" * 72,
            f"FILE: {wav.name} | acoustic={assess_sec:.2f}s | examiner={record['examiner_time_sec']:.2f}s ({record['examiner_backend']})",
        ]
        if ex_meta is not None:
            ex = ex_meta.output
            lines.append(
                f"IELTS PRONUNCIATION BAND: {ex.pronunciation_band:.1f} "
                f"(range {ex.band_range_used[0]:.1f}-{ex.band_range_used[1]:.1f}) | "
                f"postcheck_1st={ex_meta.passed_first_try} retries={ex_meta.retries_used}"
            )
        if result.openpa is not None:
            lines.append(
                f"OPENPA (0-10): total={result.openpa.total:.2f}, "
                f"accuracy={result.openpa.accuracy:.2f}, "
                f"fluency={result.openpa.fluency:.2f}, "
                f"prosodic={result.openpa.prosodic:.2f}"
            )
        if card is not None:
            lines.append("--- EVIDENCE CARD ---")
            lines.append(card.rendered_xml)
        if ex_meta is not None:
            lines.append("--- IELTS EXAMINER FEEDBACK (VI) ---")
            lines.append(ex_meta.output.feedback_vi)
            lines.append("RUBRIC JUSTIFICATION: " + ex_meta.output.rubric_justification)
            if ex_meta.output.practice_drills:
                lines.append("DRILLS: " + " | ".join(ex_meta.output.practice_drills))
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
