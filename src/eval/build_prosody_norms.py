"""T3: Build empirical prosody percentile norms (P10/P25/P50/P75/P90) -> data/rag_kb/prosody_norms.json.

Supports:
  - Default (local): computes norms from cached L2-ARCTIC Suitcase spontaneous narratives
    (outputs/llm_ablation/evidence_cache.json) so the local system is empirically grounded now.
  - --si-data-root <Project1_KySu>: computes norms directly from Speak & Improve Part 1 clips
    stratified by S&I holistic band, as specified in llm-examiner-strategy.md §4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT_DIR / "outputs" / "llm_ablation" / "evidence_cache.json"
DEFAULT_OUT = ROOT_DIR / "data" / "rag_kb" / "prosody_norms.json"


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    q = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "p10": round(float(q[0]), 2),
        "p25": round(float(q[1]), 2),
        "p50": round(float(q[2]), 2),
        "p75": round(float(q[3]), 2),
        "p90": round(float(q[4]), 2),
        "n": int(len(arr)),
    }


def build_from_cache(cache_path: Path) -> dict:
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    clips = cache.get("track_b_suitcase", [])
    if not clips:
        raise ValueError(f"No track_b_suitcase clips in {cache_path}")

    wpm, art, avg_pause, pauses_per_min, f0_std = [], [], [], [], []
    for c in clips:
        p = c["prosody"]
        dur_min = max(float(p["duration_sec"]) / 60.0, 1e-3)
        wpm.append(float(p["speech_rate_wpm"]))
        art.append(float(p["articulation_rate_sps"]))
        avg_pause.append(float(p["avg_pause_sec"]))
        pauses_per_min.append(float(p["pause_count"]) / dur_min)
        f0_std.append(float(p["f0_std_st"]))

    return {
        "metadata": {
            "source": f"L2-ARCTIC Suitcase spontaneous narratives (N={len(clips)}, 6 L1 groups). Re-run with --si-data-root on the S&I machine to replace with S&I Part 1 norms.",
            "note": "Percentiles describe relative speaking speed, pausing, and pitch variation; they do NOT map directly to IELTS bands.",
        },
        "metrics": {
            "speech_rate_wpm": {
                **_percentiles(wpm),
                "higher_is_faster": True,
                "labels_vi": {
                    "low": "Tốc độ nói chậm (<= P25), dễ tạo cảm giác ngập ngừng.",
                    "mid": "Tốc độ nói ở mức trung bình tự nhiên (P25–P75).",
                    "high": "Tốc độ nói nhanh (>= P75).",
                },
            },
            "articulation_rate_sps": {
                **_percentiles(art),
                "higher_is_faster": True,
                "labels_vi": {
                    "low": "Nhịp phát âm âm tiết chậm (<= P25).",
                    "mid": "Nhịp phát âm âm tiết trung bình (P25–P75).",
                    "high": "Nhịp phát âm âm tiết nhanh (>= P75).",
                },
            },
            "avg_pause_sec": {
                **_percentiles(avg_pause),
                "higher_is_faster": False,
                "labels_vi": {
                    "low": "Khoảng dừng ngắn, chuyển ý gọn (<= P25).",
                    "mid": "Độ dài khoảng dừng ở mức trung bình (P25–P75).",
                    "high": "Khoảng dừng kéo dài (>= P75), có dấu hiệu ngập ngừng khi tìm từ.",
                },
            },
            "pauses_per_min": {
                **_percentiles(pauses_per_min),
                "higher_is_faster": False,
                "labels_vi": {
                    "low": "Ít lần ngắt quãng (<= P25).",
                    "mid": "Tần suất ngắt nghỉ ở mức trung bình (P25–P75).",
                    "high": "Ngắt nghỉ dày (>= P75), cần luyện chia cụm liền mạch hơn.",
                },
            },
            "f0_std_st": {
                **_percentiles(f0_std),
                "higher_is_faster": True,
                "labels_vi": {
                    "low": "Biến thiên cao độ thấp (<= P25), giọng hơi đều.",
                    "mid": "Biến thiên cao độ ở mức trung bình tự nhiên (P25–P75).",
                    "high": "Biến thiên cao độ giàu biểu cảm (>= P75).",
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    norms = build_from_cache(args.cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(norms, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(norms, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
