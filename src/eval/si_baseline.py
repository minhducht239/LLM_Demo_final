"""Evaluate an audio-only ridge baseline on Speak & Improve Train Part 1.

Run as python -m src.eval.si_baseline --data-root <Project1_KySu>.
Requires NumPy, PyYAML, and FFmpeg on PATH. Artifacts stay under outputs/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import yaml


SAMPLE_RATE = 16_000
FRAME_SIZE = 400
HOP_SIZE = 160
FFT_SIZE = 512
MEL_BANDS = 26
SEED = 2026
VALIDATION_FRACTION = 0.20
RIDGE_ALPHA = 10.0
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "si_baseline"

FREQUENCIES = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
WINDOW = np.hanning(FRAME_SIZE)
MEL_EDGES = np.linspace(0, 2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700), MEL_BANDS + 2)
HZ_EDGES = 700 * (10 ** (MEL_EDGES / 2595) - 1)
MEL_FILTERS = np.maximum(
    0,
    np.minimum(
        (FREQUENCIES - HZ_EDGES[:-2, None]) / np.diff(HZ_EDGES)[:-1, None],
        (HZ_EDGES[2:, None] - FREQUENCIES) / np.diff(HZ_EDGES)[1:, None],
    ),
)
MFCC_BASIS = np.cos(
    np.pi / MEL_BANDS * (np.arange(MEL_BANDS)[:, None] + 0.5) * np.arange(1, 13)
)


def load_corpus_paths(data_root: Path) -> tuple[Path, dict]:
    config_path = data_root / "text_generate" / "config" / "si_paths.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent.parent / config["root"]).resolve()
    return root, config["train"]


def load_train_clips(data_root: Path):
    root, train = load_corpus_paths(data_root)
    score_lines = (root / train["sla"]["P1"]).read_text(encoding="utf-8-sig").splitlines()
    scores = {}
    for line in score_lines:
        if line.strip():
            submission, score, *_ = line.split("\t")
            scores[submission.strip()] = float(score)

    audio_dir = root / "speak_improve" / "data" / "flac" / "train"
    audio_by_id = {p.stem: p for p in audio_dir.rglob("*.flac")}
    annotations = json.loads((root / train["disfluent"]).read_text(encoding="utf-8"))
    clips = []
    missing_audio = missing_score = words = marks = marked_clips = 0
    seen = set()
    for entry in sorted(annotations["files"], key=lambda row: row["File-id"]):
        clip_id = entry["File-id"]
        transcript = entry["Transcript"]
        if clip_id[13:15] != "P1" or not transcript:
            continue
        if clip_id in seen:
            raise ValueError("Duplicate Part 1 clip in the Train annotation mapping.")
        seen.add(clip_id)
        submission = clip_id[:12]
        if clip_id not in audio_by_id:
            missing_audio += 1
            continue
        if submission not in scores:
            missing_score += 1
            continue
        clips.append((submission, audio_by_id[clip_id]))
        lexical_items = [item for item in transcript if "word" in item]
        clip_marks = sum("pronunciation" in item.get("marks", ()) for item in lexical_items)
        words += len(lexical_items)
        marks += clip_marks
        marked_clips += bool(clip_marks)

    counts = {
        "annotated_p1_clips": len(seen),
        "matched_clips": len(clips),
        "missing_train_audio": missing_audio,
        "missing_p1_score_after_audio_match": missing_score,
        "lexical_word_items": words,
        "lexical_pronunciation_marks": marks,
        "clips_with_pronunciation_marks": marked_clips,
    }
    return clips, scores, counts


def audio_features(path: Path, ffmpeg: str) -> np.ndarray:
    decoded = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
         "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    samples = np.frombuffer(decoded.stdout, dtype="<f4")
    if decoded.returncode or not samples.size:
        raise ValueError("FFmpeg failed to decode a matched Train clip.")
    duration = samples.size / SAMPLE_RATE
    if samples.size < FRAME_SIZE:
        samples = np.pad(samples, (0, FRAME_SIZE - samples.size))
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME_SIZE)[::HOP_SIZE]
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    log_rms = 20 * np.log10(np.maximum(rms, 1e-6))
    near_silence = log_rms < max(-60, float(np.quantile(log_rms, 0.95)) - 30)
    zero_crossings = np.mean(np.signbit(frames[:, 1:]) != np.signbit(frames[:, :-1]), axis=1)

    power = np.abs(np.fft.rfft(frames * WINDOW, n=FFT_SIZE, axis=1)) ** 2
    normalized = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-12)
    centroid = normalized @ FREQUENCIES
    flux = np.linalg.norm(np.diff(normalized, axis=0, prepend=normalized[:1]), axis=1)
    log_mel = np.log(np.maximum(power @ MEL_FILTERS.T, 1e-12))
    mfcc = log_mel @ MFCC_BASIS
    frame_features = np.column_stack((log_rms, zero_crossings, centroid, flux, mfcc))
    quantiles = np.quantile(frame_features, [0.1, 0.5, 0.9], axis=0)
    return np.concatenate(([np.log(duration), near_silence.mean()], quantiles.ravel()))


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - target
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def evaluate(clips, scores, ffmpeg: str, workers: int):
    grouped = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = (path for _, path in clips)
        features = pool.map(lambda path: audio_features(path, ffmpeg), paths)
        for (submission, _), vector in zip(clips, features, strict=True):
            grouped[submission].append(vector)

    submissions = sorted(grouped)
    if len(submissions) < 3:
        raise ValueError("At least three matched submissions are required.")
    pooled = np.stack([np.mean(grouped[submission], axis=0) for submission in submissions])
    target = np.array([scores[submission] for submission in submissions])
    count_per_submission = np.array([len(grouped[submission]) for submission in submissions])
    order = np.random.default_rng(SEED).permutation(len(submissions))
    validation_size = int(np.ceil(VALIDATION_FRACTION * len(submissions)))
    validation, fit = order[:validation_size], order[validation_size:]

    fit_x, fit_y = pooled[fit], target[fit]
    center = fit_x.mean(axis=0)
    spread = fit_x.std(axis=0)
    scale = np.where(spread > 1e-12, spread, 1)
    design = (fit_x - center) / scale
    intercept = fit_y.mean()
    penalty = RIDGE_ALPHA * np.eye(design.shape[1])
    coefficients = np.linalg.solve(
        design.T @ design + penalty, design.T @ (fit_y - intercept)
    )
    prediction = (pooled[validation] - center) / scale @ coefficients + intercept
    report = {
        "dataset_partition": "official Train",
        "target": "S&I holistic Part 1 score from the mapped Train SLA table",
        "unit": "submission",
        "clip_pooling": "unweighted mean of clip feature vectors",
        "seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "ridge_alpha": RIDGE_ALPHA,
        "feature_count": int(pooled.shape[1]),
        "fit": {"submissions": len(fit), "clips": int(count_per_submission[fit].sum())},
        "validation": {
            "submissions": len(validation),
            "clips": int(count_per_submission[validation].sum()),
            "fit_mean": metrics(target[validation], np.full(len(validation), intercept)),
            "audio_ridge": metrics(target[validation], prediction),
        },
        "limitations": [
            "The holistic target combines speaking skills. Errors do not measure "
            "pronunciation scoring or word-level detection quality.",
            "Audio summaries can reflect recording conditions, prompt, and response length.",
            "This is one internal Train split on the annotated subset. Generalization "
            "to other submissions or datasets has not been evaluated.",
        ],
    }
    weights = dict(center=center, scale=scale, coefficients=coefficients, intercept=intercept)
    return report, weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg is required on PATH.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")

    clips, scores, counts = load_train_clips(args.data_root)
    if not clips:
        parser.error("No clips matched the mapped Train annotations, scores, and audio.")
    print(f"Extracting audio features for {len(clips)} matched Train clips.", flush=True)
    report, weights = evaluate(clips, scores, ffmpeg, args.workers)
    report["coverage"] = counts
    result = json.dumps(report, indent=2) + "\n"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT_DIR / "weights.npz", **weights)
    (OUTPUT_DIR / "report.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
