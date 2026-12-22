"""Accuracy evaluation for OpenPA (fuann/openpa) in reference-text & ASR modes.

Evaluates:
1. Utterance-level 4-aspect APA accuracy (accuracy, fluency, prosodic, total) using
   PCC, SRCC, MAE, RMSE, QWK, ICC(2,1), Bias, SCR, and Adj(±1.0).
2. ASR sensitivity (manual reference text vs. local faster-whisper transcript + WER).
3. Word-level accuracy correlation & low-accuracy detection (ROC-AUC / PR-AUC).

Usage:
    python -m src.eval.eval_openpa --mode so762 --limit 250 --with-asr
    python -m src.eval.eval_openpa --mode si --data-root <Project1_KySu> --limit 100
"""

from __future__ import annotations

import argparse
import io
import json
from math import gcd
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import resample_poly
from sklearn.metrics import average_precision_score, roc_auc_score
import soundfile as sf
import yaml

from src.acoustic.openpa_scorer import OpenPAScorer, normalize_openpa_transcript
from src.asr.transcriber import LocalAudioTranscriber
from src.eval.metrics import compute_apa_metrics


SAMPLE_RATE = 16_000
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "openpa_eval"


def _load_audio_16k(source: bytes | Path, ffmpeg: str | None = None) -> np.ndarray:
    if isinstance(source, bytes):
        samples, rate = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
    else:
        try:
            samples, rate = sf.read(str(source), dtype="float32", always_2d=True)
            mono = samples.mean(axis=1)
        except Exception:
            if ffmpeg is None:
                raise
            proc = subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-i", str(source),
                 "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
                capture_output=True,
                check=True,
            )
            return np.frombuffer(proc.stdout, dtype="<f4")

    if rate != SAMPLE_RATE:
        g = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return mono


def _word_error_rate(refs: list[str], hyps: list[str]) -> float:
    edits = 0
    total = 0
    for ref, hyp in zip(refs, hyps):
        r = ref.split()
        h = hyp.split()
        n, m = len(r), len(h)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, m + 1):
                tmp = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if r[i - 1] == h[j - 1] else 1))
                prev = tmp
        edits += dp[m]
        total += n
    return round(edits / max(total, 1), 4)


def _aspect_summary(records: list[dict], prefix: str = "ref") -> dict:
    out = {}
    for aspect in ("accuracy", "fluency", "prosodic", "total"):
        yt = [r[f"true_{aspect}"] for r in records]
        yp = [r[f"{prefix}_{aspect}"] for r in records]
        m = compute_apa_metrics(yt, yp, scale="so762", adjacent_tolerance=1.0)
        std_true = float(np.std(yt))
        std_pred = float(np.std(yp))
        m["scr"] = round(std_pred / std_true, 4) if std_true > 1e-8 else 0.0
        out[aspect] = m
    return out


def evaluate_so762(limit: int, seed: int, device: str, with_asr: bool, asr_model: str) -> dict:
    from datasets import Audio, load_dataset

    corpus = load_dataset("mispeech/speechocean762", split="test").cast_column("audio", Audio(decode=False))
    indices = list(range(len(corpus)))
    random.Random(seed).shuffle(indices)
    if limit > 0:
        indices = indices[: min(limit, len(indices))]
    subset = corpus.select(indices)

    scorer = OpenPAScorer(device=device)
    scorer.load_model()
    transcriber = LocalAudioTranscriber(model_name=asr_model, device="cpu", compute_type="int8") if with_asr else None

    rows = []
    word_true_acc: list[float] = []
    word_pred_acc: list[float] = []
    asr_refs: list[str] = []
    asr_hyps: list[str] = []
    asr_empty = 0

    with TemporaryDirectory(prefix="openpa_eval_") as tmpdir:
        tmp_wav = Path(tmpdir) / "clip.wav"
        for idx, row in enumerate(subset):
            rec = row["audio"]
            audio = _load_audio_16k(rec["bytes"] if rec["bytes"] is not None else Path(rec["path"]))
            ref_res = scorer.score_array(audio, row["text"])

            # Align word-level accuracy where word counts match cleanly
            gt_words = row.get("words") or []
            if len(gt_words) == len(ref_res.words):
                for gw, pw in zip(gt_words, ref_res.words):
                    word_true_acc.append(float(gw["accuracy"]))
                    word_pred_acc.append(float(pw.accuracy))

            item = {
                "speaker": row["speaker"],
                "age": int(row["age"]),
                "true_accuracy": float(row["accuracy"]),
                "true_fluency": float(row["fluency"]),
                "true_prosodic": float(row["prosodic"]),
                "true_total": float(row["total"]),
                "ref_accuracy": ref_res.utterance.accuracy,
                "ref_fluency": ref_res.utterance.fluency,
                "ref_prosodic": ref_res.utterance.prosodic,
                "ref_total": ref_res.utterance.total,
            }

            if transcriber is not None:
                sf.write(str(tmp_wav), audio, SAMPLE_RATE, subtype="PCM_16")
                asr = transcriber.transcribe(tmp_wav)
                norm_ref = normalize_openpa_transcript(row["text"])
                norm_hyp = normalize_openpa_transcript(asr.transcript)
                asr_refs.append(norm_ref)
                asr_hyps.append(norm_hyp)
                if norm_hyp:
                    asr_res = scorer.score_array(audio, asr.transcript)
                    item["asr_accuracy"] = asr_res.utterance.accuracy
                    item["asr_fluency"] = asr_res.utterance.fluency
                    item["asr_prosodic"] = asr_res.utterance.prosodic
                    item["asr_total"] = asr_res.utterance.total
                else:
                    asr_empty += 1
            rows.append(item)

    adults = [r for r in rows if r["age"] >= 18]
    report: dict = {
        "mode": "so762_openpa_evaluation",
        "model": "fuann/openpa (openai/whisper-medium + LoRA)",
        "seed": seed,
        "clips_evaluated": len(rows),
        "reference_text_mode": {
            "all_speakers": _aspect_summary(rows, prefix="ref"),
            "adults_only_age_18_plus": _aspect_summary(adults, prefix="ref") if len(adults) >= 10 else {},
        },
    }

    if len(word_true_acc) >= 10:
        wt = np.array(word_true_acc)
        wp = np.array(word_pred_acc)
        wm = compute_apa_metrics(wt, wp, scale="so762", adjacent_tolerance=1.0)
        low_w = (wt <= 6.0).astype(int)
        if 0 < low_w.sum() < len(low_w):
            wm["low_word_base_rate"] = round(float(low_w.mean()), 4)
            wm["low_word_roc_auc"] = round(float(roc_auc_score(low_w, -wp)), 4)
            wm["low_word_pr_auc"] = round(float(average_precision_score(low_w, -wp)), 4)
        wm["words_evaluated"] = len(word_true_acc)
        report["word_level_accuracy_reference_mode"] = wm

    if with_asr:
        asr_rows = [r for r in rows if "asr_total" in r]
        asr_adults = [r for r in asr_rows if r["age"] >= 18]
        report["asr_open_response_mode"] = {
            "asr_backend": f"faster-whisper ({asr_model})",
            "asr_wer": _word_error_rate(asr_refs, asr_hyps),
            "empty_asr_clips": asr_empty,
            "scored_clips": len(asr_rows),
            "all_speakers": _aspect_summary(asr_rows, prefix="asr") if len(asr_rows) >= 2 else {},
            "adults_only_age_18_plus": _aspect_summary(asr_adults, prefix="asr") if len(asr_adults) >= 10 else {},
            "ref_vs_asr_mean_abs_shift_total": round(
                float(np.mean([abs(r["asr_total"] - r["ref_total"]) for r in asr_rows])), 4
            ) if asr_rows else 0.0,
        }

    return report


def evaluate_si(
    data_root: Path,
    limit: int,
    seed: int,
    device: str,
    with_asr: bool = False,
    asr_model: str = "base",
) -> dict:
    """Zero-shot OpenPA evaluation on Speak & Improve Train Part 1 (holistic + word tags)."""
    from collections import defaultdict
    from scipy.stats import pearsonr, spearmanr

    config_path = data_root / "text_generate" / "config" / "si_paths.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent.parent / cfg["root"]).resolve()
    score_lines = (root / cfg["train"]["sla"]["P1"]).read_text(encoding="utf-8-sig").splitlines()
    scores = {}
    for line in score_lines:
        if line.strip():
            sub, sc, *_ = line.split("\t")
            scores[sub.strip()] = float(sc)

    audio_dir = root / "speak_improve" / "data" / "flac" / "train"
    audio_by_id = {p.stem: p for p in audio_dir.rglob("*.flac")}
    annotations = json.loads((root / cfg["train"]["disfluent"]).read_text(encoding="utf-8"))

    clips = []
    for entry in sorted(annotations["files"], key=lambda r: r["File-id"]):
        clip_id = entry["File-id"]
        sub = clip_id[:12]
        if clip_id[13:15] != "P1" or not entry["Transcript"] or clip_id not in audio_by_id or sub not in scores:
            continue
        clips.append((clip_id, sub, audio_by_id[clip_id], entry["Transcript"], scores[sub]))

    random.Random(seed).shuffle(clips)
    if limit > 0:
        clips = clips[: min(limit, len(clips))]

    ffmpeg = shutil.which("ffmpeg")
    scorer = OpenPAScorer(device=device)
    scorer.load_model()
    transcriber = LocalAudioTranscriber(model_name=asr_model, device="cpu", compute_type="int8") if with_asr else None

    clip_rows = []
    asr_clip_rows = []
    word_labels = []
    word_neg_acc = []
    skipped_over_30s = 0
    skipped_over_60s = 0

    with TemporaryDirectory(prefix="openpa_si_") as tmpdir:
        tmp_wav = Path(tmpdir) / "clip.wav"
        for clip_id, sub, path, transcript, holistic_score in clips:
            lex_items = [item for item in transcript if "word" in item]
            raw_words = [item["word"] for item in lex_items]
            tags = [1 if "pronunciation" in item.get("marks", ()) else 0 for item in lex_items]
            audio = _load_audio_16k(path, ffmpeg=ffmpeg)
            dur = len(audio) / SAMPLE_RATE
            if dur > 60.0:
                skipped_over_60s += 1
                continue

            if dur <= 30.0:
                try:
                    res = scorer.score_array(audio, " ".join(raw_words))
                    clip_rows.append({
                        "clip_id": clip_id,
                        "submission": sub,
                        "holistic": holistic_score,
                        "accuracy": res.utterance.accuracy,
                        "fluency": res.utterance.fluency,
                        "prosodic": res.utterance.prosodic,
                        "total": res.utterance.total,
                    })
                    if len(res.words) == len(tags):
                        word_labels.extend(tags)
                        word_neg_acc.extend([-w.accuracy for w in res.words])
                except ValueError:
                    pass
            else:
                skipped_over_30s += 1

            if transcriber is not None:
                sf.write(str(tmp_wav), audio, SAMPLE_RATE, subtype="PCM_16")
                asr = transcriber.transcribe(tmp_wav)
                if asr.transcript.strip():
                    try:
                        asr_res = scorer.score_file(tmp_wav, asr.transcript, words=asr.words)
                        asr_clip_rows.append({
                            "clip_id": clip_id,
                            "submission": sub,
                            "holistic": holistic_score,
                            "accuracy": asr_res.utterance.accuracy,
                            "fluency": asr_res.utterance.fluency,
                            "prosodic": asr_res.utterance.prosodic,
                            "total": asr_res.utterance.total,
                        })
                    except ValueError:
                        pass

    def _corr_block(rows: list[dict]) -> dict:
        if len(rows) < 2:
            return {}
        hol = np.array([r["holistic"] for r in rows])
        clip_corr = {}
        for asp in ("accuracy", "fluency", "prosodic", "total"):
            vals = np.array([r[asp] for r in rows])
            if np.std(hol) > 0 and np.std(vals) > 0:
                clip_corr[asp] = {
                    "pcc_vs_si_holistic": round(float(pearsonr(hol, vals).statistic), 4),
                    "srcc_vs_si_holistic": round(float(spearmanr(hol, vals).statistic), 4),
                }
        # Submission-level pooled correlation (matching S&I SLA score granularity)
        by_sub: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_sub[r["submission"]].append(r)
        sub_corr = {}
        if len(by_sub) >= 3:
            sub_hol = np.array([items[0]["holistic"] for items in by_sub.values()])
            for asp in ("accuracy", "fluency", "prosodic", "total"):
                sub_vals = np.array([np.mean([x[asp] for x in items]) for items in by_sub.values()])
                if np.std(sub_hol) > 0 and np.std(sub_vals) > 0:
                    sub_corr[asp] = {
                        "pcc_vs_si_holistic": round(float(pearsonr(sub_hol, sub_vals).statistic), 4),
                        "srcc_vs_si_holistic": round(float(spearmanr(sub_hol, sub_vals).statistic), 4),
                    }
        return {
            "clips_scored": len(rows),
            "submissions_scored": len(by_sub),
            "clip_level": clip_corr,
            "submission_level": sub_corr,
        }

    word_eval = {}
    if word_labels and sum(word_labels) > 0:
        yl = np.array(word_labels, dtype=int)
        sc = np.array(word_neg_acc, dtype=float)
        word_eval = {
            "scored_words": len(word_labels),
            "scored_positive": int(yl.sum()),
            "average_precision_word_accuracy": round(float(average_precision_score(yl, sc)), 4),
            "roc_auc_word_accuracy": round(float(roc_auc_score(yl, sc)), 4),
        }

    report: dict = {
        "mode": "si_openpa_zero_shot",
        "model": "fuann/openpa",
        "seed": seed,
        "selected_clips": len(clips),
        "clips_skipped_gt_30s_ref_mode": skipped_over_30s,
        "clips_skipped_gt_60s": skipped_over_60s,
        "reference_text_mode": _corr_block(clip_rows),
        "word_level_tag_detection": word_eval,
    }
    if with_asr:
        report["asr_open_response_mode"] = _corr_block(asr_clip_rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["so762", "si"], default="so762")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--with-asr", action="store_true")
    parser.add_argument("--asr-model", default="base")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "so762":
        report = evaluate_so762(args.limit, args.seed, args.device, args.with_asr, args.asr_model)
    else:
        if args.data_root is None:
            parser.error("--data-root is required for --mode si")
        report = evaluate_si(
            args.data_root,
            args.limit,
            args.seed,
            args.device,
            with_asr=args.with_asr,
            asr_model=args.asr_model,
        )

    out_path = args.output or (OUTPUT_DIR / f"{args.mode}_openpa.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
