"""Accuracy evaluation for KoelLabs/xlsr-english-01 (and CTC phoneme baselines).

Supports two accuracy evaluation modes:
1. `so762`: Utterance-level PER, GOP/EditRatio correlation (PCC/SRCC) with human
   accuracy, and low-accuracy detection (ROC-AUC / PR-AUC) on mispeech/speechocean762.
   NOTE: SpeechOcean is part of KoelLabs/xlsr-english-01's 41h training mix, so this
   mode is for IPA mapping verification and comparative diagnostics, NOT zero-shot claims.
2. `si`: True zero-shot out-of-domain word-level pronunciation tag detection on
   Speak & Improve (S&I) using forced alignment (facebook/wav2vec2-base-960h), matching
   the exact JSON report schema (average_precision + thresholds 0.25/0.50/0.75) plus
   filtered content-word + GOP-margin ranking metrics.

Usage:
    python -m src.eval.eval_koellabs_xlsr --mode so762 --limit 200
    python -m src.eval.eval_koellabs_xlsr --mode si --data-root <Project1_KySu> --limit 100
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
from math import gcd, log
from pathlib import Path
import random
import re
import shutil
import subprocess
from typing import Sequence

import cmudict
import numpy as np
from scipy.signal import resample_poly
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoTokenizer
import yaml

from src.acoustic.segmental import (
    SegmentalAnalyzer,
    _CTC_EQUIVALENTS,
    _ENGLISH_PHONES,
    _dictionary_pronunciations,
    align_phonemes,
    is_function_word,
)


SAMPLE_RATE = 16_000
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
DEFAULT_MODEL = "KoelLabs/xlsr-english-01"
DEFAULT_ALIGNER = "facebook/wav2vec2-base-960h"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "koellabs_xlsr_eval"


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


def _canonical_sentence_ipa(text: str, lexicon: dict[str, list[list[str]]]) -> list[tuple[str, set[tuple[str, ...]]]]:
    words_out: list[tuple[str, set[tuple[str, ...]]]] = []
    for raw in WORD_RE.findall(text):
        key = raw.lower()
        variants = _dictionary_pronunciations(lexicon.get(key, ()), include_uk_non_rhotic=True)
        if variants:
            words_out.append((raw, variants))
    return words_out


def _score_utterance_phones(
    analyzer: SegmentalAnalyzer,
    audio: np.ndarray,
    word_variants: list[tuple[str, set[tuple[str, ...]]]],
) -> dict[str, float]:
    """Decode full utterance IPA and compute PER, mean GOP, and GOP margin."""
    posteriors = analyzer._infer_posteriors(audio)
    observed_objs = list(analyzer._decode_phones(posteriors))
    total_obs = len(observed_objs)
    unmapped = sum(1 for p in observed_objs if p.symbol not in _ENGLISH_PHONES and p.symbol not in _CTC_EQUIVALENTS)
    spoken = [p.symbol for p in observed_objs if p.symbol != ""]

    # Build shortest-canonical sequence (greedily pick primary variant per word).
    canonical = [phone for _, variants in word_variants for phone in sorted(variants)[0]]
    if not canonical or not spoken:
        return {
            "per": 1.0,
            "gop_mean": -10.0,
            "gop_margin_mean": -10.0,
            "unmapped_tokens": float(unmapped),
            "observed_tokens": float(total_obs),
        }

    ops = align_phonemes(canonical, spoken, allow_allophones=True)
    edits = sum(op.op != "match" for op in ops)
    per = edits / len(canonical)

    # Compute continuous GOP and posterior margin at aligned CTC peaks.
    obs_iter = iter(observed_objs)
    gops: list[float] = []
    margins: list[float] = []
    for op in ops:
        if op.op == "deletion":
            gops.append(log(1e-6))
            margins.append(log(1e-6))
            continue
        phone = next(obs_iter)
        ids = analyzer._ids_by_phone.get(op.canonical, []) if op.canonical else []
        if op.op == "match":
            p_target = max(phone.posterior, 1e-6)
            # Best competing non-target, non-blank token at this peak frame
            row = posteriors[phone.peak_frame].copy()
            for skip_id in analyzer._skip_ids:
                if skip_id < len(row):
                    row[skip_id] = 0.0
            for tid in ids:
                if tid < len(row):
                    row[tid] = 0.0
            p_rival = max(float(row.max()), 1e-6)
            gops.append(log(p_target))
            margins.append(log(p_target) - log(p_rival))
        elif op.op == "substitution":
            p_target = max(float(posteriors[phone.peak_frame, ids].sum()) if ids else 0.0, 1e-6)
            p_rival = max(phone.posterior, 1e-6)
            gops.append(log(p_target))
            margins.append(log(p_target) - log(p_rival))

    return {
        "per": float(per),
        "gop_mean": float(np.mean(gops)) if gops else -10.0,
        "gop_margin_mean": float(np.mean(margins)) if margins else -10.0,
        "unmapped_tokens": float(unmapped),
        "observed_tokens": float(total_obs),
    }


def evaluate_so762(model_id: str, limit: int, seed: int, device: str) -> dict:
    from datasets import Audio, load_dataset

    corpus = load_dataset("mispeech/speechocean762", split="test").cast_column("audio", Audio(decode=False))
    indices = list(range(len(corpus)))
    random.Random(seed).shuffle(indices)
    if limit > 0:
        indices = indices[: min(limit, len(indices))]
    subset = corpus.select(indices)

    lexicon = cmudict.dict()
    analyzer = SegmentalAnalyzer(phoneme_model=model_id, device=device, include_acoustic_coverage=True)
    analyzer.load_model()

    # Check exact vocab coverage of this model
    unmapped_vocab = sorted(
        tok for tok, tid in analyzer._phones_by_id.items() if False
    )
    _ = unmapped_vocab

    rows = []
    total_obs = 0
    total_unmapped = 0
    for row in subset:
        word_variants = _canonical_sentence_ipa(row["text"], lexicon)
        if not word_variants:
            continue
        rec = row["audio"]
        audio = _load_audio_16k(rec["bytes"] if rec["bytes"] is not None else Path(rec["path"]))
        stats = _score_utterance_phones(analyzer, audio, word_variants)
        total_obs += int(stats["observed_tokens"])
        total_unmapped += int(stats["unmapped_tokens"])
        rows.append({
            "speaker": row["speaker"],
            "age": int(row["age"]),
            "accuracy": float(row["accuracy"]),
            "total": float(row["total"]),
            "per": stats["per"],
            "gop_mean": stats["gop_mean"],
            "gop_margin_mean": stats["gop_margin_mean"],
        })

    def _summarize(items: list[dict]) -> dict:
        acc = np.array([r["accuracy"] for r in items])
        tot = np.array([r["total"] for r in items])
        neg_per = -np.array([r["per"] for r in items])
        gop = np.array([r["gop_mean"] for r in items])
        margin = np.array([r["gop_margin_mean"] for r in items])
        low_acc = (acc <= 6.0).astype(int)

        out = {
            "clips": len(items),
            "mean_per": round(float(np.mean(-neg_per)), 4),
            "median_per": round(float(np.median(-neg_per)), 4),
            "pcc_neg_per_vs_accuracy": round(float(pearsonr(acc, neg_per).statistic), 4),
            "srcc_neg_per_vs_accuracy": round(float(spearmanr(acc, neg_per).statistic), 4),
            "pcc_gop_vs_accuracy": round(float(pearsonr(acc, gop).statistic), 4),
            "srcc_gop_vs_accuracy": round(float(spearmanr(acc, gop).statistic), 4),
            "pcc_margin_vs_accuracy": round(float(pearsonr(acc, margin).statistic), 4),
            "srcc_margin_vs_accuracy": round(float(spearmanr(acc, margin).statistic), 4),
            "pcc_gop_vs_total": round(float(pearsonr(tot, gop).statistic), 4),
        }
        if 0 < low_acc.sum() < len(low_acc):
            out["low_acc_base_rate"] = round(float(low_acc.mean()), 4)
            out["low_acc_roc_auc_per"] = round(float(roc_auc_score(low_acc, -neg_per)), 4)
            out["low_acc_pr_auc_per"] = round(float(average_precision_score(low_acc, -neg_per)), 4)
            out["low_acc_roc_auc_gop"] = round(float(roc_auc_score(low_acc, -gop)), 4)
            out["low_acc_pr_auc_gop"] = round(float(average_precision_score(low_acc, -gop)), 4)
            out["low_acc_roc_auc_margin"] = round(float(roc_auc_score(low_acc, -margin)), 4)
            out["low_acc_pr_auc_margin"] = round(float(average_precision_score(low_acc, -margin)), 4)
        return out

    adults = [r for r in rows if r["age"] >= 18]
    return {
        "mode": "so762_mapping_and_accuracy_diagnostic",
        "model": model_id,
        "seed": seed,
        "warning": (
            "SpeechOcean is included in KoelLabs/xlsr-english-01's 41h training mixture. "
            "Use these numbers for IPA mapping sanity and comparative diagnostics, not zero-shot claims."
        ),
        "mapped_vocab_tokens": len(analyzer._phones_by_id),
        "observed_phone_tokens": total_obs,
        "unmapped_phone_tokens": total_unmapped,
        "unmapped_token_rate": round(total_unmapped / max(total_obs, 1), 6),
        "all_speakers": _summarize(rows),
        "adults_only_age_18_plus": _summarize(adults) if len(adults) >= 10 else {},
    }


def _ctc_forced_align_words(
    audio: np.ndarray,
    words: Sequence[str],
    align_model,
    align_fe,
    align_vocab: dict[str, int],
    blank_id: int,
    device: str,
) -> list[tuple[float, float, float] | None]:
    """Simple Viterbi CTC character alignment returning (start_sec, end_sec, mean_logp) per word."""
    cleaned = [re.sub(r"[^A-Z']", "", w.upper()) for w in words]
    word_spans: list[tuple[int, int] | None] = []
    tokens: list[int] = []
    sep_id = align_vocab.get("|", align_vocab.get(" "))

    for idx, cw in enumerate(cleaned):
        if idx > 0 and sep_id is not None and tokens:
            tokens.append(sep_id)
        start_tok = len(tokens)
        ids = [align_vocab[ch] for ch in cw if ch in align_vocab]
        if not ids:
            word_spans.append(None)
            continue
        tokens.extend(ids)
        word_spans.append((start_tok, len(tokens)))

    if not tokens:
        return [None] * len(words)

    inp = align_fe(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = align_model(**inp).logits[0]
        logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    T, _ = logp.shape
    L = len(tokens)
    if T < L:
        return [None] * len(words)

    # Extended CTC state sequence: blank, tok0, blank, tok1, ..., blank
    S = 2 * L + 1
    ext = [blank_id if s % 2 == 0 else tokens[s // 2] for s in range(S)]
    neg_inf = -1e18
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = logp[0, ext[0]]
    dp[0, 1] = logp[0, ext[1]]

    for t in range(1, T):
        for s in range(S):
            best_prev = s
            best_val = dp[t - 1, s]
            if s > 0 and dp[t - 1, s - 1] > best_val:
                best_val = dp[t - 1, s - 1]
                best_prev = s - 1
            if s > 1 and ext[s] != blank_id and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best_val:
                best_val = dp[t - 1, s - 2]
                best_prev = s - 2
            dp[t, s] = best_val + logp[t, ext[s]]
            bp[t, s] = best_prev

    end_state = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = [0] * T
    cur = end_state
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    token_frames: dict[int, list[int]] = defaultdict(list)
    for t, s in enumerate(path):
        if s % 2 == 1:
            token_frames[s // 2].append(t)

    frame_sec = (len(audio) / SAMPLE_RATE) / T
    results: list[tuple[float, float, float] | None] = []
    for span in word_spans:
        if span is None:
            results.append(None)
            continue
        frames = [f for tok_i in range(span[0], span[1]) for f in token_frames.get(tok_i, ())]
        if not frames:
            results.append(None)
            continue
        start_s = min(frames) * frame_sec
        end_s = (max(frames) + 1) * frame_sec
        mean_lp = float(np.mean([logp[f, tokens[path[f] // 2]] for f in frames]))
        results.append((start_s, end_s, mean_lp))
    return results


def _threshold_table(y_true: np.ndarray, scores: np.ndarray, total_ref_pos: int, thresholds: Sequence[float]) -> list[dict]:
    out = []
    for thr in thresholds:
        pred = scores >= thr
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum((~pred) & (y_true == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_scored = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rec_all = tp / total_ref_pos if total_ref_pos > 0 else 0.0
        out.append({
            "threshold": thr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall_on_scored_words": rec_scored,
            "recall_including_unscored": rec_all,
        })
    return out


def evaluate_si(model_id: str, data_root: Path, limit: int, seed: int, device: str, aligner_id: str) -> dict:
    """Zero-shot word-level pronunciation detection on Speak & Improve Train Part 1."""
    config_path = data_root / "text_generate" / "config" / "si_paths.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = (config_path.parent.parent / cfg["root"]).resolve()
    audio_dir = root / "speak_improve" / "data" / "flac" / "train"
    audio_by_id = {p.stem: p for p in audio_dir.rglob("*.flac")}
    annotations = json.loads((root / cfg["train"]["disfluent"]).read_text(encoding="utf-8"))

    clips = []
    for entry in sorted(annotations["files"], key=lambda r: r["File-id"]):
        clip_id = entry["File-id"]
        if clip_id[13:15] != "P1" or not entry["Transcript"] or clip_id not in audio_by_id:
            continue
        clips.append((clip_id, audio_by_id[clip_id], entry["Transcript"]))

    random.Random(seed).shuffle(clips)
    if limit > 0:
        clips = clips[: min(limit, len(clips))]

    ffmpeg = shutil.which("ffmpeg")
    lexicon = cmudict.dict()
    analyzer = SegmentalAnalyzer(phoneme_model=model_id, device=device, include_acoustic_coverage=True)
    analyzer.load_model()

    target_device = analyzer.device
    align_fe = AutoFeatureExtractor.from_pretrained(aligner_id)
    align_tok = AutoTokenizer.from_pretrained(aligner_id)
    align_model = AutoModelForCTC.from_pretrained(aligner_id).to(target_device).eval()
    align_vocab = align_tok.get_vocab()
    align_blank = align_model.config.pad_token_id

    ref_words = 0
    ref_pos = 0
    processed = 0
    skipped_60s = 0
    all_records = []

    for clip_id, path, transcript in clips:
        lex_items = [item for item in transcript if "word" in item]
        words = [item["word"] for item in lex_items]
        labels = [1 if "pronunciation" in item.get("marks", ()) else 0 for item in lex_items]
        ref_words += len(words)
        ref_pos += sum(labels)

        audio = _load_audio_16k(path, ffmpeg=ffmpeg)
        duration = len(audio) / SAMPLE_RATE
        if duration > 60.0:
            skipped_60s += 1
            continue
        processed += 1

        spans = _ctc_forced_align_words(audio, words, align_model, align_fe, align_vocab, align_blank, target_device)
        posteriors = analyzer._infer_posteriors(audio)
        phone_events = [
            (analyzer._frame_center + p.peak_frame * analyzer._frame_stride, p)
            for p in analyzer._decode_phones(posteriors)
            if p.posterior >= 0.55
        ]

        for word, label, span in zip(words, labels, spans):
            if span is None:
                continue
            start_s, end_s, align_lp = span
            key = word.lower().replace("’", "'").strip(" \".,!?;:()[]“”")
            variants = _dictionary_pronunciations(lexicon.get(key, ()), include_uk_non_rhotic=True)
            if not variants:
                continue
            s_samp, e_samp = round(start_s * SAMPLE_RATE), round(end_s * SAMPLE_RATE)
            w_phones = [p for sample, p in phone_events if s_samp <= sample < e_samp]
            if not w_phones:
                continue
            spoken = tuple(p.symbol for p in w_phones)
            best_ratio = float("inf")
            best_align = None
            best_expected = None
            for v in sorted(variants):
                al = align_phonemes(v, spoken, allow_allophones=True)
                ratio = sum(op.op != "match" for op in al) / max(len(v), len(spoken))
                if ratio < best_ratio:
                    best_ratio, best_align, best_expected = ratio, al, v

            # Compute continuous GOP margin for ranking
            obs_iter = iter(w_phones)
            margins = []
            for op in best_align:
                if op.op == "deletion":
                    margins.append(log(1e-6))
                    continue
                ph = next(obs_iter)
                ids = analyzer._ids_by_phone.get(op.canonical, []) if op.canonical else []
                if op.op == "match":
                    row = posteriors[ph.peak_frame].copy()
                    for sid in analyzer._skip_ids:
                        if sid < len(row):
                            row[sid] = 0.0
                    for tid in ids:
                        if tid < len(row):
                            row[tid] = 0.0
                    margins.append(log(max(ph.posterior, 1e-6)) - log(max(float(row.max()), 1e-6)))
                elif op.op == "substitution":
                    pt = max(float(posteriors[ph.peak_frame, ids].sum()) if ids else 0.0, 1e-6)
                    margins.append(log(pt) - log(max(ph.posterior, 1e-6)))

            all_records.append({
                "clip_id": clip_id,
                "word": word,
                "label": label,
                "is_function": is_function_word(word),
                "n_phones": len(best_expected),
                "duration_sec": round(end_s - start_s, 4),
                "align_logp": round(align_lp, 4),
                "edit_ratio": float(best_ratio),
                "neg_margin_min": float(-min(margins)) if margins else 10.0,
            })

    y_all = np.array([r["label"] for r in all_records], dtype=int)
    s_edit = np.array([r["edit_ratio"] for r in all_records], dtype=float)
    s_margin = np.array([r["neg_margin_min"] for r in all_records], dtype=float)

    content = [r for r in all_records if not r["is_function"] and r["n_phones"] >= 3 and 0.12 <= r["duration_sec"] <= 1.5]
    y_cw = np.array([r["label"] for r in content], dtype=int)
    s_cw_edit = np.array([r["edit_ratio"] for r in content], dtype=float)
    s_cw_margin = np.array([r["neg_margin_min"] for r in content], dtype=float)

    return {
        "checkpoint": model_id,
        "timing": "forced",
        "timing_model": aligner_id,
        "seed": seed,
        "selected_clips": len(clips),
        "method": "Manual transcript; KoelLabs/CTC IPA with UK variants + GOP margin",
        "reference_words": ref_words,
        "reference_positive": ref_pos,
        "clips_processed": processed,
        "clips_over_60_seconds_skipped": skipped_60s,
        "scored_words": len(all_records),
        "scored_positive": int(y_all.sum()),
        "average_precision": float(average_precision_score(y_all, s_edit)) if y_all.sum() else 0.0,
        "average_precision_gop_margin": float(average_precision_score(y_all, s_margin)) if y_all.sum() else 0.0,
        "thresholds": _threshold_table(y_all, s_edit, ref_pos, [0.25, 0.5, 0.75]),
        "content_words_filtered": {
            "scored_words": len(content),
            "scored_positive": int(y_cw.sum()),
            "average_precision_edit": float(average_precision_score(y_cw, s_cw_edit)) if y_cw.sum() else 0.0,
            "average_precision_gop_margin": float(average_precision_score(y_cw, s_cw_margin)) if y_cw.sum() else 0.0,
            "thresholds": _threshold_table(y_cw, s_cw_edit, ref_pos, [0.25, 0.5, 0.75]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["so762", "si"], default="so762")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--aligner", default=DEFAULT_ALIGNER)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "so762":
        report = evaluate_so762(args.model, args.limit, args.seed, args.device)
    else:
        if args.data_root is None:
            parser.error("--data-root is required for --mode si")
        report = evaluate_si(args.model, args.data_root, args.limit, args.seed, args.device, args.aligner)

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.model)
    out_path = args.output or (OUTPUT_DIR / f"{args.mode}_{slug}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
