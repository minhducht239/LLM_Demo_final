"""Evaluate an L2-ARCTIC CTC checkpoint against S&I manual word tags."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
from itertools import groupby

import cmudict
import numpy as np
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import average_precision_score
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoProcessor

from src.asr.transcriber import LocalAudioTranscriber


def normalized(word):
    return re.sub(r"[^a-z']", "", word.lower().replace("’", "'"))


def forced_spans(log_probs, target, owners, blank, stride, center, rate):
    """Find the maximum probability CTC path through a fixed transcript."""
    if not target:
        return []
    states = np.full(2 * len(target) + 1, blank, dtype=np.int32)
    states[1::2] = target
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    previous = np.full(len(states), -np.inf)
    previous[0] = 0
    trace = np.empty((len(log_probs), len(states)), dtype=np.int8)
    positions = np.arange(len(states))
    for frame, probabilities in enumerate(log_probs):
        one = np.r_[-np.inf, previous[:-1]]
        two = np.where(skip, np.r_[-np.inf, -np.inf, previous[:-2]], -np.inf)
        choices = np.stack((previous, one, two))
        trace[frame] = choices.argmax(axis=0)
        previous = choices[trace[frame], positions] + probabilities[states]
    state = len(states) - 2 + int(previous[-1] > previous[-2])
    if not np.isfinite(previous[state]):
        return []
    bounds = {}
    for frame in range(len(log_probs) - 1, -1, -1):
        if state % 2:
            owner = owners[state // 2]
            if owner is not None:
                bounds.setdefault(owner, [frame, frame])[0] = frame
        state -= int(trace[frame, state])
    return [(i, max(0, (start * stride + center - stride / 2) / rate),
             (end * stride + center + stride / 2) / rate)
            for i, (start, end) in sorted(bounds.items())]


def frame_geometry(config):
    stride, center = 1, 0.0
    for kernel, step in zip(config.conv_kernel, config.conv_stride, strict=True):
        center += (kernel - 1) * stride / 2
        stride *= step
    return stride, center


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("S&I_dataset"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100, help="Number of clips, or 0 for all")
    parser.add_argument("--timing", choices=("asr", "forced"), default="asr")
    parser.add_argument("--aligner", default="facebook/wav2vec2-base-960h")
    parser.add_argument("--output", type=Path, default=Path("outputs/si_ctc_baseline/report.json"))
    parser.add_argument("--review-output", type=Path, help="Export a deterministic local listening sample")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    records = json.loads((args.dataset / "index.json").read_text(encoding="utf-8"))["records"]
    rows = [r for r in records if r["annotation"] and r["annotation"]["label"] == "manual_disfluent"]
    random.Random(42).shuffle(rows)
    rows = rows[:args.limit] if args.limit else rows
    vocab = json.loads((args.checkpoint / "phone_vocab.json").read_text(encoding="utf-8"))
    inverse = {index: phone for phone, index in vocab.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoFeatureExtractor.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCTC.from_pretrained(args.checkpoint, local_files_only=True).to(device).eval()
    asr = LocalAudioTranscriber() if args.timing == "asr" else None
    if asr is None:
        align_processor = AutoProcessor.from_pretrained(args.aligner)
        align_model = AutoModelForCTC.from_pretrained(args.aligner).to(device).eval()
        align_stride, align_center = frame_geometry(align_model.config)
        align_vocab = align_processor.tokenizer.get_vocab()
    lexicon = cmudict.dict()
    stride, center = frame_geometry(model.config)

    sources = {}
    counts = Counter()
    labels, scores = [], []
    review_candidates = {True: [], False: []}
    for index, row in enumerate(rows, 1):
        locator = row["annotation"]
        if locator["file"] not in sources:
            sources[locator["file"]] = json.loads(
                (args.dataset / locator["file"]).read_text(encoding="utf-8")
            )["files"]
        entry = sources[locator["file"]][locator["record_index"]]
        if entry["File-id"] != row["file_id"]:
            raise ValueError("Manifest annotation File-id mismatch")
        reference = [t for t in entry["Transcript"] if normalized(t.get("word", ""))]
        tags = ["pronunciation" in t.get("marks", ()) for t in reference]
        counts["reference_words"] += len(reference)
        counts["reference_positive"] += sum(tags)
        path = args.dataset / row["audio"]
        signal, rate = sf.read(path, dtype="float32")
        if rate != 16000 or signal.ndim != 1:
            raise ValueError("Expected S&I mono 16 kHz FLAC")
        if len(signal) > rate * 60:
            counts["clips_over_60_seconds_skipped"] += 1
            continue
        if asr is not None:
            words = asr.transcribe(path).words
            alignment = SequenceMatcher(
                None, [normalized(t["word"]) for t in reference],
                [normalized(w.word) for w in words], autojunk=False,
            )
            spans = [(block.a + k, words[block.b + k].start_sec, words[block.b + k].end_sec)
                     for block in alignment.get_matching_blocks() for k in range(block.size)]
        else:
            target, owners = [], []
            for i, token in enumerate(reference):
                letters = normalized(token["word"]).upper()
                if not letters or any(letter not in align_vocab for letter in letters):
                    continue
                if target:
                    target.append(align_vocab[align_processor.tokenizer.word_delimiter_token])
                    owners.append(None)
                target.extend(align_vocab[letter] for letter in letters)
                owners.extend([i] * len(letters))
            with torch.inference_mode():
                batch = align_processor(signal, sampling_rate=rate, return_tensors="pt").to(device)
                logits = align_model(**batch).logits[0].float().log_softmax(-1).cpu().numpy()
            spans = forced_spans(logits, target, owners, align_model.config.pad_token_id,
                                 align_stride, align_center, rate)
        with torch.inference_mode():
            encoded = processor(signal, sampling_rate=rate, return_tensors="pt").to(device)
            ids = model(**encoded).logits[0].argmax(-1).cpu().tolist()
        for i, start_sec, end_sec in spans:
            expected = lexicon.get(normalized(reference[i]["word"]), [])
            variants = [[re.sub(r"[012]", "", p) for p in seq] for seq in expected]
            variants = [seq for seq in variants if all(p in vocab for p in seq)]
            if not variants:
                continue
            start = max(0, round((start_sec * rate - center) / stride))
            end = max(start, round((end_sec * rate - center) / stride))
            phones = [inverse[k] for k, _ in groupby(ids[start:end]) if k != vocab["<blank>"]]
            if not phones:
                continue
            nearest = min(variants, key=lambda seq: Levenshtein.normalized_distance(seq, phones))
            score = Levenshtein.normalized_distance(nearest, phones)
            scores.append(score)
            labels.append(tags[i])
            if args.review_output and score >= 0.50:
                review_candidates[tags[i]].append({
                    "file_id": row["file_id"], "audio": row["audio"], "word": reference[i]["word"],
                    "start_sec": round(start_sec, 3), "end_sec": round(end_sec, 3),
                    "expected_arpabet": nearest, "decoded_arpabet": phones,
                    "phone_edit_ratio": score, "si_pronunciation_tag": tags[i],
                    "listener_judgment": None,
                })
        counts["clips_processed"] += 1
        if index % 10 == 0:
            print(f"{index}/{len(rows)} clips, {len(labels)} scored words", flush=True)

    def threshold_metrics(threshold):
        tp = sum(y and s >= threshold for y, s in zip(labels, scores, strict=True))
        fp = sum(not y and s >= threshold for y, s in zip(labels, scores, strict=True))
        fn = sum(labels) - tp
        return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / max(tp + fp, 1), "recall_on_scored_words": tp / max(tp + fn, 1),
                "recall_including_unscored": tp / max(counts["reference_positive"], 1)}

    report = {
        "checkpoint": args.checkpoint.as_posix(), "timing": args.timing,
        "timing_model": asr.model_name if asr else args.aligner,
        "seed": 42, "selected_clips": len(rows),
        "method": "Manual transcript; CTC phone edit distance with the selected timing method",
        **counts, "scored_words": len(labels), "scored_positive": sum(labels),
        "average_precision": float(average_precision_score(labels, scores)) if any(labels) else None,
        "thresholds": [threshold_metrics(t) for t in (0.25, 0.50, 0.75)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.review_output:
        rng = random.Random(42)
        sample = []
        for tag, limit in ((False, 24), (True, 12)):
            candidates = review_candidates[tag]
            sample.extend(rng.sample(candidates, min(limit, len(candidates))))
        rng.shuffle(sample)
        args.review_output.parent.mkdir(parents=True, exist_ok=True)
        args.review_output.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
