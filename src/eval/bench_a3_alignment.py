"""T1 (A3) Benchmark: Compare 3 word-boundary alignment strategies on the 3 demo clips.

Strategies compared on KoelLabs/xlsr-english-01:
  - Baseline: Current Whisper [start_sec, end_sec] context slice
  - Method 1: Utterance-level Viterbi CTC Forced Alignment (phone -> word boundaries)
  - Method 2: Padded Whisper window + adjacent edge-phone trimming
  - Method 3: Boundary-error ignore (ignore initial insertion / final deletion at boundary)

Acceptance criteria from llm-examiner-strategy.md §4:
  1. Final-consonant-drop rate among flagged/demo words drops from 15/20 (75%) to < 5/20 (< 25%)
  2. True /ʌ/ -> /ɑ/ errors on 'rush' and 'rushed' (hjk) are preserved
"""

from __future__ import annotations

from collections import defaultdict
from math import gcd
from pathlib import Path
import re
import zipfile

import cmudict
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from src.acoustic.segmental import (
    SegmentalAnalyzer,
    _CONSONANTS,
    _ENGLISH_PHONES,
    _VOWELS,
    _dictionary_pronunciations,
    align_phonemes,
    is_function_word,
)
from src.asr.transcriber import LocalAudioTranscriber


DEMO_DIR = Path(__file__).resolve().parents[2] / "demo_bundle" / "audio"
SAMPLE_RATE = 16_000
SCHWA_EQUIV = frozenset({("ə", "ʌ"), ("ʌ", "ə"), ("ə", "ɪ"), ("ɪ", "ə"), ("ɚ", "ə"), ("ə", "ɚ")})


def _load_16k(path: Path) -> np.ndarray:
    samples, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(sr, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return mono


def _ctc_phone_forced_align(
    logp: np.ndarray,
    word_canonical_phones: list[tuple[str, ...]],
    ids_by_phone: dict[str, list[int]],
    blank_id: int,
) -> list[tuple[int, int] | None]:
    """Viterbi CTC forced alignment of canonical phones against KoelLabs frame log-posteriors."""
    flat_phones: list[str] = []
    word_spans: list[tuple[int, int] | None] = []
    for phones in word_canonical_phones:
        valid = [p for p in phones if ids_by_phone.get(p)]
        if not valid:
            word_spans.append(None)
            continue
        start_i = len(flat_phones)
        flat_phones.extend(valid)
        word_spans.append((start_i, len(flat_phones)))

    T, _ = logp.shape
    L = len(flat_phones)
    if L == 0 or T < L:
        return [None] * len(word_canonical_phones)

    # Precompute frame emission score for each target phone (logsumexp across its allophone token IDs)
    phone_scores = np.empty((T, L), dtype=np.float32)
    for i, ph in enumerate(flat_phones):
        ids = ids_by_phone[ph]
        if len(ids) == 1:
            phone_scores[:, i] = logp[:, ids[0]]
        else:
            sub = logp[:, ids]
            m = sub.max(axis=1, keepdims=True)
            phone_scores[:, i] = (m[:, 0] + np.log(np.exp(sub - m).sum(axis=1)))

    blank_scores = logp[:, blank_id]
    S = 2 * L + 1
    neg_inf = -1e18
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)
    dp[0, 0] = blank_scores[0]
    dp[0, 1] = phone_scores[0, 0]

    for t in range(1, T):
        prev = dp[t - 1]
        # Vectorized Viterbi step over S states
        cur_best = prev.copy()
        cur_bp = np.arange(S, dtype=np.int32)

        # Transition from s - 1
        cand1 = prev[:-1]
        mask1 = cand1 > cur_best[1:]
        cur_best[1:][mask1] = cand1[mask1]
        cur_bp[1:][mask1] = np.arange(S - 1, dtype=np.int32)[mask1]

        # Skip-blank transition from s - 2 (only odd states where phone[k] != phone[k-1])
        for s in range(3, S, 2):
            k = s // 2
            if flat_phones[k] != flat_phones[k - 1] and prev[s - 2] > cur_best[s]:
                cur_best[s] = prev[s - 2]
                cur_bp[s] = s - 2

        emit = np.empty(S, dtype=np.float64)
        emit[0::2] = blank_scores[t]
        emit[1::2] = phone_scores[t]
        dp[t] = cur_best + emit
        bp[t] = cur_bp

    end_state = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.zeros(T, dtype=np.int32)
    cur = end_state
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    phone_frames: dict[int, list[int]] = defaultdict(list)
    for t, s in enumerate(path):
        if s % 2 == 1:
            phone_frames[s // 2].append(t)

    out: list[tuple[int, int] | None] = []
    for span in word_spans:
        if span is None:
            out.append(None)
            continue
        frames = [f for pi in range(span[0], span[1]) for f in phone_frames.get(pi, ())]
        if not frames:
            out.append(None)
            continue
        out.append((min(frames), max(frames) + 1))
    return out


def _eval_alignment(canonical: tuple[str, ...], spoken: tuple[str, ...], ignore_boundary: bool = False) -> dict:
    if not canonical or not spoken:
        return {"edit_ratio": 1.0, "missing_final": True, "leading_bleed": False, "ops": []}
    ops = align_phonemes(canonical, spoken, allow_allophones=True)
    # Ignore schwa/strut symbol noise
    eff_ops = []
    for op in ops:
        if op.op == "substitution" and (op.canonical, op.spoken) in SCHWA_EQUIV:
            eff_ops.append("match")
        else:
            eff_ops.append(op.op)

    missing_final = (ops[-1].op == "deletion")
    leading_bleed = (ops[0].op == "insertion")

    if ignore_boundary:
        filtered = []
        for idx, (op, eop) in enumerate(zip(ops, eff_ops)):
            if idx == 0 and op.op == "insertion":
                continue
            if idx == len(ops) - 1 and op.op == "deletion":
                continue
            filtered.append(eop)
        edits = sum(x != "match" for x in filtered)
        denom = max(len(filtered), 1)
    else:
        edits = sum(x != "match" for x in eff_ops)
        denom = max(len(canonical), len(spoken))

    return {
        "edit_ratio": round(edits / denom, 4),
        "missing_final": missing_final,
        "leading_bleed": leading_bleed,
        "ops": ops,
    }


def run_benchmark() -> None:
    transcriber = LocalAudioTranscriber(model_name="base", device="cpu", compute_type="int8")
    # Run on CPU so we do not compete for GPU VRAM with background LLM ablation
    seg = SegmentalAnalyzer(
        phoneme_model="KoelLabs/xlsr-english-01",
        device="cpu",
        include_acoustic_coverage=True,
    )
    seg.load_model()
    lex = cmudict.dict()

    stats = {m: {"flagged": 0, "missing_final": 0, "leading_bleed": 0, "rush_ok": 0, "rushed_ok": 0}
             for m in ("baseline_whisper", "method1_ctc_forced_align", "method2_pad_edge_trim", "method3_ignore_boundary")}
    sample_table = []

    for clip_name in ("suitcase_hjk.wav", "suitcase_hqtv.wav", "suitcase_pnv.wav"):
        wav = DEMO_DIR / clip_name
        mono = _load_16k(wav)
        dur = len(mono) / SAMPLE_RATE
        asr = transcriber.transcribe(wav)

        # Infer full-utterance posteriors in 20s overlapping chunks and stitch frame-accurately
        chunk_s = 20 * SAMPLE_RATE
        overlap = 2 * SAMPLE_RATE
        stride = seg._frame_stride
        center = seg._frame_center
        total_frames = max(1, int((len(mono) - center) / stride) + 1)
        post_list = []
        if len(mono) <= 35 * SAMPLE_RATE:
            full_post = seg._infer_posteriors(mono)
        else:
            # Stitch non-overlapping core frames from overlapping 20s chunks
            chunks_p = []
            pos = 0
            while pos < len(mono):
                c_start = max(0, pos - overlap)
                c_end = min(len(mono), pos + chunk_s + overlap)
                p = seg._infer_posteriors(mono[c_start:c_end])
                # Keep frames whose centers fall inside [pos, min(len(mono), pos + chunk_s))
                keep_end = min(len(mono), pos + chunk_s)
                f_idxs = [
                    fi for fi in range(p.shape[0])
                    if pos <= (c_start + center + fi * stride) < keep_end
                ]
                if f_idxs:
                    chunks_p.append(p[f_idxs])
                pos += chunk_s
            full_post = np.concatenate(chunks_p, axis=0)

        full_logp = np.log(np.clip(full_post, 1e-8, 1.0))
        decoded_events = [
            (p.peak_frame, p)
            for p in seg._decode_phones(full_post)
            if p.posterior >= 0.55
        ]
        n_frames = full_post.shape[0]
        sec_per_frame = dur / n_frames

        # Prepare word list with canonical variants
        word_items = []
        for w in asr.words:
            key = w.word.lower().replace("’", "'").strip(' ".,!?;:()[]“”')
            variants = _dictionary_pronunciations(lex.get(key, ()), include_uk_non_rhotic=True)
            primary = sorted(variants)[0] if variants else ()
            word_items.append((w, key, variants, primary))

        # Method 1: Utterance-level CTC forced alignment
        fa_spans = _ctc_phone_forced_align(
            full_logp, [item[3] for item in word_items], seg._ids_by_phone, seg._blank_id
        )

        for idx, (w, key, variants, primary) in enumerate(word_items):
            if not variants or is_function_word(key) or len(primary) < 3 or w.confidence < 0.80:
                continue

            # Pick best variant helper
            def best_eval(sp: tuple[str, ...], ignore_b: bool = False):
                best = None
                for v in sorted(variants):
                    ev = _eval_alignment(v, sp, ignore_boundary=ignore_b)
                    if best is None or ev["edit_ratio"] < best["edit_ratio"]:
                        best = {**ev, "canon": v, "spoken": sp}
                return best

            # Baseline: raw Whisper [start, end]
            f_s = max(0, int(w.start_sec / sec_per_frame))
            f_e = min(n_frames, max(f_s + 1, int(w.end_sec / sec_per_frame)))
            sp_base = tuple(p.symbol for f, p in decoded_events if f_s <= f < f_e)
            ev_base = best_eval(sp_base)

            # Method 1: CTC Forced Alignment frames (with +-1 frame tolerance)
            fa = fa_spans[idx]
            if fa is not None:
                sp_m1 = tuple(p.symbol for f, p in decoded_events if (fa[0] - 1) <= f < (fa[1] + 1))
            else:
                sp_m1 = sp_base
            ev_m1 = best_eval(sp_m1)

            # Method 2: Padded [-60ms, min(next_start, +150ms)] + trim 1 adjacent edge phone
            next_s = word_items[idx + 1][0].start_sec if idx + 1 < len(word_items) else dur
            prev_last = word_items[idx - 1][3][-1] if idx > 0 and word_items[idx - 1][3] else None
            next_first = word_items[idx + 1][3][0] if idx + 1 < len(word_items) and word_items[idx + 1][3] else None
            pad_s = max(0, int(max(0.0, w.start_sec - 0.06) / sec_per_frame))
            pad_e = min(n_frames, int(min(dur, max(w.end_sec + 0.08, min(next_s, w.end_sec + 0.18))) / sec_per_frame))
            sp_m2_list = [p.symbol for f, p in decoded_events if pad_s <= f < pad_e]
            if len(sp_m2_list) > 2 and prev_last and sp_m2_list[0] == prev_last and sp_m2_list[0] != primary[0]:
                sp_m2_list = sp_m2_list[1:]
            if len(sp_m2_list) > 2 and next_first and sp_m2_list[-1] == next_first and sp_m2_list[-1] != primary[-1]:
                sp_m2_list = sp_m2_list[:-1]
            ev_m2 = best_eval(tuple(sp_m2_list))

            # Method 3: Ignore boundary errors on Whisper slice
            ev_m3 = best_eval(sp_base, ignore_b=True)

            for m_name, ev in [
                ("baseline_whisper", ev_base),
                ("method1_ctc_forced_align", ev_m1),
                ("method2_pad_edge_trim", ev_m2),
                ("method3_ignore_boundary", ev_m3),
            ]:
                if ev["edit_ratio"] >= 0.33:
                    stats[m_name]["flagged"] += 1
                    if ev["missing_final"]:
                        stats[m_name]["missing_final"] += 1
                    if ev["leading_bleed"]:
                        stats[m_name]["leading_bleed"] += 1
                if clip_name == "suitcase_hjk.wav" and key == "rush":
                    if any(op.op == "substitution" and op.canonical == "ʌ" and op.spoken == "ɑ" for op in ev["ops"]):
                        stats[m_name]["rush_ok"] = 1
                if clip_name == "suitcase_hjk.wav" and key == "rushed":
                    if any(op.op == "substitution" and op.canonical == "ʌ" and op.spoken == "ɑ" for op in ev["ops"]):
                        stats[m_name]["rushed_ok"] = 1

            if clip_name == "suitcase_hjk.wav" and key in ("suitcase", "rushed", "rush", "wrong", "morning", "flight"):
                sample_table.append((key, round(w.start_sec, 2), " ".join(primary), " ".join(sp_base), " ".join(sp_m1), " ".join(sp_m2_list)))

    print("\n=== T1 (A3) ALIGNMENT BENCHMARK SUMMARY (3 DEMO CLIPS) ===")
    for m_name, st in stats.items():
        n = max(st["flagged"], 1)
        print(
            f"  {m_name:26s} | flagged={st['flagged']:3d} | "
            f"missing_final={st['missing_final']:2d} ({st['missing_final']/n*100:4.1f}%) | "
            f"leading_bleed={st['leading_bleed']:2d} ({st['leading_bleed']/n*100:4.1f}%) | "
            f"rush(ʌ→ɑ)={st['rush_ok']} rushed(ʌ→ɑ)={st['rushed_ok']}"
        )

    print("\n=== SAMPLE WORDS ON suitcase_hjk.wav (canon | baseline | M1_forced_align | M2_pad_trim) ===")
    for key, t, can, sb, sm1, sm2 in sample_table:
        print(f"  {key:10s} @{t:5.2f}s | /{can}/ | base=[{sb}] | M1=[{sm1}] | M2=[{sm2}]")


if __name__ == "__main__":
    run_benchmark()
