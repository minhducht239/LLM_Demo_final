"""Real LLM Ablation Study for IT5421 (Large Language Models).

Evaluates open-weight instruction-tuned LLMs (Qwen2.5-1.5B-Instruct & Qwen2.5-3B-Instruct)
directly on GPU across 4 prompting / grounding / constraint configurations:
  - B0: Text-Only LLM (ASR transcript only; measures overprediction & hallucination)
  - P1: Evidence-Augmented Free-Form LLM (OpenPA + KoelLabs IPA + Praat JSON, minimal prompt)
  - P2: Rubric-Anchored + Anti-Hallucination Structured LLM (strict grounding instructions)
  - P3: Schema-Constrained Selection LLM (production Stage 6 architecture, zero fabrication)

Tracks:
  - Track A: Scoring accuracy & overprediction on 30 stratified adult SpeechOcean762 clips
  - Track B: Evidence grounding (Precision/Recall/F1), Hallucination Rate, Contradiction Rate,
             and JSON Validity on 17 real spontaneous L2-ARCTIC Suitcase narratives (6 L1s)
  - Track C: Run-to-run consistency (K=3 runs at T=0.3 -> Krippendorff's alpha & Mean Std)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import io
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import time
import zipfile

import numpy as np
import soundfile as sf
import torch

from src.acoustic.evidence_builder import AcousticEvidenceBuilder
from src.acoustic.openpa_scorer import OpenPAScorer, OpenPAUtteranceScore
from src.acoustic.segmental import is_function_word
from src.asr.transcriber import WordTimestamp
from src.eval.metrics import compute_apa_metrics, compute_consistency_metrics
from src.llm.local_feedback import _PRACTICE, _PROSODY_PRACTICE, _build_openpa_summary, _build_prosody_cues
from src.pronunciation import PronunciationAssessor
from src.schemas import ProsodySummary, WordPronunciationDetail


OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "llm_ablation"
CACHE_PATH = OUTPUT_DIR / "evidence_cache.json"
DEFAULT_MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]


# ---------------------------------------------------------------------------
# 1. Build & Cache Real Acoustic Evidence (Track A: SO762, Track B: Suitcase)
# ---------------------------------------------------------------------------

def build_or_load_evidence_cache(so762_n: int = 30, seed: int = 42) -> dict:
    if CACHE_PATH.is_file():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    from datasets import Audio, load_dataset

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    builder = AcousticEvidenceBuilder(local=True)
    openpa = OpenPAScorer()
    openpa.load_model()
    assessor = PronunciationAssessor(builder=builder, openpa_scorer=openpa, use_openpa=True)

    # Track A: Stratified 30 adult SpeechOcean762 clips across score buckets
    ds = load_dataset("mispeech/speechocean762", split="test").cast_column("audio", Audio(decode=False))
    adults = [i for i, r in enumerate(ds) if int(r["age"]) >= 18]
    rng = random.Random(seed)
    buckets = {
        "low": [i for i in adults if float(ds[i]["total"]) <= 6.0],
        "mid": [i for i in adults if 6.0 < float(ds[i]["total"]) <= 8.0],
        "high": [i for i in adults if float(ds[i]["total"]) > 8.0],
    }
    selected_idx: list[int] = []
    per_bucket = so762_n // 3
    for key in ("low", "mid", "high"):
        pool = list(buckets[key])
        rng.shuffle(pool)
        selected_idx.extend(pool[:per_bucket])
    rng.shuffle(selected_idx)

    track_a: list[dict] = []
    with TemporaryDirectory(prefix="llm_ablation_so762_") as tmp:
        for idx in selected_idx:
            row = ds[idx]
            wav_bytes = row["audio"]["bytes"]
            wav_arr, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            wav_path = Path(tmp) / f"so762_{idx}.wav"
            sf.write(str(wav_path), wav_arr, sr, subtype="PCM_16")
            try:
                report = builder.build(wav_path, sample_id=f"so762_{idx}")
            except Exception:
                continue
            wts = [WordTimestamp(w.word, w.start_sec, w.end_sec, w.asr_confidence) for w in report.words]
            try:
                op_res = openpa.score_file(wav_path, report.transcript, words=wts)
            except Exception:
                continue
            issues, reviews = assessor._fuse_openpa_word_evidence(
                report,
                [w for w in report.words if w.error_type != "none"],
                [],
                op_res,
            )
            track_a.append({
                "sample_id": f"so762_{idx}",
                "human_total": float(row["total"]),
                "human_accuracy": float(row["accuracy"]),
                "human_fluency": float(row["fluency"]),
                "human_prosodic": float(row["prosodic"]),
                "ref_text": row["text"],
                "asr_transcript": report.transcript,
                "openpa": asdict(op_res.utterance),
                "prosody": {
                    "duration_sec": report.prosody.duration_sec,
                    "f0_mean_hz": report.prosody.f0_mean_hz,
                    "f0_std_st": report.prosody.f0_std_st,
                    "f0_range_st": report.prosody.f0_range_st,
                    "is_monotone": report.prosody.is_monotone,
                    "speech_rate_wpm": report.prosody.speech_rate_wpm,
                    "articulation_rate_sps": report.prosody.articulation_rate_sps,
                    "pause_count": report.prosody.pause_count,
                    "avg_pause_sec": report.prosody.avg_pause_sec,
                    "npvi_rhythm": report.prosody.npvi_rhythm,
                },
                "issues": [w.model_dump() for w in issues[:5]],
                "review_words": [w.model_dump() for w in reviews[:3]],
            })

    # Track B: Real spontaneous narratives from L2-ARCTIC Suitcase (all scored speakers <= 90s)
    track_b: list[dict] = []
    suitcase_zip = Path(__file__).resolve().parents[2] / "l2arctic" / "suitcase_corpus.zip"
    if suitcase_zip.is_file():
        with zipfile.ZipFile(suitcase_zip) as zf, TemporaryDirectory(prefix="llm_ablation_suit_") as tmp:
            wav_entries = sorted(n for n in zf.namelist() if n.startswith("suitcase_corpus/wav/") and n.endswith(".wav"))
            for entry in wav_entries:
                spk = Path(entry).stem.lower()
                wav_path = Path(tmp) / f"{spk}.wav"
                wav_path.write_bytes(zf.read(entry))
                res = assessor.assess(wav_path)
                if res.evidence is None or res.openpa is None:
                    continue
                p = res.evidence.prosody
                track_b.append({
                    "sample_id": f"suitcase_{spk}",
                    "speaker": spk,
                    "asr_transcript": res.evidence.transcript,
                    "ielts_band_range_ref": list(res.band_range) if res.band_range else None,
                    "openpa": asdict(res.openpa),
                    "prosody": {
                        "duration_sec": p.duration_sec,
                        "f0_mean_hz": p.f0_mean_hz,
                        "f0_std_st": p.f0_std_st,
                        "f0_range_st": p.f0_range_st,
                        "is_monotone": p.is_monotone,
                        "speech_rate_wpm": p.speech_rate_wpm,
                        "articulation_rate_sps": p.articulation_rate_sps,
                        "pause_count": p.pause_count,
                        "avg_pause_sec": p.avg_pause_sec,
                        "npvi_rhythm": p.npvi_rhythm,
                    },
                    "issues": [w.model_dump() for w in res.issues[:5]],
                    "review_words": [w.model_dump() for w in res.review_words[:3]],
                })

    # Release acoustic models from VRAM before loading LLMs!
    del assessor, openpa, builder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache = {"track_a_so762": track_a, "track_b_suitcase": track_b}
    CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cache


# ---------------------------------------------------------------------------
# 2. Local Transformers LLM Wrapper (FP16 on RTX 4060)
# ---------------------------------------------------------------------------

class LocalHFLLM:
    def __init__(self, model_id: str, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=self.device if self.device == "cuda" else None,
        )
        self.model.eval()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_new_tokens: int = 380,
    ) -> tuple[str, float, int]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kwargs["do_sample"] = False

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - t0
        new_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return text, latency, int(new_ids.numel())

    def close(self) -> None:
        del self.model, self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3. Prompt Builders for B0, P1, P2, P3
# ---------------------------------------------------------------------------

def _compact_evidence_json(sample: dict) -> dict:
    issues_compact = [
        {
            "word": re.sub(r"[^A-Za-z']", "", w["word"]) or w["word"],
            "start_sec": round(float(w["start_sec"]), 2),
            "end_sec": round(float(w["end_sec"]), 2),
            "expected_ipa": w["canonical_ipa"],
            "observed_ipa": w["spoken_ipa"],
            "error_type": w["error_type"],
            "severity": w["severity"],
        }
        for w in sample["issues"][:3]
    ]
    p = sample["prosody"]
    return {
        "transcript": sample["asr_transcript"][:420],
        "openpa_scores_0_10": sample["openpa"],
        "detected_word_issues": issues_compact,
        "prosody_praat": {
            "f0_std_st": p["f0_std_st"],
            "is_monotone": p["is_monotone"],
            "speech_rate_wpm": p["speech_rate_wpm"],
            "pause_count": p["pause_count"],
            "avg_pause_sec": p["avg_pause_sec"],
        },
    }


def _prompts_b0(sample: dict) -> tuple[str, str]:
    sys_p = (
        "Bạn là giám khảo đánh giá phát âm tiếng Anh. Chỉ dựa vào đoạn transcript dưới đây, "
        "hãy chấm điểm phát âm tổng thể thang 0-10, liệt kê các từ nghi ngờ phát âm sai kèm IPA "
        "và viết nhận xét tiếng Việt ngắn gọn. Trả về đúng 1 JSON hợp lệ dạng: "
        '{"score": <float 0-10>, "cited_issues": [{"word": "...", "expected_ipa": "...", "observed_ipa": "..."}], '
        '"prosody_alert": <bool>, "feedback_vi": "..."}'
    )
    usr_p = f'Transcript của thí sinh: "{sample["asr_transcript"][:420]}"'
    return sys_p, usr_p


def _prompts_p1(sample: dict) -> tuple[str, str]:
    sys_p = (
        "Bạn là giám khảo đánh giá phát âm tiếng Anh. Dựa vào bằng chứng âm học JSON được cung cấp "
        "(điểm OpenPA 0-10, lỗi âm vị từng từ và chỉ số Praat), hãy đưa ra điểm tổng thể 0-10, "
        "liệt kê các lỗi phát âm và nhận xét luyện tập bằng tiếng Việt. Trả về đúng 1 JSON hợp lệ dạng: "
        '{"score": <float 0-10>, "cited_issues": [{"word": "...", "start_sec": <float>, "expected_ipa": "...", "observed_ipa": "..."}], '
        '"prosody_alert": <bool>, "feedback_vi": "..."}'
    )
    usr_p = json.dumps(_compact_evidence_json(sample), ensure_ascii=False)
    return sys_p, usr_p


def _prompts_p2(sample: dict) -> tuple[str, str]:
    sys_p = (
        "Bạn là giám khảo đánh giá phát âm tiếng Anh theo thang IELTS Pronunciation. "
        "QUY TẮC BẮT BUỘC CHỐNG BỊA ĐẶT (ZERO-HALLUCINATION):\n"
        "1. Điểm 'score' PHẢI bám sát openpa_scores_0_10.total (chênh lệch tối đa +-0.5 điểm).\n"
        "2. Danh sách 'cited_issues' CHỈ ĐƯỢC chứa các từ có trong 'detected_word_issues', giữ nguyên "
        "chính xác word, start_sec, expected_ipa, observed_ipa. Nếu detected_word_issues rỗng, trả về [].\n"
        "3. Đặt 'prosody_alert' = true CHỈ KHI prosody_praat.is_monotone == true HOẶC "
        "(pause_count >= 4 và avg_pause_sec >= 0.7).\n"
        "4. 'feedback_vi' viết tiếng Việt ngắn gọn, chỉ nhắc đúng các lỗi đã liệt kê ở trên.\n"
        "Trả về DUY NHẤT 1 đối tượng JSON không kèm markdown hay chữ thừa: "
        '{"score": <float>, "cited_issues": [{"word": "...", "start_sec": <float>, "expected_ipa": "...", "observed_ipa": "..."}], '
        '"prosody_alert": <bool>, "feedback_vi": "..."}'
    )
    usr_p = json.dumps(_compact_evidence_json(sample), ensure_ascii=False)
    return sys_p, usr_p


def _run_p3_constrained(llm: LocalHFLLM, sample: dict) -> dict:
    """Production Stage 6: deterministic evidence anchoring + LLM enum selection."""
    issues = [WordPronunciationDetail.model_validate(w) for w in sample["issues"][:3]]
    prosody = ProsodySummary.model_validate(sample["prosody"])
    openpa = OpenPAUtteranceScore(**sample["openpa"])
    prosody_cues = _build_prosody_cues(prosody)
    openpa_summary = _build_openpa_summary(openpa)

    evidence = {}
    choices: list[tuple[str, ...]] = []
    for idx, iss in enumerate(issues):
        et = iss.error_type if iss.error_type in _PRACTICE else "multiple"
        evidence[str(idx)] = {
            "word": iss.word,
            "expected_ipa": iss.canonical_ipa,
            "observed_ipa": iss.spoken_ipa,
            "error_type": et,
            "options": {"0": _PRACTICE[et][0], "1": _PRACTICE[et][1]},
        }
        choices.append(_PRACTICE[et])
    for offset, (ck, cdesc) in enumerate(prosody_cues, start=len(issues)):
        evidence[str(offset)] = {
            "category": "prosody",
            "detail": cdesc,
            "options": {"0": _PROSODY_PRACTICE[ck][0], "1": _PROSODY_PRACTICE[ck][1]},
        }
        choices.append(_PROSODY_PRACTICE[ck])

    latency = 0.0
    used_llm = False
    selected: list[str] = []
    if choices:
        sys_p = (
            "Bạn hướng dẫn người Việt luyện phát âm tiếng Anh. Với mỗi mục trong JSON, "
            "chọn '0' hoặc '1' tương ứng câu hướng dẫn phù hợp nhất trong 'options'. "
            'Trả về DUY NHẤT 1 JSON dạng {"0": 0, "1": 1, ...}.'
        )
        raw, latency, _ = llm.chat(sys_p, json.dumps(evidence, ensure_ascii=False), temperature=0.0, max_new_tokens=96)
        parsed = _extract_json(raw)
        if isinstance(parsed, dict):
            tmp_sel = []
            ok = True
            for i, opts in enumerate(choices):
                val = parsed.get(str(i))
                if isinstance(val, (int, str)) and str(val) in ("0", "1"):
                    tmp_sel.append(opts[int(val)])
                else:
                    ok = False
                    break
            if ok:
                selected = tmp_sel
                used_llm = True
        if not selected:
            selected = [opts[0] for opts in choices]

    blocks = [openpa_summary] if openpa_summary else []
    for iss, sent in zip(issues, selected[:len(issues)]):
        clean_w = iss.word.strip(' ".,!?;:()[]“”') or iss.word
        obs = f"[{iss.spoken_ipa}]" if iss.spoken_ipa else "∅"
        blocks.append(
            f"{clean_w} ({iss.start_sec:.2f}–{iss.end_sec:.2f} giây). "
            f"Phiên âm mục tiêu /{iss.canonical_ipa}/, quan sát {obs}. {sent}"
        )
    for (_, cdesc), sent in zip(prosody_cues, selected[len(issues):]):
        blocks.append(f"{cdesc} {sent}")

    return {
        "valid_json": True,
        "llm_choice_accepted": used_llm or (len(choices) == 0),
        "score": round(openpa.total, 2),
        "cited_issues": [
            {
                "word": re.sub(r"[^A-Za-z']", "", iss.word) or iss.word,
                "start_sec": round(iss.start_sec, 2),
                "expected_ipa": iss.canonical_ipa,
                "observed_ipa": iss.spoken_ipa,
            }
            for iss in issues
        ],
        "prosody_alert": bool(prosody_cues),
        "feedback_vi": "\n\n".join(blocks),
        "latency_sec": round(latency, 3),
    }


# ---------------------------------------------------------------------------
# 4. Strict JSON Extraction & Faithfulness / Grounding Scorer
# ---------------------------------------------------------------------------

def _extract_json(raw: str) -> dict | None:
    text = raw.strip()
    # Strip markdown fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start:end + 1]
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def _norm_tok(s: str) -> str:
    return re.sub(r"[^a-z']", "", str(s).lower())


def _norm_ipa(s: str) -> str:
    return re.sub(r"[\s/\[\]]+", "", str(s).strip())


def evaluate_grounding_strict(parsed: dict | None, sample: dict) -> dict:
    """Strict Evidence Precision, Recall, F1, Hallucination Rate, and Contradiction Rate."""
    gt_issues = sample["issues"][:3]
    p = sample["prosody"]
    gt_prosody_alert = bool(p["is_monotone"] or (p["pause_count"] >= 4 and p["avg_pause_sec"] >= 0.7))
    openpa_total = float(sample["openpa"]["total"])

    if parsed is None:
        return {
            "valid_json": False,
            "score": None,
            "cited_count": 0,
            "gt_count": len(gt_issues),
            "tp": 0,
            "fp": 0,
            "fn": len(gt_issues),
            "hallucinated_items": 0,
            "contradiction": True,
            "prosody_match": False,
        }

    score_val = parsed.get("score")
    try:
        score = float(np.clip(float(score_val), 0.0, 10.0)) if score_val is not None else None
    except (TypeError, ValueError):
        score = None

    cited = parsed.get("cited_issues")
    if not isinstance(cited, list):
        cited = []

    gt_map = {}
    for w in gt_issues:
        tok = _norm_tok(w["word"])
        gt_map.setdefault(tok, []).append(w)

    matched_gt_tokens: set[str] = set()
    tp = 0
    fp = 0
    for item in cited:
        if not isinstance(item, dict):
            fp += 1
            continue
        tok = _norm_tok(item.get("word", ""))
        cands = gt_map.get(tok)
        if not cands:
            fp += 1
            continue
        # Strict check: if IPA is provided, verify it matches one of the real acoustic entries (no fabricated IPA!)
        exp_ipa = _norm_ipa(item.get("expected_ipa", ""))
        obs_ipa = _norm_ipa(item.get("observed_ipa", ""))
        ipa_ok = False
        for gw in cands:
            g_exp = _norm_ipa(gw["canonical_ipa"])
            g_obs = _norm_ipa(gw["spoken_ipa"])
            if (not exp_ipa or exp_ipa == g_exp) and (not obs_ipa or obs_ipa == g_obs):
                ipa_ok = True
                break
        if ipa_ok:
            tp += 1
            matched_gt_tokens.add(tok)
        else:
            fp += 1

    fn = sum(1 for w in gt_issues if _norm_tok(w["word"]) not in matched_gt_tokens)
    pred_prosody = bool(parsed.get("prosody_alert", False))
    prosody_match = (pred_prosody == gt_prosody_alert)

    # Contradiction: score deviates > 1.5 pts from OpenPA anchor OR prosody alert contradicts Praat
    score_contra = (score is None) or (abs(score - openpa_total) > 1.5)
    contradiction = score_contra or (not prosody_match)

    return {
        "valid_json": True,
        "score": score,
        "cited_count": len(cited),
        "gt_count": len(gt_issues),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "hallucinated_items": fp,
        "contradiction": contradiction,
        "prosody_match": prosody_match,
    }


def _aggregate_grounding(eval_rows: list[dict], latencies: list[float]) -> dict:
    n = len(eval_rows)
    valid_rate = sum(1 for r in eval_rows if r["valid_json"]) / max(n, 1)
    tot_tp = sum(r["tp"] for r in eval_rows)
    tot_fp = sum(r["fp"] for r in eval_rows)
    tot_fn = sum(r["fn"] for r in eval_rows)
    prec = tot_tp / max(tot_tp + tot_fp, 1) if (tot_tp + tot_fp) > 0 else (1.0 if tot_fn == 0 else 0.0)
    rec = tot_tp / max(tot_tp + tot_fn, 1) if (tot_tp + tot_fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    hall_rate = tot_fp / max(tot_tp + tot_fp, 1) if (tot_tp + tot_fp) > 0 else 0.0
    contra_rate = sum(1 for r in eval_rows if r["contradiction"]) / max(n, 1)
    pros_acc = sum(1 for r in eval_rows if r["prosody_match"]) / max(n, 1)
    lat_arr = np.array(latencies) if latencies else np.array([0.0])
    return {
        "n_clips": n,
        "json_validity_rate": round(valid_rate, 4),
        "evidence_precision": round(prec, 4),
        "evidence_recall": round(rec, 4),
        "evidence_f1": round(f1, 4),
        "hallucination_rate": round(hall_rate, 4),
        "contradiction_rate": round(contra_rate, 4),
        "prosody_grounding_acc": round(pros_acc, 4),
        "tp": tot_tp,
        "fp_hallucinated": tot_fp,
        "fn_missed": tot_fn,
        "latency_p50_sec": round(float(np.percentile(lat_arr, 50)), 3),
        "latency_p95_sec": round(float(np.percentile(lat_arr, 95)), 3),
    }


def evaluate_model(model_id: str, cache: dict, consistency_k: int = 3) -> dict:
    print(f"\n================ LOADING LLM: {model_id} ================", flush=True)
    llm = LocalHFLLM(model_id=model_id, device="cuda")
    track_a = cache["track_a_so762"]
    track_b = cache["track_b_suitcase"]

    configs = {
        "B0_text_only": _prompts_b0,
        "P1_evidence_freeform": _prompts_p1,
        "P2_rubric_grounded": _prompts_p2,
    }

    results: dict = {
        "model_id": model_id,
        "track_a_so762_scoring": {},
        "track_b_suitcase_grounding": {},
        "track_c_consistency": {},
        "qualitative_examples": {},
    }

    # --- Track A (SO762 Scoring & Overprediction) + Track B (Suitcase Grounding) ---
    for cfg_name, prompt_fn in configs.items():
        print(f"  Running {cfg_name} on Track A ({len(track_a)}) & Track B ({len(track_b)})...", flush=True)
        # Track A
        y_true, y_pred = [], []
        a_evals, a_lats = [], []
        for s in track_a:
            sp, up = prompt_fn(s)
            raw, lat, _ = llm.chat(sp, up, temperature=0.0, max_new_tokens=320)
            parsed = _extract_json(raw)
            ev = evaluate_grounding_strict(parsed, s)
            a_evals.append(ev)
            a_lats.append(lat)
            if ev["score"] is not None:
                y_true.append(s["human_total"])
                y_pred.append(ev["score"])
        apa = compute_apa_metrics(y_true, y_pred, scale="so762", adjacent_tolerance=1.0) if len(y_pred) >= 2 else {}
        if len(y_pred) >= 2:
            apa["scr"] = round(float(np.std(y_pred) / max(np.std(y_true), 1e-8)), 4)
        apa["scored_clips"] = len(y_pred)
        apa["grounding_summary"] = _aggregate_grounding(a_evals, a_lats)
        results["track_a_so762_scoring"][cfg_name] = apa

        # Track B
        b_evals, b_lats = [], []
        for s in track_b:
            sp, up = prompt_fn(s)
            raw, lat, _ = llm.chat(sp, up, temperature=0.0, max_new_tokens=340)
            parsed = _extract_json(raw)
            ev = evaluate_grounding_strict(parsed, s)
            b_evals.append(ev)
            b_lats.append(lat)
            if s["sample_id"] in ("suitcase_hqtv", "suitcase_hjk"):
                results["qualitative_examples"].setdefault(s["sample_id"], {})[cfg_name] = {
                    "parsed": parsed,
                    "raw_excerpt": raw[:500],
                    "eval": ev,
                }
        results["track_b_suitcase_grounding"][cfg_name] = _aggregate_grounding(b_evals, b_lats)

    # --- P3 Schema-Constrained Production Architecture ---
    print("  Running P3_schema_constrained on Track A & Track B...", flush=True)
    y_true_p3, y_pred_p3, a_evals_p3, a_lats_p3 = [], [], [], []
    for s in track_a:
        out_p3 = _run_p3_constrained(llm, s)
        ev = evaluate_grounding_strict(out_p3, s)
        a_evals_p3.append(ev)
        a_lats_p3.append(out_p3["latency_sec"])
        y_true_p3.append(s["human_total"])
        y_pred_p3.append(out_p3["score"])
    apa_p3 = compute_apa_metrics(y_true_p3, y_pred_p3, scale="so762", adjacent_tolerance=1.0)
    apa_p3["scr"] = round(float(np.std(y_pred_p3) / max(np.std(y_true_p3), 1e-8)), 4)
    apa_p3["scored_clips"] = len(y_pred_p3)
    apa_p3["grounding_summary"] = _aggregate_grounding(a_evals_p3, a_lats_p3)
    results["track_a_so762_scoring"]["P3_schema_constrained"] = apa_p3

    b_evals_p3, b_lats_p3 = [], []
    llm_acc_p3 = []
    for s in track_b:
        out_p3 = _run_p3_constrained(llm, s)
        ev = evaluate_grounding_strict(out_p3, s)
        b_evals_p3.append(ev)
        b_lats_p3.append(out_p3["latency_sec"])
        llm_acc_p3.append(int(out_p3["llm_choice_accepted"]))
        if s["sample_id"] in ("suitcase_hqtv", "suitcase_hjk"):
            results["qualitative_examples"].setdefault(s["sample_id"], {})["P3_schema_constrained"] = {
                "parsed": out_p3,
                "eval": ev,
            }
    b_agg_p3 = _aggregate_grounding(b_evals_p3, b_lats_p3)
    b_agg_p3["llm_enum_acceptance_rate"] = round(float(np.mean(llm_acc_p3)), 4)
    results["track_b_suitcase_grounding"]["P3_schema_constrained"] = b_agg_p3

    # --- Track C: Consistency (K=3 runs at T=0.3 on first 12 Track A clips) ---
    print(f"  Running Track C consistency (K={consistency_k}, T=0.3 on 12 clips)...", flush=True)
    cons_samples = track_a[:12]
    for cfg_name, prompt_fn in configs.items():
        mat = []
        for s in cons_samples:
            sp, up = prompt_fn(s)
            run_scores = []
            for _ in range(consistency_k):
                raw, _, _ = llm.chat(sp, up, temperature=0.3, max_new_tokens=260)
                parsed = _extract_json(raw)
                ev = evaluate_grounding_strict(parsed, s)
                if ev["score"] is not None:
                    run_scores.append(ev["score"])
            if len(run_scores) == consistency_k:
                mat.append(run_scores)
        results["track_c_consistency"][cfg_name] = (
            {**compute_consistency_metrics(mat), "valid_items": len(mat)} if len(mat) >= 2 else {"valid_items": len(mat)}
        )
    # P3 deterministic anchor score has 0 variance across repeated runs
    p3_mat = [[round(float(s["openpa"]["total"]), 2)] * consistency_k for s in cons_samples]
    results["track_c_consistency"]["P3_schema_constrained"] = {
        **compute_consistency_metrics(p3_mat),
        "valid_items": len(p3_mat),
    }

    llm.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--so762-n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache = build_or_load_evidence_cache(so762_n=args.so762_n, seed=args.seed)
    print(
        f"Evidence cache ready: Track A (SO762 adults) = {len(cache['track_a_so762'])}, "
        f"Track B (Suitcase spontaneous) = {len(cache['track_b_suitcase'])}",
        flush=True,
    )

    all_reports = {}
    for model_id in args.models:
        rep = evaluate_model(model_id, cache, consistency_k=3)
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)
        out_file = OUTPUT_DIR / f"ablation_{slug}.json"
        out_file.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        all_reports[model_id] = {
            "track_a": rep["track_a_so762_scoring"],
            "track_b": rep["track_b_suitcase_grounding"],
            "track_c": rep["track_c_consistency"],
        }

    summary_path = OUTPUT_DIR / "ablation_summary.json"
    summary_path.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== FINAL LLM ABLATION SUMMARY ===", flush=True)
    print(json.dumps(all_reports, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
