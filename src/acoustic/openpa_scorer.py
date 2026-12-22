"""Stage 5 — Alignment-free multi-aspect pronunciation scorer powered by OpenPA (fuann/openpa).

Wraps WhisperForPronunciationAssessment (openai/whisper-medium + LoRA) to produce:
- Word-level scores: accuracy, total (0-10 scale)
- Utterance-level scores: accuracy, fluency, prosodic, total (0-10 scale)
- Pause-aware chunking for free-speech recordings longer than 30 seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import gcd
from pathlib import Path
import re
import string
import sys
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.asr.transcriber import WordTimestamp


SAMPLE_RATE = 16_000
DEFAULT_OPENPA_REPO = "fuann/openpa"
DEFAULT_LOCAL_DIR = Path(__file__).resolve().parents[2] / "checkpoints" / "openpa"
SCORE_TOKEN = "<score>"
UTTERANCE_LABELS = ("accuracy", "fluency", "prosodic", "total")
CEFR_LEVELS = ("C1", "B2", "B1", "A2")


def map_openpa_to_cefr(
    total_score: float,
    minimum_total_scores: Sequence[float] = (8.5, 7.0, 5.5, 0.0),
) -> str:
    """Map an OpenPA 0-10 total score to an experimental CEFR reference band."""
    for level, minimum in zip(CEFR_LEVELS, minimum_total_scores, strict=True):
        if total_score >= minimum:
            return level
    return CEFR_LEVELS[-1]


@dataclass(frozen=True)
class OpenPAWordScore:
    word: str
    accuracy: float
    total: float


@dataclass(frozen=True)
class OpenPAUtteranceScore:
    accuracy: float
    fluency: float
    prosodic: float
    total: float


@dataclass(frozen=True)
class OpenPAResult:
    transcript: str
    utterance: OpenPAUtteranceScore
    words: list[OpenPAWordScore] = field(default_factory=list)
    chunks_scored: int = 1
    duration_sec: float = 0.0


def normalize_openpa_transcript(text: str) -> str:
    """Normalize text identically to OpenPA's training/inference convention."""
    from num2words import num2words

    punctuation = string.punctuation.replace("'", "")
    cleaned = str(text).translate(str.maketrans("", "", punctuation)).lower()
    compact = cleaned.replace(" ", "")
    if compact.isdigit():
        cleaned = " ".join(num2words(int(ch)) for ch in compact)
    else:
        cleaned = " ".join(
            num2words(int(tok)) if tok.isdigit() else tok
            for tok in cleaned.split()
        )
    return re.sub(r"\s+", " ", cleaned).strip()


def split_words_into_chunks(
    words: Sequence[WordTimestamp],
    total_duration_sec: float,
    max_chunk_sec: float = 28.0,
    pause_threshold_sec: float = 0.25,
) -> list[tuple[float, float, str]]:
    """Split a long recording into <= max_chunk_sec chunks at pause/word boundaries."""
    if not words:
        return []
    if total_duration_sec <= max_chunk_sec:
        text = " ".join(w.word.strip() for w in words if w.word.strip())
        return [(0.0, total_duration_sec, text)] if text else []

    chunks: list[tuple[float, float, str]] = []
    start_idx = 0
    n = len(words)
    while start_idx < n:
        chunk_start = max(0.0, words[start_idx].start_sec - 0.05)
        end_idx = start_idx
        last_pause_split = None
        while end_idx < n:
            cand_end = min(total_duration_sec, words[end_idx].end_sec + 0.05)
            if cand_end - chunk_start > max_chunk_sec and end_idx > start_idx:
                break
            if end_idx + 1 < n and (words[end_idx + 1].start_sec - words[end_idx].end_sec) >= pause_threshold_sec:
                last_pause_split = end_idx + 1
            end_idx += 1

        # Prefer splitting at a natural pause if we had to cut before the end and a pause exists in the second half.
        if end_idx < n and last_pause_split is not None and last_pause_split > start_idx:
            if (words[last_pause_split - 1].end_sec - chunk_start) >= max_chunk_sec * 0.45:
                end_idx = last_pause_split

        slice_words = words[start_idx:end_idx]
        chunk_end = min(total_duration_sec, slice_words[-1].end_sec + 0.05)
        text = " ".join(w.word.strip() for w in slice_words if w.word.strip())
        if text and chunk_end > chunk_start:
            chunks.append((chunk_start, chunk_end, text))
        start_idx = end_idx
    return chunks


class OpenPAScorer:
    """Lazy-loading OpenPA multi-aspect scorer (Whisper-medium + LoRA)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cuda",
        max_chunk_sec: float = 28.0,
    ):
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_LOCAL_DIR
        self.device_pref = device
        self.max_chunk_sec = max_chunk_sec
        self._model = None
        self._processor = None
        self._score_token_id: int = -1
        self._apa_config: dict = {}
        self.device = "cpu"

    def _resolve_model_dir(self) -> Path:
        if self.model_path.is_dir() and (self.model_path / "apa_config.json").is_file():
            return self.model_path.resolve()
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(repo_id=DEFAULT_OPENPA_REPO, local_dir=str(self.model_path))
        return Path(downloaded).resolve()

    def load_model(self) -> None:
        if self._model is not None:
            return

        import torch
        from peft import PeftConfig, PeftModel
        from transformers import (
            WhisperConfig,
            WhisperFeatureExtractor,
            WhisperProcessor,
            WhisperTokenizerFast,
        )

        model_dir = self._resolve_model_dir()
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from modeling_whisper_apa import (  # type: ignore[import-not-found]
            WhisperForPronunciationAssessment,
            initialize_score_token_weights,
        )

        target_device = torch.device(
            "cuda" if (self.device_pref == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        apa_config = json.loads((model_dir / "apa_config.json").read_text(encoding="utf-8"))
        try:
            processor = WhisperProcessor.from_pretrained(model_dir)
        except AttributeError:
            # transformers 4.x expects dict for extra_special_tokens while 5.x saves a list.
            fe = WhisperFeatureExtractor.from_pretrained(model_dir)
            tok = WhisperTokenizerFast.from_pretrained(model_dir, extra_special_tokens={})
            if tok.convert_tokens_to_ids(SCORE_TOKEN) == tok.unk_token_id:
                tok.add_special_tokens({"additional_special_tokens": [SCORE_TOKEN]})
            processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)

        score_token_id = processor.tokenizer.convert_tokens_to_ids(SCORE_TOKEN)
        if score_token_id == processor.tokenizer.unk_token_id:
            raise RuntimeError(f"OpenPA tokenizer does not contain {SCORE_TOKEN}")

        peft_config = PeftConfig.from_pretrained(model_dir)
        config = WhisperConfig.from_pretrained(peft_config.base_model_name_or_path)
        config.num_word_scores = len(apa_config["word_label_names"])
        config.word_label_names = list(apa_config["word_label_names"])
        config.word_representation = apa_config.get("word_representation", "score-token")
        config.binary_word_label_indices = apa_config.get("binary_word_label_indices", [])
        config.num_utterance_scores = len(UTTERANCE_LABELS)
        config.utterance_label_names = list(UTTERANCE_LABELS)
        config.utterance_context_layer = apa_config.get("utterance_context_layer", False)
        config.utterance_pooling = apa_config.get("utterance_pooling", "mean")
        config.handcrafted_features = apa_config.get("handcrafted_features", False)
        config.utterance_representation_dropout = apa_config.get("utterance_representation_dropout", 0.0)
        config.num_fluency_features = len(apa_config.get("fluency_feature_names", []))
        config.num_prosodic_features = len(apa_config.get("prosodic_feature_names", []))
        config.score_token_id = score_token_id

        dtype = torch.float16 if target_device.type == "cuda" else torch.float32
        base_model = WhisperForPronunciationAssessment.from_pretrained(
            peft_config.base_model_name_or_path,
            config=config,
            dtype=dtype,
        )
        base_model.resize_token_embeddings(len(processor.tokenizer))
        initialize_score_token_weights(base_model, score_token_id)
        model = PeftModel.from_pretrained(base_model, model_dir)
        self._model = model.to(target_device).eval()
        self._processor = processor
        self._score_token_id = score_token_id
        self._apa_config = apa_config
        self.device = str(target_device)

    def _build_decoder_inputs(self, words: Sequence[str]):
        import torch

        tokenizer = self._processor.tokenizer
        labels = list(tokenizer.prefix_tokens)
        start_token_id = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if labels and labels[0] == start_token_id:
            labels = labels[1:]
        for idx, word in enumerate(words):
            piece = word if idx == 0 else " " + word
            piece_ids = tokenizer(piece, add_special_tokens=False).input_ids
            if not piece_ids:
                continue
            labels.extend(piece_ids)
            labels.append(self._score_token_id)
        labels.append(tokenizer.eos_token_id)

        device = torch.device(self.device)
        decoder_ids = torch.tensor([[start_token_id] + labels[:-1]], dtype=torch.long, device=device)
        score_positions = decoder_ids.eq(self._score_token_id).nonzero()[:, 1]
        n_scored = int(score_positions.numel())
        return (
            decoder_ids,
            torch.ones_like(decoder_ids),
            score_positions.unsqueeze(0),
            torch.ones((1, n_scored), dtype=torch.bool, device=device),
        )

    def score_array(self, waveform_16k: np.ndarray, transcript: str) -> OpenPAResult:
        """Score a single <= 30s 16 kHz mono waveform with a provided transcript."""
        import torch

        self.load_model()
        norm_text = normalize_openpa_transcript(transcript)
        words = norm_text.split()
        if not words:
            raise ValueError("Transcript is empty after OpenPA normalization.")

        # Truncate softly to 30s if called directly on a slightly longer clip.
        max_samples = 30 * SAMPLE_RATE
        audio = np.ascontiguousarray(waveform_16k[:max_samples], dtype=np.float32)
        duration = len(audio) / SAMPLE_RATE

        acoustic = self._processor.feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        decoder_ids, decoder_mask, score_positions, word_mask = self._build_decoder_inputs(words)
        max_pos = self._model.config.max_target_positions
        if decoder_ids.size(1) > max_pos:
            # Trim words proportionally to stay within Whisper decoder max length (448 tokens).
            keep = max(1, int(len(words) * (max_pos - 16) / decoder_ids.size(1)))
            words = words[:keep]
            norm_text = " ".join(words)
            decoder_ids, decoder_mask, score_positions, word_mask = self._build_decoder_inputs(words)

        device = torch.device(self.device)
        model_dtype = next(self._model.parameters()).dtype
        with torch.inference_mode():
            outputs = self._model(
                input_features=acoustic.input_features.to(device=device, dtype=model_dtype),
                attention_mask=acoustic.attention_mask.to(device),
                decoder_input_ids=decoder_ids,
                decoder_attention_mask=decoder_mask,
                score_positions=score_positions,
                word_label_mask=word_mask,
                return_dict=True,
            )

        w_scores = np.clip(outputs.word_logits[0].float().cpu().numpy(), 0.0, 10.0)
        u_scores = np.clip(outputs.utterance_logits[0].float().cpu().numpy(), 0.0, 10.0)
        word_names = self._apa_config["word_label_names"]
        acc_i = word_names.index("accuracy") if "accuracy" in word_names else 0
        tot_i = word_names.index("total") if "total" in word_names else min(1, w_scores.shape[-1] - 1)

        word_items = [
            OpenPAWordScore(
                word=w,
                accuracy=round(float(row[acc_i]), 4),
                total=round(float(row[tot_i]), 4),
            )
            for w, row in zip(words, w_scores)
        ]
        utt = OpenPAUtteranceScore(
            accuracy=round(float(u_scores[0]), 4),
            fluency=round(float(u_scores[1]), 4),
            prosodic=round(float(u_scores[2]), 4),
            total=round(float(u_scores[3]), 4),
        )
        return OpenPAResult(
            transcript=norm_text,
            utterance=utt,
            words=word_items,
            chunks_scored=1,
            duration_sec=round(duration, 3),
        )

    def score_file(
        self,
        audio_path: str | Path,
        transcript: str,
        words: Sequence[WordTimestamp] | None = None,
    ) -> OpenPAResult:
        """Score an audio file of arbitrary length via pause-aware chunking (<= 28s)."""
        samples, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
        if rate != SAMPLE_RATE:
            g = gcd(rate, SAMPLE_RATE)
            mono = resample_poly(mono, SAMPLE_RATE // g, rate // g).astype(np.float32)

        duration = len(mono) / SAMPLE_RATE
        if duration <= 30.0 or not words:
            return self.score_array(mono, transcript)

        chunks = split_words_into_chunks(words, duration, max_chunk_sec=self.max_chunk_sec)
        if not chunks:
            return self.score_array(mono, transcript)

        chunk_results: list[tuple[float, OpenPAResult]] = []
        all_words: list[OpenPAWordScore] = []
        for start_s, end_s, chunk_text in chunks:
            s_idx = max(0, round(start_s * SAMPLE_RATE))
            e_idx = min(len(mono), round(end_s * SAMPLE_RATE))
            if e_idx <= s_idx:
                continue
            try:
                res = self.score_array(mono[s_idx:e_idx], chunk_text)
            except ValueError:
                continue
            weight = max(end_s - start_s, 0.1)
            chunk_results.append((weight, res))
            all_words.extend(res.words)

        if not chunk_results:
            return self.score_array(mono, transcript)

        total_w = sum(w for w, _ in chunk_results)
        agg = OpenPAUtteranceScore(
            accuracy=round(sum(w * r.utterance.accuracy for w, r in chunk_results) / total_w, 4),
            fluency=round(sum(w * r.utterance.fluency for w, r in chunk_results) / total_w, 4),
            prosodic=round(sum(w * r.utterance.prosodic for w, r in chunk_results) / total_w, 4),
            total=round(sum(w * r.utterance.total for w, r in chunk_results) / total_w, 4),
        )
        return OpenPAResult(
            transcript=" ".join(r.transcript for _, r in chunk_results),
            utterance=agg,
            words=all_words,
            chunks_scored=len(chunk_results),
            duration_sec=round(duration, 3),
        )
