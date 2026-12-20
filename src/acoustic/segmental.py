"""Local word-level phonetic evidence from CMUdict and Wav2Vec2 IPA CTC."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby
from math import gcd, isfinite, log
from typing import Iterator, Literal, Sequence

import numpy as np

from src.asr.transcriber import WordTimestamp
from src.schemas import WordPronunciationDetail


_SAMPLE_RATE = 16_000
_PHONEME_CHECKPOINT = "facebook/wav2vec2-lv-60-espeak-cv-ft"
_MIN_ASR_CONFIDENCE = 0.80
_MIN_PHONE_POSTERIOR = 0.55
_MIN_SUBSTITUTION_POSTERIOR = 0.85
_MIN_CONTEXT_WORD_SECONDS = 0.08
_MIN_DIAGNOSTIC_WORD_SECONDS = 0.15
_CONTEXT_WINDOW_SAMPLES = 10 * _SAMPLE_RATE
_CONTEXT_OVERLAP_SAMPLES = int(1.5 * _SAMPLE_RATE)
_UNMAPPED_PHONE = "�"
_WORD_PATTERN = re.compile(r"'?[a-z]+(?:'[a-z]+)*")
_ARPABET_TO_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɚ",
    "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ", "AH0": "ə",
}
_ENGLISH_PHONES = frozenset(_ARPABET_TO_IPA.values())
_CONSONANTS = frozenset("b d dʒ ð f ɡ h j k l m n ŋ p ɹ s ʃ t tʃ θ v w z ʒ".split())
# Use broad English phone labels. The multilingual CTC model sometimes emits
# one token for several phones, or distinct tokens for length/allophony.
_CTC_EQUIVALENTS = {
    "ɑː": ("ɑ",), "iː": ("i",), "uː": ("u",), "ɔː": ("ɔ",),
    "ɫ": ("l",), "ɐ": ("ə",), "ᵻ": ("ə",), "əʊ": ("oʊ",), "ɝ": ("ɚ",),
    "əl": ("ə", "l"), "l̩": ("ə", "l"), "n̩": ("ə", "n"),
    "ɑːɹ": ("ɑ", "ɹ"), "ɔːɹ": ("ɔ", "ɹ"), "ɛɹ": ("ɛ", "ɹ"),
    "ɪɹ": ("ɪ", "ɹ"), "ʊɹ": ("ʊ", "ɹ"), "aɪɚ": ("aɪ", "ɚ"),
    "ɾ": ("ɾ",), "ʔ": ("ʔ",),
}
_ALLOPHONES = {"ɾ": frozenset(("t", "d")), "ʔ": frozenset(("t",))}


@dataclass
class PhonemeAlignmentOp:
    op: Literal["match", "substitution", "deletion", "insertion"]
    canonical: str
    spoken: str


def _phones_match(expected: str, observed: str) -> bool:
    return expected == observed or expected in _ALLOPHONES.get(observed, ())


def align_phonemes(
    canonical: Sequence[str], spoken: Sequence[str], *, allow_allophones: bool = False
) -> list[PhonemeAlignmentOp]:
    """Needleman-Wunsch / Levenshtein backtrace alignment for phoneme sequences."""
    n, m = len(canonical), len(spoken)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    def match(i: int, j: int) -> bool:
        expected, observed = canonical[i - 1], spoken[j - 1]
        return _phones_match(expected, observed) if allow_allophones else expected == observed

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if match(i, j) else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # deletion
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost, # match / substitution
            )

    ops: list[PhonemeAlignmentOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if match(i, j) else 1):
            op_type: Literal["match", "substitution"] = "match" if match(i, j) else "substitution"
            ops.append(PhonemeAlignmentOp(op=op_type, canonical=canonical[i - 1], spoken=spoken[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(PhonemeAlignmentOp(op="deletion", canonical=canonical[i - 1], spoken=""))
            i -= 1
        else:
            ops.append(PhonemeAlignmentOp(op="insertion", canonical="", spoken=spoken[j - 1]))
            j -= 1

    ops.reverse()
    return ops


@dataclass(frozen=True)
class _ObservedPhone:
    symbol: str
    peak_frame: int
    posterior: float
    from_compound_token: bool


def _usable_signal(audio: np.ndarray) -> bool:
    return (
        bool(audio.size)
        and np.isfinite(audio).all()
        and np.sqrt(np.mean(audio**2)) >= 0.001
        and np.mean(np.abs(audio) >= 0.999) <= 0.03
    )


def _dictionary_pronunciations(entries: Sequence[Sequence[str]]) -> set[tuple[str, ...]]:
    return {
        tuple(_ARPABET_TO_IPA[phone if phone == "AH0" else phone.rstrip("012")] for phone in entry)
        for entry in entries
        if entry and all(phone.rstrip("012") in _ARPABET_TO_IPA for phone in entry)
    }


def _fit_pronunciation(
    variants: set[tuple[str, ...]], spoken: tuple[str, ...]
) -> tuple[tuple[str, ...], int | None] | None:
    for expected in sorted(variants):
        if len(expected) == len(spoken) and all(
            _phones_match(target, heard) for target, heard in zip(expected, spoken)
        ):
            return expected, None

    # Require a single dictionary reading, two matching anchors and just one
    # changed consonant. Indels, vowels and variant ambiguity get no diagnosis.
    if len(variants) != 1 or len(spoken) < 3:
        return None
    expected = next(iter(variants))
    if len(expected) != len(spoken):
        return None
    changed = [index for index, (target, heard) in enumerate(zip(expected, spoken)) if target != heard]
    if len(changed) != 1:
        return None
    index = changed[0]
    if expected[index] in _CONSONANTS and spoken[index] in _CONSONANTS:
        return expected, index
    return None


class SegmentalAnalyzer:
    """Analyze high-confidence word slices with a conservative CTC decoder."""

    def __init__(
        self,
        phoneme_model: str = _PHONEME_CHECKPOINT,
        device: str = "cuda",
        *,
        include_acoustic_coverage: bool = False,
    ):
        self.phoneme_model = phoneme_model
        self.device = device
        self.include_acoustic_coverage = include_acoustic_coverage
        self._model = None
        self._feature_extractor = None
        self._blank_id = 0
        self._phones_by_id: dict[int, tuple[str, ...]] = {}
        self._ids_by_phone: dict[str, list[int]] = {}
        self._lexicon = None

    def load_model(self) -> None:
        """Load the checkpoint and use its tokenizer as a phone vocabulary."""
        if self._model is not None:
            return

        import torch
        from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoTokenizer

        target_device = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        feature_extractor = AutoFeatureExtractor.from_pretrained(self.phoneme_model)
        tokenizer = AutoTokenizer.from_pretrained(self.phoneme_model, do_phonemize=False)
        # The official checkpoint stores its weights in PyTorch format.
        use_safetensors = False if self.phoneme_model == _PHONEME_CHECKPOINT else None
        model = AutoModelForCTC.from_pretrained(
            self.phoneme_model, use_safetensors=use_safetensors
        ).to(target_device)
        model.eval()

        phones_by_id = {}
        ids_by_phone: dict[str, list[int]] = {}
        for token, token_id in tokenizer.get_vocab().items():
            phones = _CTC_EQUIVALENTS.get(token, (token,) if token in _ENGLISH_PHONES else ())
            if phones and token_id < model.config.vocab_size:
                phones_by_id[token_id] = phones
                if len(phones) == 1:
                    ids_by_phone.setdefault(phones[0], []).append(token_id)

        self._blank_id = model.config.pad_token_id
        if self.include_acoustic_coverage:
            # Wav2Vec2 timestamps use the midpoint of each convolutional
            # receptive field, rather than the start of the input frame.
            self._frame_stride = 1
            self._frame_center = 0.0
            for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride, strict=True):
                self._frame_center += (kernel - 1) * self._frame_stride / 2
                self._frame_stride *= stride
        self._phones_by_id = phones_by_id
        self._ids_by_phone = ids_by_phone
        self._feature_extractor = feature_extractor
        self.device = target_device
        self._model = model

    def _infer_posteriors(self, audio: np.ndarray) -> np.ndarray:
        import torch

        self.load_model()
        inputs = self._feature_extractor(audio, sampling_rate=_SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            logits = self._model(**inputs.to(self.device)).logits[0]
            return logits.float().softmax(dim=-1).cpu().numpy()

    def _decode_phones(self, posteriors: np.ndarray) -> Iterator[_ObservedPhone]:
        best_ids = posteriors.argmax(axis=-1)
        for token_id, frames in groupby(range(len(best_ids)), key=best_ids.__getitem__):
            if token_id == self._blank_id:
                continue
            symbols = self._phones_by_id.get(token_id, (_UNMAPPED_PHONE,))
            peak_frame = max(frames, key=lambda frame: posteriors[frame, token_id])
            posterior = float(posteriors[peak_frame, token_id])
            for symbol in symbols:
                yield _ObservedPhone(symbol, peak_frame, posterior, len(symbols) > 1)

    def _decode(self, audio: np.ndarray) -> tuple[list[_ObservedPhone], np.ndarray]:
        posteriors = self._infer_posteriors(audio)
        phones = list(self._decode_phones(posteriors))
        if any(phone.symbol == _UNMAPPED_PHONE for phone in phones):
            return [], posteriors
        return phones, posteriors

    @staticmethod
    def _reliable(phones: list[_ObservedPhone]) -> bool:
        return bool(phones) and all(phone.posterior >= _MIN_PHONE_POSTERIOR for phone in phones)

    def _analyze_slice(
        self, clip: np.ndarray, word: WordTimestamp, variants: set[tuple[str, ...]]
    ) -> WordPronunciationDetail | None:
        phones, posteriors = self._decode(clip)
        if not self._reliable(phones):
            return None
        spoken = tuple(phone.symbol for phone in phones)
        fit = _fit_pronunciation(variants, spoken)
        if fit is None:
            return None
        expected, changed = fit
        target_posteriors = [phone.posterior for phone in phones]
        detail = None
        if changed is not None:
            heard = phones[changed]
            expected_ids = self._ids_by_phone.get(expected[changed])
            if heard.from_compound_token or heard.posterior < _MIN_SUBSTITUTION_POSTERIOR or not expected_ids:
                return None

            # Reject substitutions sensitive to small changes to the ASR crop.
            trim = round(0.015 * _SAMPLE_RATE)
            check, _ = self._decode(clip[trim:-trim])
            if (
                not self._reliable(check)
                or tuple(phone.symbol for phone in check) != spoken
                or check[changed].from_compound_token
                or check[changed].posterior < _MIN_SUBSTITUTION_POSTERIOR
            ):
                return None

            target_posteriors[changed] = float(posteriors[heard.peak_frame, expected_ids].sum())
            detail = f"Tentative phone substitution /{expected[changed]}/ → /{heard.symbol}/"

        # Contract-compatible GOP proxy: mean log posterior at decoded CTC
        # peaks, using the expected token mass for a tentative substitution.
        gop = sum(log(max(p, 1e-8)) for p in target_posteriors) / len(target_posteriors)
        return WordPronunciationDetail(
            word=word.word,
            start_sec=word.start_sec,
            end_sec=word.end_sec,
            asr_confidence=word.confidence,
            canonical_ipa=" ".join(expected),
            spoken_ipa=" ".join(spoken),
            gop_score=round(gop, 4),
            error_type="substitution" if detail else "none",
            severity="low" if detail else "none",
            error_detail=detail,
        )

    def _analyze_context(
        self,
        word: WordTimestamp,
        variants: set[tuple[str, ...]],
        phones: list[_ObservedPhone],
        posteriors: np.ndarray,
    ) -> WordPronunciationDetail | None:
        if not any(phone.symbol != _UNMAPPED_PHONE for phone in phones):
            return None

        spoken = tuple(phone.symbol for phone in phones)
        best_ratio = float("inf")
        for variant in sorted(variants):
            alignment = align_phonemes(variant, spoken, allow_allophones=True)
            ratio = sum(op.op != "match" for op in alignment) / max(len(variant), len(spoken))
            if ratio < best_ratio:
                expected, best_alignment, best_ratio = variant, alignment, ratio

        # Score expected phone support at aligned CTC peaks. A target
        # without a peak contributes the same floor as zero posterior mass.
        observed = iter(phones)
        target_posteriors = []
        for op in best_alignment:
            if op.op == "deletion":
                target_posteriors.append(0.0)
                continue
            phone = next(observed)
            if op.op == "match":
                target_posteriors.append(phone.posterior)
            elif op.op == "substitution":
                ids = self._ids_by_phone.get(op.canonical, [])
                target_posteriors.append(float(posteriors[phone.peak_frame, ids].sum()))
        gop = sum(log(max(p, 1e-8)) for p in target_posteriors) / len(target_posteriors)
        return WordPronunciationDetail(
            word=word.word,
            start_sec=word.start_sec,
            end_sec=word.end_sec,
            asr_confidence=word.confidence,
            canonical_ipa=" ".join(expected),
            spoken_ipa=" ".join(spoken),
            gop_score=round(gop, 4),
            phone_edit_ratio=round(best_ratio, 4),
        )

    def analyze_words(self, audio_path: str, words: list[WordTimestamp]) -> list[WordPronunciationDetail]:
        """Collect strict diagnoses and optionally score contextual phone agreement."""
        if not words:
            return []

        import soundfile as sf

        audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if mono.size == 0:
            return []
        if sample_rate != _SAMPLE_RATE:
            from scipy.signal import resample_poly

            common_factor = gcd(sample_rate, _SAMPLE_RATE)
            mono = resample_poly(mono, _SAMPLE_RATE // common_factor, sample_rate // common_factor)

        if self._lexicon is None:
            import cmudict

            self._lexicon = cmudict.dict()

        duration = len(mono) / _SAMPLE_RATE
        details: list[WordPronunciationDetail] = []
        minimum_duration = (
            _MIN_CONTEXT_WORD_SECONDS if self.include_acoustic_coverage else _MIN_DIAGNOSTIC_WORD_SECONDS
        )
        context_block = -1
        for index, word in enumerate(words):
            start, end = word.start_sec, word.end_sec
            if not all(isfinite(value) for value in (start, end, word.confidence)):
                continue
            if not (_MIN_ASR_CONFIDENCE <= word.confidence <= 1.0 and 0.0 <= start < end <= duration + 0.02):
                continue
            end = min(end, duration)
            if not minimum_duration <= end - start <= 2.0:
                continue
            if index > 0 and start < words[index - 1].end_sec - 0.02:
                continue
            if index + 1 < len(words) and end > words[index + 1].start_sec + 0.02:
                continue

            key = word.word.lower().replace("’", "'").strip(" \".,!?;:()[]“”")
            if _WORD_PATTERN.fullmatch(key) is None:
                continue
            variants = _dictionary_pronunciations(self._lexicon.get(key, ()))
            if not variants:
                continue

            start_sample, end_sample = round(start * _SAMPLE_RATE), round(end * _SAMPLE_RATE)
            clip = mono[start_sample:end_sample]
            if not _usable_signal(clip):
                continue
            bounded_word = WordTimestamp(word.word, start, end, word.confidence)
            detail = None
            if end - start >= _MIN_DIAGNOSTIC_WORD_SECONDS:
                detail = self._analyze_slice(clip, bounded_word, variants)

            if self.include_acoustic_coverage:
                block = (start_sample + end_sample) // (2 * _CONTEXT_WINDOW_SAMPLES)
                if block != context_block:
                    context_block = block
                    context_start = max(0, block * _CONTEXT_WINDOW_SAMPLES - _CONTEXT_OVERLAP_SAMPLES)
                    context_end = (block + 1) * _CONTEXT_WINDOW_SAMPLES + _CONTEXT_OVERLAP_SAMPLES
                    context_audio = mono[context_start:context_end]
                    if np.isfinite(context_audio).all():
                        context_posteriors = self._infer_posteriors(context_audio)
                        context_phones = [
                            (context_start + self._frame_center + phone.peak_frame * self._frame_stride, phone)
                            for phone in self._decode_phones(context_posteriors)
                            if phone.posterior >= _MIN_PHONE_POSTERIOR
                        ]
                    else:
                        context_phones = []
                word_phones = [phone for sample, phone in context_phones if start_sample <= sample < end_sample]
                if word_phones:
                    context = self._analyze_context(bounded_word, variants, word_phones, context_posteriors)
                    if detail is None:
                        detail = context
                    elif context is not None:
                        detail.phone_edit_ratio = context.phone_edit_ratio
            if detail is not None:
                details.append(detail)

        return details
