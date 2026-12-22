"""Local word-level phonetic evidence from CMUdict and Wav2Vec2 IPA CTC."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from dataclasses import dataclass
from itertools import groupby
from math import gcd, isfinite, log
from typing import Iterator, Literal, Sequence

import numpy as np

from src.asr.transcriber import WordTimestamp
from src.schemas import WordPronunciationDetail


_SAMPLE_RATE = 16_000
_PHONEME_CHECKPOINT = "KoelLabs/xlsr-english-01"
_LEGACY_ESPEAK_CHECKPOINT = "facebook/wav2vec2-lv-60-espeak-cv-ft"
_MIN_ASR_CONFIDENCE = 0.80
_MIN_PHONE_POSTERIOR = 0.55
_MIN_SUBSTITUTION_POSTERIOR = 0.78
_MIN_SUBSTITUTION_TRIM_POSTERIOR = 0.70
_MIN_DELETION_ANCHOR_POSTERIOR = 0.70
_MAX_DELETION_TARGET_POSTERIOR = 0.15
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
_VOWELS = frozenset("ɑ æ ʌ ɔ aʊ aɪ ɛ ɚ eɪ ɪ i oʊ ɔɪ ʊ u ə".split())
_CONSONANTS = frozenset("b d dʒ ð f ɡ h j k l m n ŋ p ɹ s ʃ t tʃ θ v w z ʒ".split())
_NON_ENGLISH_L2_CONSONANTS = frozenset(("x", "β", "ɣ"))
_ALL_CONSONANTS = _CONSONANTS | _NON_ENGLISH_L2_CONSONANTS
# Common unstressed English function words prone to weak forms in spontaneous speech.
FUNCTION_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "him",
    "his", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "she", "so", "than", "that", "the", "their", "them", "there", "they",
    "this", "to", "us", "was", "we", "were", "what", "which", "who", "will", "with",
    "would", "you", "your",
})
# Low-functional-load accent substitutions that rarely impair intelligibility alone.
_LOW_FL_SUBSTITUTIONS = frozenset({
    ("θ", "s"), ("θ", "t"), ("θ", "f"),
    ("ð", "d"), ("ð", "z"), ("ð", "v"),
    ("ɹ", "l"), ("l", "ɹ"),
})
# Close dialectal / unstressed vowel pairs (US cot-caught merger & schwa reduction)
# excluded from vowel substitution diagnoses and edit distance to avoid accent/symbol FPs.
_IGNORED_VOWEL_PAIRS = frozenset({
    ("ə", "ʌ"), ("ʌ", "ə"),
    ("ə", "ɪ"), ("ɪ", "ə"),
    ("ə", "ʊ"), ("ʊ", "ə"),
    ("ɚ", "ə"), ("ə", "ɚ"),
    ("ɑ", "ɔ"), ("ɔ", "ɑ"),
})
# Broad English phone normalization covering both facebook/wav2vec2-*-espeak-cv-ft
# and all 75 non-special IPA tokens of KoelLabs/xlsr-english-01 (narrow diacritics,
# nasalized/devoiced vowels, aspirated stops, UK vowels, and syllabic consonants).
_CTC_EQUIVALENTS = {
    # Espeak length / allophony tokens
    "ɑː": ("ɑ",), "iː": ("i",), "uː": ("u",), "ɔː": ("ɔ",),
    "ɫ": ("l",), "ɐ": ("ə",), "ᵻ": ("ə",), "əʊ": ("oʊ",), "ɝ": ("ɚ",),
    "əl": ("ə", "l"), "l̩": ("ə", "l"), "n̩": ("ə", "n"), "m̩": ("ə", "m"), "ŋ̍": ("ə", "ŋ"),
    "ɑːɹ": ("ɑ", "ɹ"), "ɔːɹ": ("ɔ", "ɹ"), "ɛɹ": ("ɛ", "ɹ"),
    "ɪɹ": ("ɪ", "ɹ"), "ʊɹ": ("ʊ", "ɹ"), "aɪɚ": ("aɪ", "ɚ"),
    # KoelLabs/xlsr-english-01 aspirated consonants
    "sʰ": ("s",), "θʰ": ("θ",), "kʰ": ("k",), "pʰ": ("p",),
    # KoelLabs/xlsr-english-01 nasalized / devoiced / dialectal vowels
    "ĩ": ("i",), "ĩ": ("i",), "ə̥": ("ə",), "ə̃": ("ə",),
    "oʊ̃": ("oʊ",), "aɪ̃": ("aɪ",), "ɑ̃": ("ɑ",), "ɛ̃": ("ɛ",),
    "æ̃": ("æ",), "ʊ̃": ("ʊ",),
    "a": ("a",), "e": ("e",), "o": ("o",), "ɒ": ("ɒ",), "ɜ": ("ɚ",),
    "ɨ": ("ɨ",), "ʉ": ("u",),
    # KoelLabs/xlsr-english-01 rhotics, voiced glottal, taps, glottal stop & L2 transfers
    "r": ("ɹ",), "ɦ": ("h",), "ɾ": ("ɾ",), "ɾ̃": ("ɾ̃",), "ʔ": ("ʔ",),
    "x": ("x",), "β": ("β",), "ɣ": ("ɣ",),
}
_ALLOPHONES = {
    "ɾ": frozenset(("t", "d")),
    "ɾ̃": frozenset(("n", "t", "d")),
    "ʔ": frozenset(("t",)),
    "ɒ": frozenset(("ɑ", "ɔ")),
    "a": frozenset(("ɑ", "æ", "ʌ")),
    "e": frozenset(("eɪ", "ɛ")),
    "o": frozenset(("oʊ", "ɔ")),
    "ɨ": frozenset(("ɪ", "ə")),
}


@dataclass
class PhonemeAlignmentOp:
    op: Literal["match", "substitution", "deletion", "insertion"]
    canonical: str
    spoken: str


def _phones_match(expected: str, observed: str) -> bool:
    return (
        expected == observed
        or expected in _ALLOPHONES.get(observed, ())
        or (expected, observed) in _IGNORED_VOWEL_PAIRS
    )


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


def _dictionary_pronunciations(
    entries: Sequence[Sequence[str]], *, include_uk_non_rhotic: bool = True
) -> set[tuple[str, ...]]:
    base = {
        tuple(_ARPABET_TO_IPA[phone if phone == "AH0" else phone.rstrip("012")] for phone in entry)
        for entry in entries
        if entry and all(phone.rstrip("012") in _ARPABET_TO_IPA for phone in entry)
    }
    if not include_uk_non_rhotic:
        return base

    expanded = set(base)
    for pron in base:
        # Allow British non-rhotic pronunciation where post-vocalic /ɹ/ before a consonant
        # or word boundary is omitted (e.g. "car", "work", "hard").
        if "ɹ" in pron:
            non_rhotic = tuple(
                phone
                for idx, phone in enumerate(pron)
                if not (
                    phone == "ɹ"
                    and idx > 0
                    and pron[idx - 1] in _VOWELS
                    and (idx + 1 == len(pron) or pron[idx + 1] in _CONSONANTS)
                )
            )
            if non_rhotic:
                expanded.add(non_rhotic)
    return expanded


def is_function_word(word: str) -> bool:
    """Return True if word is a common unstressed English function word."""
    return word.lower().replace("’", "'").strip(" \".,!?;:()[]“”") in FUNCTION_WORDS


def _substitution_severity(expected: str, observed: str) -> Literal["low", "medium", "high"]:
    if (expected, observed) in _LOW_FL_SUBSTITUTIONS:
        return "low"
    return "medium"


def _fit_pronunciation(
    variants: set[tuple[str, ...]], spoken: tuple[str, ...]
) -> tuple[tuple[str, ...], Literal["none", "substitution", "deletion"], int | None] | None:
    for expected in sorted(variants):
        if len(expected) == len(spoken) and all(
            _phones_match(target, heard) for target, heard in zip(expected, spoken)
        ):
            return expected, "none", None

    # Conservative single-phone consonant or high-contrast vowel substitution.
    if len(spoken) >= 3:
        for expected in sorted(variants):
            if len(expected) != len(spoken):
                continue
            changed = [
                index for index, (target, heard) in enumerate(zip(expected, spoken))
                if not _phones_match(target, heard)
            ]
            if len(changed) == 1:
                index = changed[0]
                target, heard = expected[index], spoken[index]
                same_consonant = target in _CONSONANTS and heard in _ALL_CONSONANTS
                contrastive_vowel = (
                    target in _VOWELS
                    and heard in _VOWELS
                    and (target, heard) not in _IGNORED_VOWEL_PAIRS
                )
                if same_consonant or contrastive_vowel:
                    return expected, "substitution", index

    # Controlled final-consonant deletion (high functional load across L2 learners):
    # require >= 2 matching prefix phones and a deleted final consonant (not non-rhotic /ɹ/).
    if len(spoken) >= 2:
        for expected in sorted(variants):
            if (
                len(expected) == len(spoken) + 1
                and expected[-1] in _CONSONANTS
                and expected[-1] != "ɹ"
                and all(_phones_match(target, heard) for target, heard in zip(expected[:-1], spoken))
            ):
                return expected, "deletion", len(expected) - 1

    return None


def _ctc_phone_forced_align(
    logp: np.ndarray,
    word_canonical_phones: list[tuple[str, ...]],
    ids_by_phone: dict[str, list[int]],
    blank_id: int,
) -> list[tuple[int, int] | None]:
    """Viterbi CTC forced alignment of canonical utterance phones -> (start_frame, end_frame) per word."""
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

    t_steps, _ = logp.shape
    n_phones = len(flat_phones)
    if n_phones == 0 or t_steps < n_phones:
        return [None] * len(word_canonical_phones)

    phone_scores = np.empty((t_steps, n_phones), dtype=np.float32)
    for i, ph in enumerate(flat_phones):
        ids = ids_by_phone[ph]
        if len(ids) == 1:
            phone_scores[:, i] = logp[:, ids[0]]
        else:
            sub = logp[:, ids]
            m = sub.max(axis=1, keepdims=True)
            phone_scores[:, i] = m[:, 0] + np.log(np.exp(sub - m).sum(axis=1))

    blank_scores = logp[:, blank_id]
    n_states = 2 * n_phones + 1
    dp = np.full((t_steps, n_states), -1e18, dtype=np.float64)
    bp = np.zeros((t_steps, n_states), dtype=np.int32)
    dp[0, 0] = blank_scores[0]
    dp[0, 1] = phone_scores[0, 0]

    for t in range(1, t_steps):
        prev = dp[t - 1]
        cur_best = prev.copy()
        cur_bp = np.arange(n_states, dtype=np.int32)

        cand1 = prev[:-1]
        mask1 = cand1 > cur_best[1:]
        cur_best[1:][mask1] = cand1[mask1]
        cur_bp[1:][mask1] = np.arange(n_states - 1, dtype=np.int32)[mask1]

        for s in range(3, n_states, 2):
            k = s // 2
            if flat_phones[k] != flat_phones[k - 1] and prev[s - 2] > cur_best[s]:
                cur_best[s] = prev[s - 2]
                cur_bp[s] = s - 2

        emit = np.empty(n_states, dtype=np.float64)
        emit[0::2] = blank_scores[t]
        emit[1::2] = phone_scores[t]
        dp[t] = cur_best + emit
        bp[t] = cur_bp

    end_state = n_states - 1 if dp[t_steps - 1, n_states - 1] >= dp[t_steps - 1, n_states - 2] else n_states - 2
    path = np.zeros(t_steps, dtype=np.int32)
    cur = end_state
    for t in range(t_steps - 1, -1, -1):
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


def _onset_cluster(expected: tuple[str, ...]) -> tuple[str, ...]:
    """Leading run of consonants (2 to 3 phones), or () if the word has no onset cluster."""
    run: list[str] = []
    for phone in expected[:3]:
        if phone not in _CONSONANTS:
            break
        run.append(phone)
    return tuple(run) if len(run) >= 2 else ()


def _final_cluster(expected: tuple[str, ...]) -> str | None:
    """Last two phones joined (e.g. 'ʃt') if both are consonants, else None."""
    if len(expected) >= 2 and expected[-2] in _CONSONANTS and expected[-1] in _CONSONANTS:
        return expected[-2] + expected[-1]
    return None


def _infer_pattern_key(
    expected: tuple[str, ...],
    spoken: tuple[str, ...],
    error_type: str,
    changed: int | None = None,
) -> str | None:
    if error_type == "substitution" and changed is not None:
        return f"sub:{expected[changed]}>{spoken[changed]}"
    if error_type == "deletion" and changed is not None:
        onset = _onset_cluster(expected)
        if onset and changed < len(onset):
            return f"cluster_onset:{''.join(onset)}"
        final = _final_cluster(expected)
        if final is not None:
            return f"del_final_cluster:{final}"
        return f"del_final:{expected[changed]}"
    if error_type == "multiple":
        ops = align_phonemes(expected, spoken, allow_allophones=True)
        subs = [op for op in ops if op.op == "substitution"]
        dels = [op for op in ops if op.op == "deletion"]
        if len(subs) == 1 and not dels:
            return f"sub:{subs[0].canonical}>{subs[0].spoken}"
        if subs and any(op.canonical in _VOWELS and op.spoken in _VOWELS for op in subs):
            vsub = next(op for op in subs if op.canonical in _VOWELS and op.spoken in _VOWELS)
            return f"sub:{vsub.canonical}>{vsub.spoken}"
        if dels:
            onset = _onset_cluster(expected)
            if onset and any(op.canonical in onset for op in dels):
                return f"cluster_onset:{''.join(onset)}"
            final = _final_cluster(expected)
            if final is not None:
                return f"del_final_cluster:{final}"
        return "multi_phone"
    return None


def _analyze_aligned_word(
    word: WordTimestamp,
    variants: set[tuple[str, ...]],
    phones: list[_ObservedPhone],
    posteriors: np.ndarray,
    ids_by_phone: dict[str, list[int]],
) -> WordPronunciationDetail | None:
    """Analyze CTC-forced-aligned word phones for both edit ratio and strict pattern diagnosis."""
    if not phones or not any(p.symbol != _UNMAPPED_PHONE for p in phones):
        return None
    spoken = tuple(p.symbol for p in phones)

    # Best alignment across US/UK variants
    best_ratio = float("inf")
    expected = sorted(variants)[0]
    best_alignment: list[PhonemeAlignmentOp] = []
    for variant in sorted(variants):
        alignment = align_phonemes(variant, spoken, allow_allophones=True)
        ratio = sum(op.op != "match" for op in alignment) / max(len(variant), len(spoken))
        if ratio < best_ratio:
            expected, best_alignment, best_ratio = variant, alignment, ratio

    # Compute GOP across aligned peaks
    obs_iter = iter(phones)
    target_posteriors: list[float] = []
    for op in best_alignment:
        if op.op == "deletion":
            target_posteriors.append(0.0)
            continue
        ph = next(obs_iter)
        if op.op == "match":
            target_posteriors.append(ph.posterior)
        elif op.op == "substitution":
            ids = ids_by_phone.get(op.canonical, [])
            target_posteriors.append(float(posteriors[ph.peak_frame, ids].sum()) if ids else 0.0)
    gop = sum(log(max(p, 1e-8)) for p in target_posteriors) / max(len(target_posteriors), 1)

    # Strict diagnosis on forced-aligned phones (content words >= 3 phones only)
    error_type: Literal["none", "substitution", "deletion", "insertion", "multiple"] = "none"
    severity: Literal["none", "low", "medium", "high"] = "none"
    detail: str | None = None
    pattern: str | None = None

    if not is_function_word(word.word) and len(expected) >= 3 and best_ratio > 0.0:
        fit = _fit_pronunciation(variants, spoken)
        if fit is not None:
            fit_exp, fit_type, changed = fit
            if fit_type == "substitution" and changed is not None:
                heard = phones[changed]
                exp_ids = ids_by_phone.get(fit_exp[changed], [])
                if not heard.from_compound_token and heard.posterior >= _MIN_SUBSTITUTION_POSTERIOR and exp_ids:
                    error_type = "substitution"
                    severity = _substitution_severity(fit_exp[changed], heard.symbol)
                    detail = f"Tentative phone substitution /{fit_exp[changed]}/ → /{heard.symbol}/"
                    pattern = _infer_pattern_key(fit_exp, spoken, "substitution", changed)
            elif fit_type == "deletion" and changed is not None:
                exp_ids = ids_by_phone.get(fit_exp[changed], [])
                if exp_ids and all(p.posterior >= _MIN_DELETION_ANCHOR_POSTERIOR for p in phones):
                    tail_start = phones[-1].peak_frame
                    tail_end = min(posteriors.shape[0], tail_start + 8)
                    tail_mass = float(posteriors[tail_start:tail_end, exp_ids].sum(axis=-1).max()) if tail_end > tail_start else 0.0
                    if tail_mass <= _MAX_DELETION_TARGET_POSTERIOR:
                        error_type = "deletion"
                        severity = "high"
                        detail = f"Deletion of final consonant /{fit_exp[changed]}/"
                        pattern = _infer_pattern_key(fit_exp, spoken, "deletion", changed)
        else:
            # Check clean 1-vowel-sub + final-consonant-deletion (e.g. rushed: /ɹ ʌ ʃ t/ -> [ɹ ɑ ʃ])
            subs = [op for op in best_alignment if op.op == "substitution"]
            dels = [op for op in best_alignment if op.op == "deletion"]
            ins = [op for op in best_alignment if op.op == "insertion"]
            if (
                not ins
                and len(subs) == 1
                and len(dels) == 1
                and subs[0].canonical in _VOWELS
                and subs[0].spoken in _VOWELS
                and dels[0].canonical in _CONSONANTS
                and all(p.posterior >= _MIN_PHONE_POSTERIOR for p in phones)
            ):
                error_type = "substitution"
                severity = "medium"
                detail = f"Tentative phone substitution /{subs[0].canonical}/ → /{subs[0].spoken}/ (+ weak final /{dels[0].canonical}/)"
                pattern = f"sub:{subs[0].canonical}>{subs[0].spoken}"

    return WordPronunciationDetail(
        word=word.word,
        start_sec=word.start_sec,
        end_sec=word.end_sec,
        asr_confidence=word.confidence,
        canonical_ipa=" ".join(expected),
        spoken_ipa=" ".join(spoken),
        gop_score=round(gop, 4),
        phone_edit_ratio=round(best_ratio, 4),
        error_type=error_type,
        severity=severity,
        error_detail=detail,
        error_pattern=pattern,
    )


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
        self._skip_ids: set[int] = {0}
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
        # The legacy espeak checkpoint stores weights in PyTorch .bin format.
        use_safetensors = False if self.phoneme_model == _LEGACY_ESPEAK_CHECKPOINT else None
        model = AutoModelForCTC.from_pretrained(
            self.phoneme_model, use_safetensors=use_safetensors
        ).to(target_device)
        model.eval()

        vocab_json = Path(self.phoneme_model) / "phone_vocab.json"
        skip_ids: set[int] = {model.config.pad_token_id}
        if vocab_json.is_file():
            raw_vocab: dict[str, int] = json.loads(vocab_json.read_text(encoding="utf-8"))
            for blank_key in ("<blank>", "<pad>", "<s>", "</s>", "<unk>"):
                if blank_key in raw_vocab:
                    skip_ids.add(int(raw_vocab[blank_key]))
            arpa_map = {**_ARPABET_TO_IPA, "AX": "ə"}
            vocab_items = [(arpa_map.get(tok, tok), int(tid)) for tok, tid in raw_vocab.items()]
        else:
            if "espeak" in self.phoneme_model.lower():
                tokenizer = AutoTokenizer.from_pretrained(self.phoneme_model, do_phonemize=False)
            else:
                tokenizer = AutoTokenizer.from_pretrained(self.phoneme_model)
            for attr in ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id"):
                val = getattr(tokenizer, attr, None)
                if isinstance(val, int) and val >= 0:
                    skip_ids.add(val)
            vocab_items = list(tokenizer.get_vocab().items())

        phones_by_id = {}
        ids_by_phone: dict[str, list[int]] = {}
        for token, token_id in vocab_items:
            if token_id in skip_ids or token_id >= model.config.vocab_size:
                continue
            phones = _CTC_EQUIVALENTS.get(token, (token,) if token in _ENGLISH_PHONES else ())
            if phones:
                phones_by_id[token_id] = phones
                if len(phones) == 1:
                    symbol = phones[0]
                    ids_by_phone.setdefault(symbol, []).append(token_id)
                    # Also contribute allophone token mass to each broad target phone it realizes.
                    for canonical_phone in _ALLOPHONES.get(symbol, ()):
                        ids_by_phone.setdefault(canonical_phone, []).append(token_id)

        self._blank_id = model.config.pad_token_id
        self._skip_ids = skip_ids
        if self.include_acoustic_coverage:
            # Wav2Vec2 timestamps use the midpoint of each convolutional
            # receptive field, rather than the start of the input frame.
            self._frame_stride = 1
            self._frame_center = 0.0
            for kernel, stride in zip(model.config.conv_kernel, model.config.conv_stride, strict=True):
                self._frame_center += (kernel - 1) * self._frame_stride / 2
                self._frame_stride *= stride
        self._phones_by_id = phones_by_id
        self._ids_by_phone = {k: sorted(set(v)) for k, v in ids_by_phone.items()}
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
            if token_id in self._skip_ids:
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
        self,
        clip: np.ndarray,
        word: WordTimestamp,
        variants: set[tuple[str, ...]],
        padded_clip: np.ndarray | None = None,
    ) -> WordPronunciationDetail | None:
        phones, posteriors = self._decode(clip)
        if not self._reliable(phones):
            return None
        spoken = tuple(phone.symbol for phone in phones)
        fit = _fit_pronunciation(variants, spoken)
        if fit is None:
            return None
        expected, error_type, changed = fit
        target_posteriors = [phone.posterior for phone in phones]
        detail = None
        severity: Literal["none", "low", "medium", "high"] = "none"

        if error_type == "substitution" and changed is not None:
            if is_function_word(word.word):
                return None
            heard = phones[changed]
            expected_ids = self._ids_by_phone.get(expected[changed])
            if heard.from_compound_token or heard.posterior < _MIN_SUBSTITUTION_POSTERIOR or not expected_ids:
                return None

            # Reject substitutions sensitive to small changes to the ASR crop.
            trim = round(0.015 * _SAMPLE_RATE)
            if len(clip) <= 2 * trim:
                return None
            check, _ = self._decode(clip[trim:-trim])
            if (
                not self._reliable(check)
                or tuple(phone.symbol for phone in check) != spoken
                or check[changed].from_compound_token
                or check[changed].posterior < _MIN_SUBSTITUTION_TRIM_POSTERIOR
            ):
                return None

            target_posteriors[changed] = float(posteriors[heard.peak_frame, expected_ids].sum())
            detail = f"Tentative phone substitution /{expected[changed]}/ → /{heard.symbol}/"
            severity = _substitution_severity(expected[changed], heard.symbol)

        elif error_type == "deletion" and changed is not None:
            # Skip unstressed function words for deletion diagnosis (weak forms are normal).
            if is_function_word(word.word):
                return None
            expected_ids = self._ids_by_phone.get(expected[changed])
            if not expected_ids or any(p.posterior < _MIN_DELETION_ANCHOR_POSTERIOR for p in phones):
                return None

            # Confirm the deleted final consonant has very low posterior mass in the tail frames.
            tail_start = phones[-1].peak_frame
            tail_mass = float(posteriors[tail_start:, expected_ids].sum(axis=-1).max())
            if tail_mass > _MAX_DELETION_TARGET_POSTERIOR:
                return None

            # Confirm the deleted final consonant is also absent with +80ms right padding
            # so early Whisper word-end timestamps do not trigger false final-consonant deletions.
            if padded_clip is not None and len(padded_clip) > len(clip):
                pad_phones, pad_posteriors = self._decode(padded_clip)
                if any(_phones_match(expected[changed], p.symbol) for p in pad_phones[len(phones) - 1:]):
                    return None
                pad_tail_start = min(tail_start, pad_posteriors.shape[0] - 1)
                pad_tail_mass = float(pad_posteriors[pad_tail_start:, expected_ids].sum(axis=-1).max())
                if pad_tail_mass > _MAX_DELETION_TARGET_POSTERIOR:
                    return None

            # Stability check under slight crop trim.
            trim = round(0.015 * _SAMPLE_RATE)
            if len(clip) <= 2 * trim:
                return None
            check, _ = self._decode(clip[trim:-trim])
            if not self._reliable(check) or tuple(p.symbol for p in check) != spoken:
                return None

            target_posteriors.append(tail_mass)
            detail = f"Deletion of final consonant /{expected[changed]}/"
            severity = "high"

        # Contract-compatible GOP proxy: mean log posterior at decoded CTC
        # peaks, using the expected token mass for tentative substitutions/deletions.
        gop = sum(log(max(p, 1e-8)) for p in target_posteriors) / len(target_posteriors)
        return WordPronunciationDetail(
            word=word.word,
            start_sec=word.start_sec,
            end_sec=word.end_sec,
            asr_confidence=word.confidence,
            canonical_ipa=" ".join(expected),
            spoken_ipa=" ".join(spoken),
            gop_score=round(gop, 4),
            error_type=error_type if detail else "none",
            severity=severity if detail else "none",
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

    def _infer_full_utterance_posteriors(self, mono: np.ndarray) -> np.ndarray:
        """Infer frame-level posteriors across an utterance using overlapping 20s chunks."""
        self.load_model()
        chunk_s = 20 * _SAMPLE_RATE
        overlap = 2 * _SAMPLE_RATE
        if len(mono) <= 35 * _SAMPLE_RATE:
            return self._infer_posteriors(mono)

        stride = getattr(self, "_frame_stride", 320)
        center = getattr(self, "_frame_center", 160.0)
        chunks_p: list[np.ndarray] = []
        pos = 0
        while pos < len(mono):
            c_start = max(0, pos - overlap)
            c_end = min(len(mono), pos + chunk_s + overlap)
            p = self._infer_posteriors(mono[c_start:c_end])
            keep_end = min(len(mono), pos + chunk_s)
            f_idxs = [
                fi for fi in range(p.shape[0])
                if pos <= (c_start + center + fi * stride) < keep_end
            ]
            if f_idxs:
                chunks_p.append(p[f_idxs])
            pos += chunk_s
        return np.concatenate(chunks_p, axis=0) if chunks_p else self._infer_posteriors(mono)

    def analyze_words(self, audio_path: str, words: list[WordTimestamp]) -> list[WordPronunciationDetail]:
        """Run utterance-level CTC forced alignment (A3 Method 1) for accurate word boundaries."""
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
        minimum_duration = (
            _MIN_CONTEXT_WORD_SECONDS if self.include_acoustic_coverage else _MIN_DIAGNOSTIC_WORD_SECONDS
        )

        # Prepare canonical variants for every word in the transcript so Viterbi aligns the full utterance.
        prepared = []
        for word in words:
            key = word.word.lower().replace("’", "'").strip(' ".,!?;:()[]“”')
            variants = (
                _dictionary_pronunciations(self._lexicon.get(key, ()), include_uk_non_rhotic=True)
                if _WORD_PATTERN.fullmatch(key) is not None
                else set()
            )
            primary = sorted(variants)[0] if variants else ()
            prepared.append((word, key, variants, primary))

        full_post = self._infer_full_utterance_posteriors(mono)
        full_logp = np.log(np.clip(full_post, 1e-8, 1.0))
        decoded_events = [
            (phone.peak_frame, phone)
            for phone in self._decode_phones(full_post)
            if phone.posterior >= _MIN_PHONE_POSTERIOR
        ]
        n_frames = full_post.shape[0]
        sec_per_frame = duration / max(n_frames, 1)

        fa_spans = _ctc_phone_forced_align(
            full_logp,
            [item[3] for item in prepared],
            self._ids_by_phone,
            self._blank_id,
        )

        details: list[WordPronunciationDetail] = []
        for index, (word, key, variants, primary) in enumerate(prepared):
            start, end = word.start_sec, word.end_sec
            if not all(isfinite(value) for value in (start, end, word.confidence)):
                continue
            if not (_MIN_ASR_CONFIDENCE <= word.confidence <= 1.0 and 0.0 <= start < end <= duration + 0.02):
                continue
            end = min(end, duration)
            if not minimum_duration <= end - start <= 2.5 or not variants:
                continue

            fa = fa_spans[index]
            if fa is not None:
                fa_start_f, fa_end_f = fa
                # Use forced-aligned phonetic timestamps for accurate word playback & evidence
                aligned_start = round(max(0.0, fa_start_f * sec_per_frame), 3)
                aligned_end = round(min(duration, fa_end_f * sec_per_frame), 3)
                if aligned_end <= aligned_start:
                    aligned_start, aligned_end = start, end
                word_phones = [
                    p for f, p in decoded_events if (fa_start_f - 1) <= f < (fa_end_f + 1)
                ]
            else:
                aligned_start, aligned_end = start, end
                f_s = max(0, int(start / sec_per_frame))
                f_e = min(n_frames, max(f_s + 1, int(end / sec_per_frame)))
                word_phones = [p for f, p in decoded_events if f_s <= f < f_e]

            if not word_phones:
                continue
            bounded_word = WordTimestamp(word.word, aligned_start, aligned_end, word.confidence)
            detail = _analyze_aligned_word(
                bounded_word,
                variants,
                word_phones,
                full_post,
                self._ids_by_phone,
            )
            if detail is not None:
                details.append(detail)

        return details
