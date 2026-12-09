"""TV1 — Segmental Pronunciation Engine (Wav2Vec2-IPA + G2P + GOP + S/D/I alignment).

Day 1–3 roadmap for TV1:
1. Implement `extract_spoken_ipa_and_gop()` with `facebook/wav2vec2-lv-60-espeak-cv-ft` on RTX 4060.
2. Convert canonical words via G2P (`g2p_en` or `phonemizer`) and align with `align_phonemes()`.
3. Classify error severity using L1-agnostic Functional Load rules in `data/rag_kb/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.asr.transcriber import WordTimestamp
from src.schemas import WordPronunciationDetail


@dataclass
class PhonemeAlignmentOp:
    op: Literal["match", "substitution", "deletion", "insertion"]
    canonical: str
    spoken: str


def align_phonemes(canonical: list[str], spoken: list[str]) -> list[PhonemeAlignmentOp]:
    """Needleman-Wunsch / Levenshtein backtrace alignment for phoneme sequences."""
    n, m = len(canonical), len(spoken)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if canonical[i - 1] == spoken[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # deletion
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost, # match / substitution
            )

    ops: list[PhonemeAlignmentOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if canonical[i - 1] == spoken[j - 1] else 1):
            op_type: Literal["match", "substitution"] = "match" if canonical[i - 1] == spoken[j - 1] else "substitution"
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


class SegmentalAnalyzer:
    """Segmental pronunciation analyzer (Wav2Vec2-IPA + GOP)."""

    def __init__(self, phoneme_model: str = "facebook/wav2vec2-lv-60-espeak-cv-ft", device: str = "cuda"):
        self.phoneme_model = phoneme_model
        self.device = device
        self._model = None
        self._processor = None

    def load_model(self) -> None:
        """Lazy-load Wav2Vec2-IPA on RTX 4060 (or CPU fallback)."""
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        target_device = self.device if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._processor = AutoProcessor.from_pretrained(self.phoneme_model)
        self._model = AutoModelForCTC.from_pretrained(self.phoneme_model).to(target_device)
        self._model.eval()
        self.device = target_device

    def analyze_words(self, audio_path: str, words: list[WordTimestamp]) -> list[WordPronunciationDetail]:
        """TODO (TV1 — Day 2–3): Extract spoken IPA & GOP per word slice and align against canonical IPA."""
        raise NotImplementedError(
            "TV1 TODO: Implement Wav2Vec2-IPA CTC logits -> GOP score + G2P canonical alignment per word."
        )
