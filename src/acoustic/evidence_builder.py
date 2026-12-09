"""TV1 — Orchestrates ASR + Segmental + Prosody into Contract 1 (AcousticEvidenceReport)."""

from __future__ import annotations

from pathlib import Path

from src.asr.transcriber import AudioTranscriber
from src.acoustic.prosody import ProsodyAnalyzer
from src.acoustic.segmental import SegmentalAnalyzer
from src.schemas import AcousticEvidenceReport


class AcousticEvidenceBuilder:
    """End-to-end TV1 frontend turning an audio file into AcousticEvidenceReport."""

    def __init__(
        self,
        transcriber: AudioTranscriber | None = None,
        segmental: SegmentalAnalyzer | None = None,
        prosody: ProsodyAnalyzer | None = None,
    ):
        self.transcriber = transcriber or AudioTranscriber()
        self.segmental = segmental or SegmentalAnalyzer()
        self.prosody = prosody or ProsodyAnalyzer()

    def build(self, audio_path: str | Path, sample_id: str) -> AcousticEvidenceReport:
        audio_str = str(audio_path)
        asr_res = self.transcriber.transcribe_groq(audio_str)
        word_details = self.segmental.analyze_words(audio_str, asr_res.words)
        prosody_summary = self.prosody.analyze(audio_str, asr_res.words)

        avg_gop = (
            sum(w.gop_score for w in word_details) / len(word_details)
            if word_details
            else 0.0
        )
        mispronounced_count = sum(1 for w in word_details if w.error_type != "none")
        mispronounced_rate = mispronounced_count / len(word_details) if word_details else 0.0

        return AcousticEvidenceReport(
            sample_id=sample_id,
            audio_path=audio_str,
            transcript=asr_res.transcript,
            avg_asr_confidence=asr_res.avg_confidence,
            avg_gop_score=round(avg_gop, 3),
            mispronounced_word_rate=round(mispronounced_rate, 4),
            words=word_details,
            prosody=prosody_summary,
        )
