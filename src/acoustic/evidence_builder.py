"""TV1 — Orchestrates ASR + Segmental + Prosody into Contract 1 (AcousticEvidenceReport)."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.asr.transcriber import AudioTranscriber, LocalAudioTranscriber
from src.acoustic.prosody import ProsodyAnalyzer
from src.acoustic.segmental import SegmentalAnalyzer
from src.schemas import AcousticEvidenceReport


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


def _configured_phoneme_model() -> str:
    if _CONFIG_PATH.is_file():
        cfg = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        model_id = cfg.get("acoustic", {}).get("phoneme_model")
        if model_id:
            return str(model_id)
    return "KoelLabs/xlsr-english-01"


class NoSpeechDetectedError(ValueError):
    """The local transcriber returned no text for the clip."""


class AcousticEvidenceBuilder:
    """Build acoustic evidence from audio, with an opt-in local ASR backend."""

    def __init__(
        self,
        transcriber: AudioTranscriber | LocalAudioTranscriber | None = None,
        segmental: SegmentalAnalyzer | None = None,
        prosody: ProsodyAnalyzer | None = None,
        *,
        local: bool = False,
    ):
        if local and isinstance(transcriber, AudioTranscriber):
            raise ValueError("Local mode requires a local transcriber.")
        self.transcriber = transcriber if transcriber is not None else (
            LocalAudioTranscriber() if local else AudioTranscriber()
        )
        self.local = local or isinstance(self.transcriber, LocalAudioTranscriber)
        self.segmental = segmental or SegmentalAnalyzer(
            phoneme_model=_configured_phoneme_model(),
            include_acoustic_coverage=self.local,
        )
        self.prosody = prosody or ProsodyAnalyzer()

    def build(self, audio_path: str | Path, sample_id: str) -> AcousticEvidenceReport:
        audio_str = str(audio_path)
        if self.local:
            asr_res = self.transcriber.transcribe(audio_str)
            if not asr_res.transcript.strip():
                raise NoSpeechDetectedError("No English speech was transcribed from the clip.")
        else:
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
