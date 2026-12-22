"""Cloud and local speech-to-text with word-level timestamps."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Optional


@dataclass
class WordTimestamp:
    word: str
    start_sec: float
    end_sec: float
    confidence: float = 1.0


@dataclass
class TranscriptionResult:
    transcript: str
    words: list[WordTimestamp]
    avg_confidence: float


class AudioTranscriber:
    """Wrapper over Groq `whisper-large-v3-turbo` with word timestamps."""

    def __init__(self, model_name: str = "whisper-large-v3-turbo", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

    def transcribe_groq(self, audio_path: str | Path) -> TranscriptionResult:
        """Transcribe audio via Groq Whisper API returning word-level timestamps."""
        from groq import Groq

        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to .env before calling Groq Whisper.")

        client = Groq(api_key=self.api_key)
        with open(audio_path, "rb") as audio_file:
            resp = client.audio.transcriptions.create(
                file=(Path(audio_path).name, audio_file.read()),
                model=self.model_name,
                response_format="verbose_json",
                timestamp_granularities=["word"],
                language="en",
                temperature=0.0,
            )

        raw_words = getattr(resp, "words", None) or []
        words: list[WordTimestamp] = []
        for w in raw_words:
            # Handle both object and dict structures returned by groq SDK versions
            text = w["word"] if isinstance(w, dict) else w.word
            start = float(w["start"] if isinstance(w, dict) else w.start)
            end = float(w["end"] if isinstance(w, dict) else w.end)
            prob = float(w.get("probability", 0.9) if isinstance(w, dict) else getattr(w, "probability", 0.9))
            words.append(WordTimestamp(word=text.strip(), start_sec=start, end_sec=end, confidence=prob))

        avg_conf = sum(w.confidence for w in words) / len(words) if words else 0.0
        return TranscriptionResult(
            transcript=(getattr(resp, "text", "") or "").strip(),
            words=words,
            avg_confidence=round(avg_conf, 4),
        )


class LocalAudioTranscriber:
    """Run faster-whisper locally. The model can be downloaded on first use."""

    def __init__(
        self,
        model_name: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        if self._model is None:
            # On Windows, importing ctranslate2/faster_whisper before torch can load an
            # incompatible cuDNN DLL into the process and crash subsequent PyTorch CUDA convs.
            try:
                import torch  # noqa: F401
            except ImportError:
                pass
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type
            )

        segments, _ = self._model.transcribe(
            str(path),
            language="en",
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,
        )

        texts: list[str] = []
        words: list[WordTimestamp] = []
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            texts.append(text)
            for entry in segment.words or ():
                word = entry.word.strip()
                start, end, confidence = entry.start, entry.end, entry.probability
                if not word or not all(isfinite(value) for value in (start, end, confidence)):
                    continue
                if 0.0 <= start < end and 0.0 <= confidence <= 1.0:
                    words.append(WordTimestamp(word, start, end, confidence))

        avg_confidence = sum(word.confidence for word in words) / len(words) if words else 0.0
        return TranscriptionResult(" ".join(texts), words, round(avg_confidence, 4))
