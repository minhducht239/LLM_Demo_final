"""Local, clip-level pronunciation reference for spontaneous English."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4
import wave

import numpy as np
import yaml

from src.acoustic.evidence_builder import AcousticEvidenceBuilder, NoSpeechDetectedError
from src.schemas import AcousticEvidenceReport, WordPronunciationDetail


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
REFERENCE_LEVELS = ("C1", "B2", "B1", "A2")


@dataclass(frozen=True)
class PronunciationResult:
    level: str | None
    reason: str
    issues: list[WordPronunciationDetail]
    evidence: AcousticEvidenceReport | None = None
    review_words: list[WordPronunciationDetail] = field(default_factory=list)


class PronunciationAssessor:
    def __init__(self, builder: AcousticEvidenceBuilder | None = None):
        self.config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["pronunciation_reference"]
        self.builder = builder or AcousticEvidenceBuilder(local=True)

    def assess(self, audio_path: str | Path) -> PronunciationResult:
        with TemporaryDirectory(prefix="pronunciation_") as folder:
            wav_path = Path(folder) / "clip.wav"
            self._normalize_audio(audio_path, wav_path)
            reason = self._check_signal(wav_path)
            if reason:
                return PronunciationResult(None, reason, [])
            try:
                report = self.builder.build(wav_path, sample_id=uuid4().hex)
            except NoSpeechDetectedError:
                return PronunciationResult(None, "Không nhận diện được lời nói tiếng Anh trong đoạn thu.", [])
            return self.assess_evidence(report.model_copy(update={"audio_path": None}))

    def assess_evidence(self, report: AcousticEvidenceReport) -> PronunciationResult:
        issues = [word for word in report.words if word.error_type != "none"]
        review_words = [
            word for word in report.words
            if word.error_type == "none"
            and word.phone_edit_ratio is not None
            and word.phone_edit_ratio >= self.config["review_minimum_phone_edit_ratio"]
            and word.asr_confidence >= self.config["review_minimum_asr_confidence"]
            and len(word.canonical_ipa.split()) >= 3
            and len(word.spoken_ipa.split()) >= 2
        ]
        review_words.sort(key=lambda word: word.phone_edit_ratio or 0, reverse=True)
        review_words = review_words[:3]
        edit_ratios = [word.phone_edit_ratio for word in report.words if word.phone_edit_ratio is not None]
        recognized = len(re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", report.transcript))
        coverage = len(edit_ratios) / max(recognized, 1)
        if (
            len(edit_ratios) < self.config["minimum_scored_words"]
            or coverage < self.config["minimum_word_coverage"]
            or report.avg_asr_confidence < self.config["minimum_asr_confidence"]
        ):
            return PronunciationResult(
                None,
                f"Phân tích được {len(edit_ratios)}/{recognized} từ. "
                "Cần thêm lời nói rõ để ước lượng mức phát âm.",
                issues,
                report,
                review_words,
            )

        # Segmental proxy for the CEFR articulation descriptor. Pitch spread,
        # accent and speech rate alone are not treated as proficiency.
        mean_edit_ratio = sum(edit_ratios) / len(edit_ratios)
        level = next(
            level
            for level, maximum in zip(REFERENCE_LEVELS, self.config["maximum_mean_phone_edit_ratios"], strict=True)
            if mean_edit_ratio <= maximum
        )
        return PronunciationResult(
            level,
            "Mức thử nghiệm theo tiêu chí phát âm rõ của CEFR. Các ngưỡng A2–C1 chưa được "
            "kiểm chứng bằng nhãn phát âm do người chấm.",
            issues,
            report,
            review_words,
        )

    def _normalize_audio(self, source: str | Path, target: Path) -> None:
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-protocol_whitelist", "file,pipe", "-i", str(Path(source).resolve()),
            "-vn", "-t", str(self.config["maximum_clip_seconds"] + 1),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=30)
        except FileNotFoundError as exc:
            raise RuntimeError("Cần FFmpeg trong PATH để đọc file âm thanh.") from exc
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ValueError("Không đọc được file âm thanh. Hãy thử lại với một file WAV hoặc MP3.") from exc

    def _check_signal(self, audio_path: Path) -> str | None:
        with wave.open(str(audio_path), "rb") as recording:
            frames = recording.getnframes()
            duration = frames / recording.getframerate()
            if duration < self.config["minimum_clip_seconds"]:
                return "Đoạn thu quá ngắn để ước lượng mức phát âm."
            if duration > self.config["maximum_clip_seconds"]:
                return f"Đoạn thu vượt quá {self.config['maximum_clip_seconds']} giây."
            samples = np.frombuffer(recording.readframes(frames), dtype="<i2").astype(np.float32) / 32768
        if np.sqrt(np.mean(samples ** 2)) < self.config["minimum_rms"]:
            return "Âm lượng quá nhỏ hoặc đoạn thu gần như im lặng."
        if np.mean(np.abs(samples) >= 0.99) > self.config["maximum_clipping_fraction"]:
            return "Đoạn thu bị vỡ tiếng. Hãy thu lại với mức âm lượng thấp hơn."
        return None
