"""Local, clip-level pronunciation reference for spontaneous English."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4
import wave

import numpy as np
import yaml

from src.acoustic.evidence_builder import AcousticEvidenceBuilder, NoSpeechDetectedError
from src.acoustic.openpa_scorer import (
    OpenPAResult,
    OpenPAScorer,
    OpenPAUtteranceScore,
    OpenPAWordScore,
    map_openpa_to_cefr,
)
from src.asr.transcriber import WordTimestamp
from src.schemas import AcousticEvidenceReport, WordPronunciationDetail


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
REFERENCE_LEVELS = ("C1", "B2", "B1", "A2")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PronunciationResult:
    level: str | None
    reason: str
    issues: list[WordPronunciationDetail]
    evidence: AcousticEvidenceReport | None = None
    review_words: list[WordPronunciationDetail] = field(default_factory=list)
    openpa: OpenPAUtteranceScore | None = None
    openpa_words: list[OpenPAWordScore] = field(default_factory=list)
    scoring_source: str = "segmental_proxy"


class PronunciationAssessor:
    def __init__(
        self,
        builder: AcousticEvidenceBuilder | None = None,
        openpa_scorer: OpenPAScorer | None = None,
        *,
        use_openpa: bool | None = None,
    ):
        raw_cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.config = raw_cfg["pronunciation_reference"]
        self.openpa_config = raw_cfg.get("openpa", {})
        self.builder = builder or AcousticEvidenceBuilder(local=True)
        self.use_openpa = (
            bool(self.openpa_config.get("enabled", False))
            if use_openpa is None
            else bool(use_openpa)
        )
        self.openpa_scorer = openpa_scorer
        if self.openpa_scorer is None and self.use_openpa:
            model_path = self.openpa_config.get("model_path", "checkpoints/openpa")
            resolved_path = Path(model_path)
            if not resolved_path.is_absolute():
                resolved_path = CONFIG_PATH.parents[1] / resolved_path
            self.openpa_scorer = OpenPAScorer(
                model_path=resolved_path,
                device=str(self.openpa_config.get("device", "cuda")),
                max_chunk_sec=float(self.openpa_config.get("max_chunk_sec", 28.0)),
            )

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

            openpa_result: OpenPAResult | None = None
            if (
                self.use_openpa
                and self.openpa_scorer is not None
                and self._has_sufficient_evidence(report)
            ):
                try:
                    word_ts = [
                        WordTimestamp(
                            word=w.word,
                            start_sec=w.start_sec,
                            end_sec=w.end_sec,
                            confidence=w.asr_confidence,
                        )
                        for w in report.words
                    ]
                    openpa_result = self.openpa_scorer.score_file(
                        wav_path,
                        report.transcript,
                        words=word_ts,
                    )
                except Exception:
                    LOGGER.warning(
                        "OpenPA scoring failed; falling back to segmental phone-edit proxy.",
                        exc_info=True,
                    )
            return self.assess_evidence(
                report.model_copy(update={"audio_path": None}),
                openpa_result=openpa_result,
            )

    def _has_sufficient_evidence(self, report: AcousticEvidenceReport) -> bool:
        edit_ratios = [word.phone_edit_ratio for word in report.words if word.phone_edit_ratio is not None]
        recognized = len(re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", report.transcript))
        coverage = len(edit_ratios) / max(recognized, 1)
        return not (
            len(edit_ratios) < self.config["minimum_scored_words"]
            or coverage < self.config["minimum_word_coverage"]
            or report.avg_asr_confidence < self.config["minimum_asr_confidence"]
        )

    def assess_evidence(
        self,
        report: AcousticEvidenceReport,
        openpa_result: OpenPAResult | None = None,
    ) -> PronunciationResult:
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
        if not self._has_sufficient_evidence(report):
            return PronunciationResult(
                None,
                f"Phân tích được {len(edit_ratios)}/{recognized} từ. "
                "Cần thêm lời nói rõ để ước lượng mức phát âm.",
                issues,
                report,
                review_words,
            )

        if openpa_result is not None:
            cutoffs = self.openpa_config.get("minimum_total_scores", [8.5, 7.0, 5.5, 0.0])
            level = map_openpa_to_cefr(openpa_result.utterance.total, cutoffs)
            return PronunciationResult(
                level,
                "Điểm đa khía cạnh (0–10) từ OpenPA (Whisper-medium + LoRA). "
                "Mức CEFR chỉ mang tính tham chiếu thử nghiệm, chưa hiệu chỉnh trên nhãn người chấm nói tự do.",
                issues,
                report,
                review_words,
                openpa=openpa_result.utterance,
                openpa_words=list(openpa_result.words),
                scoring_source="openpa",
            )

        # Fallback segmental proxy for the CEFR articulation descriptor.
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
            scoring_source="segmental_proxy",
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
