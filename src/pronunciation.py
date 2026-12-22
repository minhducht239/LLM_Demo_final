"""Local, clip-level pronunciation reference for spontaneous English."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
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
)
from src.llm.evidence_card import map_openpa_to_ielts_range
from src.llm.evidence_filter import classify_issue
from src.acoustic.segmental import is_function_word
from src.asr.transcriber import WordTimestamp
from src.schemas import AcousticEvidenceReport, WordPronunciationDetail


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PronunciationResult:
    band_range: tuple[float, float] | None  # provisional, uncalibrated IELTS band interval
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
            issues, review_words = self._fuse_openpa_word_evidence(
                report, issues, review_words, openpa_result
            )
            band_range, _ = map_openpa_to_ielts_range(openpa_result.utterance.total)
            return PronunciationResult(
                band_range,
                "Điểm đa khía cạnh (0–10) từ OpenPA (Whisper-medium + LoRA). "
                "Band IELTS tham chiếu (chưa hiệu chỉnh) chỉ mang tính thử nghiệm, chưa đối chiếu với nhãn giám khảo cho nói tự do.",
                issues,
                report,
                review_words,
                openpa=openpa_result.utterance,
                openpa_words=list(openpa_result.words),
                scoring_source="openpa",
            )

        # Fallback segmental proxy: coarse IELTS band interval from mean phone edit ratio.
        mean_edit_ratio = sum(edit_ratios) / len(edit_ratios)
        band_range = self._band_range_from_edit_ratio(mean_edit_ratio)
        return PronunciationResult(
            band_range,
            "Band IELTS tham chiếu (chưa hiệu chỉnh) ước lượng thô từ mức chênh lệch âm vị. "
            "Các ngưỡng chưa được kiểm chứng bằng nhãn phát âm của giám khảo.",
            issues,
            report,
            review_words,
            scoring_source="segmental_proxy",
        )

    def _band_range_from_edit_ratio(self, mean_edit_ratio: float) -> tuple[float, float]:
        rows = self.config["ielts_band_range_by_mean_phone_edit_ratio"]
        for maximum, low, high in rows:
            if mean_edit_ratio <= maximum:
                return (float(low), float(high))
        _, low, high = rows[-1]
        return (float(low), float(high))

    def _fuse_openpa_word_evidence(
        self,
        report: AcousticEvidenceReport,
        strict_issues: list[WordPronunciationDetail],
        fallback_review: list[WordPronunciationDetail],
        openpa_result: OpenPAResult,
    ) -> tuple[list[WordPronunciationDetail], list[WordPronunciationDetail]]:
        """Fuse Stage 3 KoelLabs IPA metrics with Stage 5 OpenPA word accuracy for balanced P/R."""
        if not openpa_result.words or not report.words:
            return strict_issues, fallback_review

        cfg = self.openpa_config
        e_min = float(cfg.get("fusion_edit_ratio_min", 0.33))
        o_max = float(cfg.get("fusion_openpa_word_max", 8.8))
        o_low_max = float(cfg.get("fusion_low_openpa_word_max", 8.0))
        o_low_e_min = float(cfg.get("fusion_low_openpa_edit_min", 0.20))
        hi_e_min = float(cfg.get("fusion_high_edit_ratio_min", 0.55))
        hi_gop_max = float(cfg.get("fusion_high_edit_gop_max", -2.5))
        rev_o_max = float(cfg.get("review_openpa_word_max", 9.0))

        openpa_tokens = [re.sub(r"[^a-z']", "", ow.word.lower()) for ow in openpa_result.words]
        report_tokens = [re.sub(r"[^a-z']", "", rw.word.lower()) for rw in report.words]
        openpa_by_rep: dict[int, OpenPAWordScore] = {}
        matcher = SequenceMatcher(None, openpa_tokens, report_tokens, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for o_idx, r_idx in zip(range(i1, i2), range(j1, j2)):
                    openpa_by_rep[r_idx] = openpa_result.words[o_idx]

        # A6 Filtering Rules on strict Stage 3 issues (llm-examiner-strategy.md §4):
        # - asr_confidence < 0.90 -> demote to review_words
        # - short word (<= 2 phones) with only final deletion -> demote to review_words
        # - OpenPA >= 8.0 AND phone_edit_ratio >= 0.50 (conflicting signal) -> demote to review_words
        rep_idx_by_span = {(w.start_sec, w.end_sec): idx for idx, w in enumerate(report.words)}
        fused_issues: list[WordPronunciationDetail] = []
        issue_spans: set[tuple[float, float]] = set()
        review_candidates: list[tuple[float, WordPronunciationDetail]] = []

        for iss in strict_issues:
            r_idx = rep_idx_by_span.get((iss.start_sec, iss.end_sec))
            ow = openpa_by_rep.get(r_idx) if r_idx is not None else None
            o_acc = ow.accuracy if ow is not None else None
            action, demote_reason = classify_issue(iss, openpa_score=o_acc)
            if action == "drop":
                issue_spans.add((iss.start_sec, iss.end_sec))  # noise: neither confirmed nor review
                continue

            if action == "review":
                review_candidates.append(
                    (o_acc if o_acc is not None else 8.5, iss.model_copy(update={"error_detail": demote_reason}))
                )
            else:
                fused_issues.append(iss)
                issue_spans.add((iss.start_sec, iss.end_sec))

        for r_idx, matched in enumerate(report.words):
            tok = report_tokens[r_idx]
            if (matched.start_sec, matched.end_sec) in issue_spans:
                continue
            if not tok or len(tok) < 3 or is_function_word(matched.word):
                continue
            if len(matched.canonical_ipa.split()) < 3:
                continue

            edit = matched.phone_edit_ratio
            ow = openpa_by_rep.get(r_idx)
            o_acc = ow.accuracy if ow is not None else None

            # Rule 1: low ASR confidence -> review_only, never confirmed issue
            if matched.asr_confidence < 0.90:
                if o_acc is not None and o_acc <= rev_o_max:
                    review_candidates.append(
                        (o_acc, matched.model_copy(update={"error_detail": f"OpenPA {o_acc:.1f}/10 (ASR conf {matched.asr_confidence:.2f})"}))
                    )
                continue

            # Rule 2: conflicting signal (OpenPA >= 8.0 vs edit >= 0.50) -> review_only
            if o_acc is not None and o_acc >= 8.0 and edit is not None and edit >= 0.50:
                review_candidates.append(
                    (o_acc, matched.model_copy(update={"error_detail": f"Tín hiệu mâu thuẫn (OpenPA {o_acc:.1f}/10, edit={edit:.2f})"}))
                )
                continue

            joint_confirmed = (
                (edit is not None and o_acc is not None and edit >= e_min and o_acc < 8.0)
                or (edit is not None and o_acc is not None and edit >= o_low_e_min and o_acc <= o_low_max)
                or (o_acc is None and edit is not None and edit >= hi_e_min and matched.gop_score <= hi_gop_max)
            )
            if joint_confirmed:
                severity = "high" if (o_acc is not None and o_acc <= 7.5) or (edit is not None and edit >= 0.65) else "medium"
                score_note = f"OpenPA {o_acc:.1f}/10, " if o_acc is not None else ""
                from src.acoustic.segmental import _infer_pattern_key

                pat = _infer_pattern_key(
                    tuple(matched.canonical_ipa.split()),
                    tuple(matched.spoken_ipa.split()),
                    "multiple",
                )
                promoted = matched.model_copy(
                    update={
                        "error_type": "multiple",
                        "severity": severity,
                        "error_detail": f"Sai khác đa âm vị ({score_note}edit={edit:.2f})",
                        "error_pattern": pat,
                    }
                )
                fused_issues.append(promoted)
                issue_spans.add((matched.start_sec, matched.end_sec))
            elif o_acc is not None and o_acc <= rev_o_max:
                enriched = matched.model_copy(
                    update={"error_detail": f"OpenPA word accuracy {o_acc:.1f}/10"}
                )
                review_candidates.append((o_acc, enriched))

        fused_issues.sort(key=lambda w: w.start_sec)
        review_candidates.sort(key=lambda item: item[0])
        merged_review: list[WordPronunciationDetail] = []
        seen_words: set[str] = set()
        for _, detail in review_candidates:
            norm = re.sub(r"[^a-z']", "", detail.word.lower())
            if norm in seen_words:
                continue
            seen_words.add(norm)
            merged_review.append(detail)
            if len(merged_review) >= 3:
                break
        if not merged_review:
            merged_review = [
                w for w in fallback_review
                if (w.start_sec, w.end_sec) not in issue_spans
                and not is_function_word(w.word)
            ][:3]
        return fused_issues, merged_review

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
