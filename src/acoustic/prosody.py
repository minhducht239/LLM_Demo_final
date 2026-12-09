"""TV1 — Suprasegmental / Prosody Analyzer (Praat-Parselmouth + librosa).

Extracts F0 pitch statistics (mean, semitone std/range, monotone flag),
speech/articulation rate, pause distribution, and nPVI rhythm index.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.asr.transcriber import WordTimestamp
from src.schemas import PitchPoint, ProsodySummary


def compute_npvi(durations: list[float]) -> float:
    """Normalized Pairwise Variability Index (Grabe & Low, 2002) for rhythm analysis."""
    valid = [d for d in durations if d > 0.01]
    if len(valid) < 2:
        return 0.0
    diffs = [
        abs(valid[k] - valid[k + 1]) / ((valid[k] + valid[k + 1]) / 2.0)
        for k in range(len(valid) - 1)
    ]
    return round(100.0 * float(np.mean(diffs)), 2)


class ProsodyAnalyzer:
    """Extracts suprasegmental IELTS pronunciation cues from raw audio."""

    def __init__(
        self,
        f0_min_hz: float = 75.0,
        f0_max_hz: float = 500.0,
        monotone_std_st_threshold: float = 1.8,
        min_pause_sec: float = 0.25,
    ):
        self.f0_min_hz = f0_min_hz
        self.f0_max_hz = f0_max_hz
        self.monotone_std_st_threshold = monotone_std_st_threshold
        self.min_pause_sec = min_pause_sec

    def analyze(self, audio_path: str | Path, words: list[WordTimestamp]) -> ProsodySummary:
        """Extract pitch contour (Praat), pauses, speech rate, and rhythm."""
        import parselmouth

        snd = parselmouth.Sound(str(audio_path))
        duration_sec = max(float(snd.get_total_duration()), 0.01)

        pitch = snd.to_pitch(time_step=0.05, pitch_floor=self.f0_min_hz, pitch_ceiling=self.f0_max_hz)
        times = pitch.xs()
        freqs = pitch.selected_array["frequency"]

        voiced_mask = freqs > 0
        voiced_freqs = freqs[voiced_mask]
        contour = [
            PitchPoint(time_sec=round(float(t), 3), f0_hz=round(float(f), 2))
            for t, f in zip(times[voiced_mask], voiced_freqs)
        ]

        if len(voiced_freqs) >= 2:
            f0_mean_hz = float(np.mean(voiced_freqs))
            semitones = 12.0 * np.log2(voiced_freqs / f0_mean_hz)
            f0_std_st = float(np.std(semitones))
            f0_range_st = float(np.percentile(semitones, 95) - np.percentile(semitones, 5))
        else:
            f0_mean_hz, f0_std_st, f0_range_st = 0.0, 0.0, 0.0

        pauses: list[float] = []
        word_durations: list[float] = []
        for idx, w in enumerate(words):
            word_durations.append(max(w.end_sec - w.start_sec, 0.0))
            if idx > 0:
                gap = w.start_sec - words[idx - 1].end_sec
                if gap >= self.min_pause_sec:
                    pauses.append(gap)

        total_pause_sec = sum(pauses)
        speaking_time_sec = max(duration_sec - total_pause_sec, 0.01)
        speech_rate_wpm = (len(words) / duration_sec) * 60.0
        # Approximate syllable rate from word durations; TV1 can refine with syllable counter
        articulation_rate_sps = (len(words) * 1.5) / speaking_time_sec

        return ProsodySummary(
            duration_sec=round(duration_sec, 3),
            f0_mean_hz=round(f0_mean_hz, 2),
            f0_std_st=round(f0_std_st, 3),
            f0_range_st=round(f0_range_st, 3),
            is_monotone=bool(f0_std_st < self.monotone_std_st_threshold),
            speech_rate_wpm=round(speech_rate_wpm, 1),
            articulation_rate_sps=round(articulation_rate_sps, 2),
            pause_count=len(pauses),
            avg_pause_sec=round(float(np.mean(pauses)) if pauses else 0.0, 3),
            npvi_rhythm=compute_npvi(word_durations),
            pitch_contour=contour,
        )
