"""TV3 — Complete 5-Group Evaluation Metric Suite for Project 2.

Implements:
1. APA & IELTS Scoring Agreement: PCC, SRCC, MAE, MSE, RMSE, QWK, ICC(2,1), Bias, Exact%, Adjacent%
2. MDD (L2-ARCTIC): FRR, FAR, Precision, Recall, F1, Detection Accuracy, DER, PER
3. Multi-L1 Fairness: Cross-L1 Std (sigma_L1) & Worst-Group Gap (delta_L1)
4. LLM Examiner Faithfulness & Consistency: Evidence Grounding Rate, Hallucination Rate, Mean Std, Krippendorff's alpha
5. Engineering Metrics: Latency p50/p95 & JSON Schema Validity Rate
"""

from __future__ import annotations

from typing import Iterable, Literal, Sequence
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error

from src.schemas import AcousticEvidenceReport, ExaminerOutput


# ---------------------------------------------------------------------------
# Group 1: APA & IELTS Scoring Agreement
# ---------------------------------------------------------------------------

def compute_icc_2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Two-way random-effects, single-measure, absolute-agreement ICC(2,1)."""
    ratings = np.column_stack([y_true, y_pred]).astype(float)
    n, k = ratings.shape
    if n < 2:
        return 0.0

    grand_mean = np.mean(ratings)
    row_means = np.mean(ratings, axis=1, keepdims=True)
    col_means = np.mean(ratings, axis=0, keepdims=True)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_err = np.sum((ratings - row_means - col_means + grand_mean) ** 2)

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e) / n)
    if abs(denom) < 1e-12:
        return 1.0 if np.allclose(y_true, y_pred) else 0.0
    return float((ms_r - ms_e) / denom)


def compute_apa_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    scale: Literal["ielts", "so762"] = "ielts",
    adjacent_tolerance: float | None = None,
) -> dict[str, float]:
    """Compute all Group 1 Automated Pronunciation Assessment scoring metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) != len(yp) or len(yt) < 2:
        raise ValueError("y_true and y_pred must have equal length >= 2.")

    tol = adjacent_tolerance if adjacent_tolerance is not None else (0.5 if scale == "ielts" else 1.0)

    pcc = float(pearsonr(yt, yp).statistic) if (np.std(yt) > 0 and np.std(yp) > 0) else 0.0
    srcc = float(spearmanr(yt, yp).statistic) if (np.std(yt) > 0 and np.std(yp) > 0) else 0.0
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(yp - yt))

    # Discretize onto integer ordinal bins for QWK
    if scale == "ielts":
        yt_int = np.rint(np.clip(yt, 0.0, 9.0) * 2.0).astype(int)
        yp_int = np.rint(np.clip(yp, 0.0, 9.0) * 2.0).astype(int)
        labels = list(range(0, 19))
    else:
        yt_int = np.rint(np.clip(yt, 0.0, 10.0)).astype(int)
        yp_int = np.rint(np.clip(yp, 0.0, 10.0)).astype(int)
        labels = list(range(0, 11))

    if np.all(yt_int == yp_int):
        qwk = 1.0
    elif len(np.unique(yt_int)) == 1 and len(np.unique(yp_int)) == 1:
        qwk = 0.0
    else:
        qwk = float(cohen_kappa_score(yt_int, yp_int, labels=labels, weights="quadratic"))

    icc = compute_icc_2_1(yt, yp)
    exact_acc = float(np.mean(np.isclose(yp, yt, atol=1e-6)))
    adjacent_acc = float(np.mean(np.abs(yp - yt) <= tol + 1e-6))

    return {
        "pcc": round(pcc, 4),
        "srcc": round(srcc, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "qwk": round(qwk, 4),
        "icc_2_1": round(icc, 4),
        "bias": round(bias, 4),
        "exact_agreement": round(exact_acc, 4),
        "adjacent_agreement": round(adjacent_acc, 4),
    }


# ---------------------------------------------------------------------------
# Group 2: Mispronunciation Detection & Diagnosis (MDD on L2-ARCTIC)
# ---------------------------------------------------------------------------

def _levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def compute_per(ref_sequences: Iterable[Sequence[str]], hyp_sequences: Iterable[Sequence[str]]) -> float:
    """Phoneme Error Rate (PER = (S + D + I) / N_ref)."""
    total_edits = 0
    total_ref = 0
    for ref, hyp in zip(ref_sequences, hyp_sequences):
        total_edits += _levenshtein_distance(ref, hyp)
        total_ref += len(ref)
    return round(total_edits / total_ref, 4) if total_ref > 0 else 0.0


def compute_mdd_metrics(
    ta: int,
    tr: int,
    fr: int,
    fa: int,
    cd: int = 0,
    de: int = 0,
) -> dict[str, float]:
    """Compute FRR, FAR, Precision, Recall, F1, Detection Accuracy, and DER."""
    total = ta + tr + fr + fa
    frr = fr / (ta + fr) if (ta + fr) > 0 else 0.0
    far = fa / (fa + tr) if (fa + tr) > 0 else 0.0
    precision = tr / (tr + fr) if (tr + fr) > 0 else 0.0
    recall = tr / (tr + fa) if (tr + fa) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    det_acc = (ta + tr) / total if total > 0 else 0.0
    der = de / (cd + de) if (cd + de) > 0 else 0.0

    return {
        "frr": round(frr, 4),
        "far": round(far, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "detection_accuracy": round(det_acc, 4),
        "der": round(der, 4),
    }


# ---------------------------------------------------------------------------
# Group 3: Multi-L1 Fairness (L1-Agnostic Benchmark)
# ---------------------------------------------------------------------------

def compute_multi_l1_fairness(per_l1_metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    """Compute Cross-L1 Std (sigma_L1) and Worst-Group Gap (delta_L1) across L1 groups."""
    if not per_l1_metrics:
        return {"f1_std_l1": 0.0, "f1_gap_l1": 0.0, "frr_std_l1": 0.0, "frr_gap_l1": 0.0}

    f1_vals = [m["f1"] for m in per_l1_metrics.values() if "f1" in m]
    frr_vals = [m["frr"] for m in per_l1_metrics.values() if "frr" in m]

    return {
        "f1_mean_l1": round(float(np.mean(f1_vals)), 4) if f1_vals else 0.0,
        "f1_std_l1": round(float(np.std(f1_vals)), 4) if f1_vals else 0.0,
        "f1_gap_l1": round(float(max(f1_vals) - min(f1_vals)), 4) if f1_vals else 0.0,
        "frr_std_l1": round(float(np.std(frr_vals)), 4) if frr_vals else 0.0,
        "frr_gap_l1": round(float(max(frr_vals) - min(frr_vals)), 4) if frr_vals else 0.0,
    }


# ---------------------------------------------------------------------------
# Group 4: LLM Faithfulness (Evidence Grounding) & Consistency
# ---------------------------------------------------------------------------

def compute_evidence_grounding(
    examiner_output: ExaminerOutput,
    evidence_report: AcousticEvidenceReport,
) -> dict[str, float]:
    """Check what fraction of cited errors in ExaminerOutput match actual acoustic evidence."""
    cited_items = examiner_output.evidence
    if not cited_items:
        return {"grounding_rate": 1.0, "hallucination_rate": 0.0, "cited_count": 0.0}

    flagged_words = {
        w.word.lower().strip(".,!?")
        for w in evidence_report.words
        if w.error_type != "none" or w.gop_score < -1.0
    }
    prosody_flagged = evidence_report.prosody.is_monotone or evidence_report.prosody.pause_count >= 2

    grounded = 0
    for item in cited_items:
        token = item.word.lower().strip(".,!?")
        if item.issue_category in ("intonation", "rhythm_chunking") and prosody_flagged:
            grounded += 1
        elif token in flagged_words:
            grounded += 1

    grounding_rate = grounded / len(cited_items)
    return {
        "grounding_rate": round(grounding_rate, 4),
        "hallucination_rate": round(1.0 - grounding_rate, 4),
        "cited_count": float(len(cited_items)),
    }


def compute_krippendorff_alpha_interval(scores_matrix: Sequence[Sequence[float]]) -> float:
    """Compute interval Krippendorff's alpha for shape (n_items, n_runs) repeated ratings."""
    mat = np.asarray(scores_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        return 0.0

    n_items, n_raters = mat.shape
    # Observed disagreement Do (average squared pairwise diff within each item)
    do_num = 0.0
    for row in mat:
        for i in range(n_raters):
            for j in range(i + 1, n_raters):
                do_num += (row[i] - row[j]) ** 2
    do = (2.0 * do_num) / (n_items * n_raters * (n_raters - 1))

    # Expected disagreement De (average squared pairwise diff across all pooled values)
    flat = mat.ravel()
    total_n = len(flat)
    de = 2.0 * float(np.var(flat, ddof=1))
    if de < 1e-12:
        return 1.0 if do < 1e-12 else 0.0
    return float(1.0 - (do / de))


def compute_consistency_metrics(repeated_scores: Sequence[Sequence[float]]) -> dict[str, float]:
    """Compute Mean Score Std across K repeated runs and Krippendorff's alpha."""
    mat = np.asarray(repeated_scores, dtype=float)
    per_item_std = np.std(mat, axis=1, ddof=1)
    alpha = compute_krippendorff_alpha_interval(mat)
    return {
        "mean_score_std": round(float(np.mean(per_item_std)), 4),
        "max_score_std": round(float(np.max(per_item_std)), 4),
        "krippendorff_alpha": round(alpha, 4),
    }


# ---------------------------------------------------------------------------
# Group 5: Engineering Metrics
# ---------------------------------------------------------------------------

def compute_engineering_metrics(latencies_sec: Sequence[float], valid_json_flags: Sequence[bool]) -> dict[str, float]:
    arr = np.asarray(latencies_sec, dtype=float)
    return {
        "latency_p50_sec": round(float(np.percentile(arr, 50)), 3) if len(arr) else 0.0,
        "latency_p95_sec": round(float(np.percentile(arr, 95)), 3) if len(arr) else 0.0,
        "json_validity_rate": round(float(np.mean(valid_json_flags)), 4) if valid_json_flags else 0.0,
    }
