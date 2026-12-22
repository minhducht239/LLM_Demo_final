"""Automated tests for Day 1 Contracts (src/schemas.py), Mocks, Alignment, RAG, and all 5 Evaluation Metric Groups."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.acoustic.prosody import compute_npvi
from src.acoustic.segmental import align_phonemes
from src.eval.metrics import (
    compute_apa_metrics,
    compute_consistency_metrics,
    compute_engineering_metrics,
    compute_evidence_grounding,
    compute_mdd_metrics,
    compute_multi_l1_fairness,
    compute_per,
)
from src.llm.prompts import build_user_prompt
from src.lora_scorer.infer_lora import build_lora_result
from src.rag.retriever import DeterministicIELTSRetriever
from src.schemas import AcousticEvidenceReport, ExaminerOutput, LoRAScoreResult

ROOT = Path(__file__).resolve().parents[1]
MOCKS = ROOT / "tests" / "mocks"


def test_mock_contracts_validate():
    evidence = AcousticEvidenceReport.model_validate(json.loads((MOCKS / "sample_evidence.json").read_text(encoding="utf-8")))
    lora = LoRAScoreResult.model_validate(json.loads((MOCKS / "sample_lora.json").read_text(encoding="utf-8")))
    b0 = ExaminerOutput.model_validate(json.loads((MOCKS / "sample_examiner_b0.json").read_text(encoding="utf-8")))
    p5 = ExaminerOutput.model_validate(json.loads((MOCKS / "sample_examiner_p5.json").read_text(encoding="utf-8")))

    assert len(evidence.words) == 12
    assert lora.calibrated_ielts_band == 6.0
    assert b0.pronunciation_band == 7.5
    assert p5.pronunciation_band == 6.0


def test_rag_and_prompts_build():
    evidence = AcousticEvidenceReport.model_validate(json.loads((MOCKS / "sample_evidence.json").read_text(encoding="utf-8")))
    lora = LoRAScoreResult.model_validate(json.loads((MOCKS / "sample_lora.json").read_text(encoding="utf-8")))
    card = SimpleNamespace(band_center=6.0, confirmed_patterns=[], prosody_profile="")
    ctx = DeterministicIELTSRetriever().retrieve_blocks(card)["rubric_xml"]
    assert "Band 6" in ctx
    assert "<rubric>" in ctx

    prompt_b0 = build_user_prompt("B0", evidence.transcript)
    prompt_p5 = build_user_prompt("P5", evidence.transcript, evidence=evidence, rag_context=ctx, lora_result=lora)
    assert "GOP" not in prompt_b0
    assert "PEFT/LoRA" in prompt_p5


def test_phoneme_alignment_and_npvi():
    ops = align_phonemes(["θ", "ɪ", "ŋ", "k"], ["s", "ɪ", "ŋ"])
    op_types = [o.op for o in ops]
    assert op_types.count("substitution") == 1
    assert op_types.count("deletion") == 1
    assert compute_npvi([0.1, 0.3, 0.1, 0.3]) > 80.0


def test_group1_apa_metrics():
    y_true = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
    y_pred = [5.0, 6.0, 6.0, 6.5, 7.5, 7.5, 8.0]
    res = compute_apa_metrics(y_true, y_pred, scale="ielts")
    assert res["pcc"] > 0.95
    assert res["qwk"] > 0.90
    assert res["icc_2_1"] > 0.90
    assert res["adjacent_agreement"] == 1.0
    assert res["bias"] >= 0.0


def test_group2_mdd_and_per():
    mdd = compute_mdd_metrics(ta=80, tr=15, fr=5, fa=5, cd=12, de=3)
    assert mdd["precision"] == pytest.approx(0.75, abs=1e-4)
    assert mdd["recall"] == pytest.approx(0.75, abs=1e-4)
    assert mdd["f1"] == pytest.approx(0.75, abs=1e-4)
    assert mdd["der"] == pytest.approx(0.20, abs=1e-4)
    assert compute_per([["θ", "ɪ", "ŋ", "k"]], [["s", "ɪ", "ŋ"]]) == pytest.approx(0.5, abs=1e-4)


def test_group3_multi_l1_fairness():
    l1_results = {
        "Arabic": {"f1": 0.72, "frr": 0.08},
        "Chinese": {"f1": 0.76, "frr": 0.06},
        "Hindi": {"f1": 0.70, "frr": 0.09},
        "Korean": {"f1": 0.74, "frr": 0.07},
        "Spanish": {"f1": 0.75, "frr": 0.06},
        "Vietnamese": {"f1": 0.73, "frr": 0.07},
    }
    fairness = compute_multi_l1_fairness(l1_results)
    assert fairness["f1_gap_l1"] == pytest.approx(0.06, abs=1e-4)
    assert fairness["frr_gap_l1"] == pytest.approx(0.03, abs=1e-4)


def test_group4_grounding_and_consistency():
    evidence = AcousticEvidenceReport.model_validate(json.loads((MOCKS / "sample_evidence.json").read_text(encoding="utf-8")))
    p5 = ExaminerOutput.model_validate(json.loads((MOCKS / "sample_examiner_p5.json").read_text(encoding="utf-8")))
    b0 = ExaminerOutput.model_validate(json.loads((MOCKS / "sample_examiner_b0.json").read_text(encoding="utf-8")))

    g_p5 = compute_evidence_grounding(p5, evidence)
    assert g_p5["grounding_rate"] == 1.0
    assert g_p5["hallucination_rate"] == 0.0
    assert b0.pronunciation_band != p5.pronunciation_band

    cons = compute_consistency_metrics([[6.0, 6.0, 6.5], [7.5, 7.5, 7.5], [5.0, 5.5, 5.0]])
    assert cons["krippendorff_alpha"] > 0.90
    assert cons["mean_score_std"] < 0.30


def test_group5_engineering_and_lora_calibration():
    eng = compute_engineering_metrics([1.8, 2.2, 2.5, 3.1], [True, True, True, True])
    assert eng["json_validity_rate"] == 1.0
    assert eng["latency_p50_sec"] == pytest.approx(2.35, abs=0.05)

    lora = build_lora_result("s1", [6.0, 5.5, 6.5, 9.0, 6.0])
    assert lora.calibrated_ielts_band == 6.5
