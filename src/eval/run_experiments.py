"""TV3 — Checkpoint-safe Ablation Runner (B0 -> P5) with JSONL resume support."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Set

from src.schemas import ConfigID, ExperimentRunRecord


def load_completed_ids(checkpoint_path: Path) -> Set[str]:
    """Read already-evaluated sample_ids so interrupted Groq batches can resume safely."""
    completed: Set[str] = set()
    if not checkpoint_path.exists():
        return completed
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            completed.add(rec["sample_id"])
    return completed


def append_checkpoint(checkpoint_path: Path, record: ExperimentRunRecord) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 2 Ablation Experiments (B0..P5)")
    parser.add_argument("--config", type=str, required=True, choices=["B0", "B1", "P1", "P2", "P3", "P4", "P5", "P6"])
    parser.add_argument("--evidence_dir", type=str, default="data/processed/evidence_cache")
    parser.add_argument("--output_jsonl", type=str, default="outputs/ablation_runs.jsonl")
    args = parser.parse_args()

    ckpt_path = Path(args.output_jsonl)
    done = load_completed_ids(ckpt_path)
    print(f"[TV3 Runner] Config={args.config} | Checkpoint={ckpt_path} | Already completed={len(done)}")
    print("TV3 TODO (Day 6–8): Iterate cached AcousticEvidenceReport JSONs, invoke Groq/LoRA, and log ExperimentRunRecord.")


if __name__ == "__main__":
    main()
