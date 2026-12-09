"""TV3 — PyTorch Dataset wrapper for `mispeech/speechocean762` (Hugging Face)."""

from __future__ import annotations

from typing import Any


def load_speechocean762(split: str = "train") -> Any:
    """Load speechocean762 from Hugging Face Datasets."""
    from datasets import load_dataset

    return load_dataset("mispeech/speechocean762", split=split)
