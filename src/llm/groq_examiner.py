"""TV2 — Groq API Pronunciation Examiner supporting Ablation configs (B0, B1, P1, P2, P3, P5)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from src.llm.prompts import SYSTEM_PROMPT_BASE, build_user_prompt
from src.schemas import AcousticEvidenceReport, ConfigID, ExaminerOutput, LoRAScoreResult


class GroqPronunciationExaminer:
    """Rubric-aware Pronunciation Examiner powered by Groq API with JSON mode & backoff retry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        llm_model: str = "llama-3.3-70b-versatile",
        fast_llm_model: str = "llama-3.1-8b-instant",
        retriever: Optional[Any] = None,  # any object with retrieve_context(evidence, estimated_band) -> str
        max_retries: int = 4,
        retry_backoff_sec: float = 2.0,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.llm_model = llm_model
        self.fast_llm_model = fast_llm_model
        self.retriever = retriever
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

    def evaluate(
        self,
        sample_id: str,
        config_id: ConfigID,
        transcript: str,
        evidence: Optional[AcousticEvidenceReport] = None,
        lora_result: Optional[LoRAScoreResult] = None,
        temperature: float = 0.0,
    ) -> ExaminerOutput:
        """Run one pronunciation assessment call on Groq and validate against Contract 3."""
        from groq import Groq

        if not self.api_key:
            raise ValueError("GROQ_API_KEY is missing. Set it in .env or pass api_key explicitly.")

        model_name = self.fast_llm_model if config_id == "B1" else self.llm_model
        rag_context = None
        if config_id in ("B1", "P3", "P5") and self.retriever is not None:
            est_band = lora_result.calibrated_ielts_band if lora_result else None
            rag_context = self.retriever.retrieve_context(evidence=evidence, estimated_band=est_band)

        user_prompt = build_user_prompt(
            config_id=config_id,
            transcript=transcript,
            evidence=evidence,
            rag_context=rag_context,
            lora_result=lora_result,
        )

        client = Groq(api_key=self.api_key)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.perf_counter()
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT_BASE},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                latency = round(time.perf_counter() - t0, 3)
                raw_json = completion.choices[0].message.content or "{}"
                parsed = json.loads(raw_json)
                parsed["sample_id"] = sample_id
                parsed["config_id"] = config_id
                parsed["model_name"] = model_name
                parsed["latency_sec"] = latency
                return ExaminerOutput.model_validate(parsed)
            except Exception as exc:
                last_err = exc
                time.sleep(self.retry_backoff_sec * (2 ** attempt))

        raise RuntimeError(f"Groq API call failed after {self.max_retries} attempts: {last_err}")
