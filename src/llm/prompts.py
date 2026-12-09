"""TV2 — L1-Agnostic Rubric-Aware Prompts for Ablation Matrix (B0, B1, P1, P2, P3, P5)."""

from __future__ import annotations

import json
from src.schemas import AcousticEvidenceReport, ConfigID, LoRAScoreResult

SYSTEM_PROMPT_BASE = """You are a certified IELTS Speaking Examiner specializing strictly in the PRONUNCIATION criterion.
Core principles (L1-agnostic):
1. Evaluate intelligibility, segmental clarity (functional load), word/sentence stress, intonation, rhythm, and chunking.
2. NEVER penalize a speaker simply for having a non-native accent unless it reduces intelligibility.
3. Ground EVERY piece of evidence strictly in the input data provided. NEVER invent or hallucinate pronunciation errors not supported by the input.
4. Output ONLY valid JSON matching the exact required schema."""

OUTPUT_JSON_GUIDE = """Return valid JSON with EXACTLY these keys:
{
  "pronunciation_band": 6.0,
  "sub_scores": {
    "segmental_accuracy": 6.0,
    "stress_and_rhythm": 6.0,
    "intonation": 6.0,
    "intelligibility": 6.0
  },
  "evidence": [
    {
      "word": "example",
      "timestamp_sec": [0.5, 1.1],
      "expected_ipa": "ɪɡˈzæmpəl",
      "spoken_ipa": "ɪɡˈzæmpə",
      "issue_category": "segmental",
      "impact_on_intelligibility": "high",
      "explanation": "Concise acoustic explanation grounded in the evidence."
    }
  ],
  "rubric_justification": "2-3 sentences mapping findings to IELTS Pronunciation Band Descriptors.",
  "feedback": "Actionable coaching advice.",
  "practice_drills": ["Drill sentence 1", "Drill sentence 2", "Drill sentence 3"]
}"""


def build_user_prompt(
    config_id: ConfigID,
    transcript: str,
    evidence: AcousticEvidenceReport | None = None,
    rag_context: str | None = None,
    lora_result: LoRAScoreResult | None = None,
) -> str:
    """Build ablation-specific user prompt for Groq LLM."""
    sections = [f"### Candidate Transcript\n{transcript}"]

    if config_id == "B0":
        sections.append(
            "### Note\nOnly the transcript is available. Estimate the IELTS Pronunciation Band and provide feedback."
        )
    else:
        if evidence is not None:
            word_issues = [
                w.model_dump() for w in evidence.words if w.error_type != "none" or w.gop_score < -1.0
            ]
            seg_payload = {
                "avg_asr_confidence": evidence.avg_asr_confidence,
                "avg_gop_score": evidence.avg_gop_score,
                "mispronounced_word_rate": evidence.mispronounced_word_rate,
                "flagged_words": word_issues,
            }
            sections.append(f"### Segmental Acoustic-Phonetic Evidence (IPA & GOP)\n```json\n{json.dumps(seg_payload, indent=2)}\n```")

            if config_id in ("B1", "P2", "P3", "P5"):
                prosody_dict = evidence.prosody.model_dump(exclude={"pitch_contour"})
                sections.append(f"### Suprasegmental / Prosody Metrics\n```json\n{json.dumps(prosody_dict, indent=2)}\n```")

        if config_id in ("B1", "P3", "P5") and rag_context:
            sections.append(rag_context)

        if config_id == "P5" and lora_result is not None:
            lora_payload = lora_result.model_dump()
            sections.append(
                "### Calibrated Acoustic Model Reference (PEFT/LoRA Scorer)\n"
                "Use this acoustic calibration anchor to prevent score inflation while ensuring final justification matches the rubric:\n"
                f"```json\n{json.dumps(lora_payload, indent=2)}\n```"
            )

    sections.append(f"### Required Output Format\n{OUTPUT_JSON_GUIDE}")
    return "\n\n".join(sections)
