"""B3 — Model-Agnostic IELTS Pronunciation LLM Examiner with B4 Post-Check & Retry.

Implements llm-examiner-strategy.md §7–§8:
  - Fixed XML User Prompt order:
      <rubric> -> <prosody_guide> -> <pattern_notes> -> <anchor_examples> -> <candidate_report> -> <task>
  - Evaluates all 6 IELTS Pronunciation key indicators
  - Backend priority: explicit callable / Ollama / local HF Qwen2.5 / Groq API / deterministic fallback
  - Automatic B4 Python Post-Check with 1 retry at temperature=0.0 + safe sanitization
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException
import json
import os
import socket
import time
from typing import Callable

from src.llm.evidence_card import EvidenceCard
from src.llm.validate import (
    IELTSExaminerOutput,
    IndicatorAssessmentItem,
    PriorityPatternItem,
    validate_examiner_output,
)
from src.rag.retriever import DeterministicIELTSRetriever


SYSTEM_PROMPT = """Bạn là giám khảo IELTS chuyên đánh giá DUY NHẤT tiêu chí Pronunciation (Band 1–9), theo nguyên tắc L1-agnostic: giọng vùng miền (accent) KHÔNG bị trừ điểm nếu không làm suy giảm độ dễ hiểu (intelligibility).

QUY TẮC BẮT BUỘC:
1. Quy tắc bằng chứng âm học: CHỈ ĐƯỢC kết luận lỗi từ mục CONFIRMED_PATTERNS và tham chiếu bằng mã ID (P1, P2...). Mục REVIEW_ONLY chỉ được gợi ý người học "nên nghe lại", TUYỆT ĐỐI KHÔNG khẳng định là lỗi. KHÔNG suy diễn lỗi phát âm từ từ vựng/ngữ pháp. KHÔNG nhận xét, khen hay chê về tốc độ nói (nhanh/chậm, WPM, sps, từ/phút, âm tiết/giây) vì tốc độ nói không thuộc tiêu chí Pronunciation.
2. Quy tắc tài liệu RAG: Khi có khối <rag_references> (các tài liệu <doc id="D1">...</doc>), hãy đối chiếu tiêu chí Band và hướng dẫn giám khảo từ <rag_references>, đồng thời trích dẫn bằng đúng mã doc_id (D1, D2...) trong trường doc_ids và rag_citations. CẤM bịa mã doc_id ngoài danh sách đã cung cấp và KHÔNG chép ví dụ trong tài liệu làm lỗi của thí sinh.
3. Quy tắc anchor: <anchor_examples> chỉ để học cấu trúc và mức độ khắt khe của giám khảo. CẤM sao chép câu chữ, từ khóa, timestamp hoặc IPA từ <anchor_examples>.
4. Quy tắc điểm: pronunciation_band PHẢI là bội số 0.5 nằm trong khoảng gợi ý ±0.5 của SCORE_ANCHOR. Nếu lệch khỏi tâm khoảng, phải nêu rõ key indicator nào là lý do.
5. Ngôn ngữ: Viết nhận xét bằng tiếng Việt tự nhiên, giữ nguyên ký hiệu IPA gốc.
6. Đầu ra: Trả về DUY NHẤT 1 đối tượng JSON hợp lệ đúng lược đồ yêu cầu, không kèm lời giải thích ngoài JSON."""


def build_task_instructions(has_rag_refs: bool = False) -> str:
    if has_rag_refs:
        rag_step = (
            '2. Đối chiếu với các tài liệu trong <rag_references> (mã D1..Dk) để chọn pronunciation_band '
            'phù hợp nhất trong khoảng gợi ý của SCORE_ANCHOR; gắn mã doc_ids vào indicator_assessment '
            'và liệt kê 2–4 trích dẫn ngắn trong rag_citations (chỉ dùng đúng mã D1..Dk có trong <rag_references>).'
        )
        doc_ids_field = ', "doc_ids": ["D1"]'
        rag_cit_block = (
            '  "rag_citations": [\n'
            '    {"doc_id": "D1", "supports": "Tiêu chí Band đối chiếu ngắn gọn"}\n'
            '  ],\n'
        )
    else:
        rag_step = (
            '2. Đối chiếu với 3 mức trong <rubric> để chọn pronunciation_band '
            'phù hợp nhất trong khoảng gợi ý của SCORE_ANCHOR.'
        )
        doc_ids_field = ""
        rag_cit_block = ""

    return f"""<task>
Thực hiện theo đúng 4 bước:
1. Đánh giá từng trong 6 key indicators (range_of_features, control, stress_rhythm_intonation, chunking, intelligibility, l1_accent_effect): chỉ viện dẫn mã ID từ CONFIRMED_PATTERNS hoặc chỉ số PROSODY; nếu thiếu dữ liệu ghi status="insufficient_data".
{rag_step}
3. Chọn 1–3 mẫu ưu tiên luyện trong priority_patterns theo functional load (nếu CONFIRMED_PATTERNS rỗng thì trả về []).
4. Viết feedback_vi (110–180 từ, văn phong giám khảo IELTS) và 2–3 practice_drills dựa vào <pattern_notes>.

Trả về DUY NHẤT 1 đối tượng JSON theo đúng cấu trúc:
{{
  "pronunciation_band": 6.5,
  "band_range_used": [6.0, 7.0],
  "indicator_assessment": [
    {{"indicator": "range_of_features", "evidence_ids": []{doc_ids_field}, "judgement": "...", "status": "assessed"}},
    {{"indicator": "control", "evidence_ids": ["P1"]{doc_ids_field}, "judgement": "...", "status": "assessed"}},
    {{"indicator": "stress_rhythm_intonation", "evidence_ids": []{doc_ids_field}, "judgement": "...", "status": "assessed"}},
    {{"indicator": "chunking", "evidence_ids": []{doc_ids_field}, "judgement": "...", "status": "assessed"}},
    {{"indicator": "intelligibility", "evidence_ids": ["P1"]{doc_ids_field}, "judgement": "...", "status": "assessed"}},
    {{"indicator": "l1_accent_effect", "evidence_ids": []{doc_ids_field}, "judgement": "...", "status": "assessed"}}
  ],
  "rubric_justification": "2-3 câu nối bằng chứng với tiêu chí IELTS",
{rag_cit_block}  "priority_patterns": [{{"id": "P1", "why": "..."}}],
  "review_suggestions": ["từ mốc_giây"],
  "feedback_vi": "Nhận xét tiếng Việt kiểu giám khảo, chỉ nhắc mã ID và số liệu có trong candidate_report",
  "practice_drills": ["Bài luyện 1", "Bài luyện 2"]
}}
</task>"""


TASK_INSTRUCTIONS = build_task_instructions(has_rag_refs=False)


@dataclass
class ExaminerRunMeta:
    output: IELTSExaminerOutput
    backend_used: str
    passed_first_try: bool
    retries_used: int
    violations_first_try: list[str] = field(default_factory=list)
    final_violations: list[str] = field(default_factory=list)
    latency_sec: float = 0.0
    selected_anchor_ids: list[str] = field(default_factory=list)
    rag_docs: list[dict] = field(default_factory=list)
    rag_source: str = "local_kb"
    user_prompt: str = ""


def build_examiner_user_prompt(card: EvidenceCard, retrieved: dict) -> str:
    """Assemble XML user prompt (candidate_report placed right before task)."""
    rag_xml = retrieved.get("rag_references_xml", "")
    has_rag = bool(rag_xml)
    blocks = [
        rag_xml if has_rag else retrieved.get("rubric_xml", ""),
        retrieved["prosody_guide_xml"],
        retrieved["pattern_notes_xml"],
        retrieved["anchor_examples_xml"],
        card.rendered_xml,
        build_task_instructions(has_rag_refs=has_rag),
    ]
    return "\n\n".join(b for b in blocks if b)


def _call_ollama(system_prompt: str, user_prompt: str, model: str = "qwen2.5:7b-instruct", temperature: float = 0.0) -> str | None:
    # Fast port check (2s) so offline mode never blocks, then generous 90s timeout for generation.
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=2):
            pass
    except OSError:
        return None

    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature, "num_ctx": 4096, "num_predict": 900},
    }
    conn = HTTPConnection("127.0.0.1", 11434, timeout=90)
    try:
        conn.request(
            "POST",
            "/api/generate",
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        data = json.loads(resp.read(262_144))
        return str(data.get("response", ""))
    except (OSError, HTTPException, ValueError):
        return None
    finally:
        conn.close()


_LOCAL_HF_CACHE: dict = {}


def _call_local_hf(
    system_prompt: str,
    user_prompt: str,
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    temperature: float = 0.0,
) -> str | None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_id not in _LOCAL_HF_CACHE:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            tok = AutoTokenizer.from_pretrained(model_id)
            mod = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map=device if device == "cuda" else None,
            ).eval()
            _LOCAL_HF_CACHE[model_id] = (tok, mod)

        tokenizer, model = _LOCAL_HF_CACHE[model_id]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        kwargs = {"max_new_tokens": 850, "pad_token_id": tokenizer.eos_token_id}
        if temperature > 0.0:
            kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            kwargs["do_sample"] = False
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **kwargs)
        return tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    except Exception:
        return None


def _call_groq_api(system_prompt: str, user_prompt: str, model: str = "openai/gpt-oss-120b", temperature: float = 0.0) -> str | None:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content or ""
    except Exception:
        return None


def _deterministic_fallback_output(card: EvidenceCard, retriever: DeterministicIELTSRetriever) -> IELTSExaminerOutput:
    """Guaranteed grounded fallback matching IELTSExaminerOutput if all LLM backends are offline."""
    pat_ids = [cp.pattern_id for cp in card.confirmed_patterns]
    notes_map = retriever.pattern_notes.get("patterns", {})

    indicators = [
        IndicatorAssessmentItem(
            indicator="range_of_features",
            evidence_ids=pat_ids[:2],
            judgement="Thể hiện được các đặc trưng ngữ âm cơ bản ở mức phù hợp khoảng band gợi ý.",
            status="assessed",
        ),
        IndicatorAssessmentItem(
            indicator="control",
            evidence_ids=pat_ids[:2],
            judgement=(
                f"Ghi nhận {len(card.confirmed_patterns)} mẫu sai lệch lặp lại ({', '.join(pat_ids)}) trên từ nội dung."
                if pat_ids
                else "Không ghi nhận mẫu lỗi âm vị hệ thống nổi bật."
            ),
            status="assessed",
        ),
        IndicatorAssessmentItem(
            indicator="stress_rhythm_intonation",
            evidence_ids=[],
            judgement=f"Ngữ điệu & nhịp (Praat): {card.prosody_conclusion_vi}.",
            status="assessed",
        ),
        IndicatorAssessmentItem(
            indicator="chunking",
            evidence_ids=[],
            judgement=card.prosody_summary_lines[0] if card.prosody_summary_lines else "Ngắt nghỉ ở mức trung bình.",
            status="assessed",
        ),
        IndicatorAssessmentItem(
            indicator="intelligibility",
            evidence_ids=pat_ids[:1],
            judgement="Nhìn chung người nghe nắm được ý chính; cần lưu ý các mẫu ưu tiên để tăng độ sắc nét.",
            status="assessed",
        ),
        IndicatorAssessmentItem(
            indicator="l1_accent_effect",
            evidence_ids=[],
            judgement="Dấu ấn giọng L1 không được trừ điểm nếu không làm giảm độ dễ hiểu.",
            status="assessed",
        ),
    ]

    priorities: list[PriorityPatternItem] = []
    drills: list[str] = []
    for cp in card.confirmed_patterns[:3]:
        note = notes_map.get(cp.error_pattern) or notes_map.get("multi_phone") or {}
        priorities.append(
            PriorityPatternItem(
                id=cp.pattern_id,
                why=f"{note.get('title_vi', cp.error_pattern)} (lặp {cp.occurrences} lần, functional_load={cp.functional_load}).",
            )
        )
        if note.get("practice_sentences"):
            drills.append(note["practice_sentences"][0])

    if not drills:
        drills = ["Đọc chậm các từ nội dung đa âm tiết theo phiên âm mục tiêu rồi ghép vào câu tự nhiên."]

    reviews = [f"{r['word']} {r['start_sec']:.2f}s" for r in card.review_only[:3]]
    pat_text = (
        f"Các mẫu lỗi đã xác nhận cần ưu tiên gồm {', '.join(pat_ids)}."
        if pat_ids
        else "Chưa ghi nhận mẫu lỗi âm vị nào lặp lại rõ nét."
    )
    feedback = (
        f"Dựa trên bằng chứng âm học, phần phát âm ước lượng quanh Band {card.band_center:.1f} "
        f"(khoảng gợi ý {card.suggested_band_range[0]:.1f}–{card.suggested_band_range[1]:.1f}, chưa hiệu chỉnh trên giám khảo người). "
        f"{pat_text} Về ngữ điệu và nhịp nói: {card.prosody_conclusion_vi}."
    )
    return IELTSExaminerOutput(
        pronunciation_band=card.band_center,
        band_range_used=card.suggested_band_range,
        indicator_assessment=indicators,
        rubric_justification=f"Band {card.band_center:.1f} bám sát SCORE_ANCHOR ({card.suggested_band_range[0]:.1f}–{card.suggested_band_range[1]:.1f}) và phản ánh mức kiểm soát âm vị cùng nhịp ngắt nghỉ đo được.",
        priority_patterns=priorities,
        review_suggestions=reviews,
        feedback_vi=feedback,
        practice_drills=drills,
    )


def _remaining_violations(
    output: IELTSExaminerOutput,
    card: EvidenceCard,
    forbidden: list[str],
    allowed_doc_ids: list[str] = (),
) -> list[str]:
    """Violations still present in an (already sanitized) output, re-validated without sanitizing."""
    return validate_examiner_output(
        output.model_dump(),
        card,
        forbidden,
        allowed_doc_ids=allowed_doc_ids,
        sanitize=False,
    ).violations


class IELTSLLMExaminer:
    """Model-agnostic IELTS Pronunciation Examiner (B2 + B3 + B4)."""

    def __init__(
        self,
        retriever: DeterministicIELTSRetriever | None = None,
        *,
        backend: str = "auto",  # "auto" | "ollama" | "hf" | "groq" | "fallback"
        model_name: str | None = None,
        llm_fn: Callable[[str, str, float], str] | None = None,
        use_qdrant_rag: bool | str = "auto",  # "auto" | True | False
    ):
        self.retriever = retriever or DeterministicIELTSRetriever()
        self.backend = backend
        self.model_name = model_name
        self.llm_fn = llm_fn
        self.use_qdrant_rag = use_qdrant_rag

    def _should_use_qdrant(self) -> bool:
        if isinstance(self.use_qdrant_rag, bool):
            return self.use_qdrant_rag
        return self.backend != "fallback" and self.llm_fn is None

    def _invoke(self, system_prompt: str, user_prompt: str, temperature: float) -> tuple[str | None, str]:
        if self.llm_fn is not None:
            return self.llm_fn(system_prompt, user_prompt, temperature), "custom"
        if self.backend == "fallback":
            return None, "deterministic_fallback"
        if self.backend in ("auto", "groq"):
            groq_model = self.model_name or "openai/gpt-oss-120b"
            out = _call_groq_api(system_prompt, user_prompt, model=groq_model, temperature=temperature)
            if out:
                return out, f"groq:{groq_model}"
        if self.backend in ("auto", "ollama"):
            out = _call_ollama(system_prompt, user_prompt, model=self.model_name or "qwen2.5:7b-instruct", temperature=temperature)
            if out:
                return out, f"ollama:{self.model_name or 'qwen2.5:7b-instruct'}"
        if self.backend in ("auto", "hf"):
            hf_model = self.model_name or "Qwen/Qwen2.5-1.5B-Instruct"
            out = _call_local_hf(system_prompt, user_prompt, model_id=hf_model, temperature=temperature)
            if out:
                return out, f"hf:{hf_model}"
        return None, "deterministic_fallback"

    def examine(self, card: EvidenceCard, *, temperature: float = 0.0) -> ExaminerRunMeta:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve_blocks(card, use_qdrant=self._should_use_qdrant())
        user_prompt = build_examiner_user_prompt(card, retrieved)
        forbidden = retrieved["anchor_forbidden_texts"]
        rag_docs = retrieved.get("rag_docs", [])
        rag_source = retrieved.get("rag_source", "local_kb")
        allowed_doc_ids = [d["doc_id"] for d in rag_docs]

        raw, used_backend = self._invoke(SYSTEM_PROMPT, user_prompt, temperature=temperature)
        if raw is None:
            fb = _deterministic_fallback_output(card, self.retriever)
            return ExaminerRunMeta(
                output=fb,
                backend_used="deterministic_fallback",
                passed_first_try=True,
                retries_used=0,
                latency_sec=round(time.perf_counter() - t0, 3),
                selected_anchor_ids=retrieved["selected_anchor_ids"],
                rag_docs=rag_docs,
                rag_source=rag_source,
                user_prompt=user_prompt,
            )

        check1 = validate_examiner_output(
            raw, card, forbidden, allowed_doc_ids=allowed_doc_ids, sanitize=False
        )
        if check1.valid and check1.output is not None:
            return ExaminerRunMeta(
                output=check1.output,
                backend_used=used_backend,
                passed_first_try=True,
                retries_used=0,
                latency_sec=round(time.perf_counter() - t0, 3),
                selected_anchor_ids=retrieved["selected_anchor_ids"],
                rag_docs=rag_docs,
                rag_source=rag_source,
                user_prompt=user_prompt,
            )

        # Retry once at temperature=0.0 with explicit violation feedback (§8)
        retry_prompt = (
            user_prompt
            + "\n\n<post_check_feedback>\n"
            + "Đầu ra trước vi phạm các quy tắc sau, hãy sửa triệt để và chỉ trả về JSON hợp lệ:\n- "
            + "\n- ".join(check1.violations)
            + "\n</post_check_feedback>"
        )
        raw2, _ = self._invoke(SYSTEM_PROMPT, retry_prompt, temperature=0.0)
        if raw2 is not None:
            check2 = validate_examiner_output(
                raw2, card, forbidden, allowed_doc_ids=allowed_doc_ids, sanitize=True
            )
            if check2.output is not None:
                remaining = _remaining_violations(check2.output, card, forbidden, allowed_doc_ids)
                if any(v.startswith("anchor_leak") for v in remaining):
                    fb = _deterministic_fallback_output(card, self.retriever)
                    return ExaminerRunMeta(
                        output=fb,
                        backend_used=f"{used_backend}->deterministic_fallback",
                        passed_first_try=False,
                        retries_used=1,
                        violations_first_try=check1.violations,
                        final_violations=[],
                        latency_sec=round(time.perf_counter() - t0, 3),
                        selected_anchor_ids=retrieved["selected_anchor_ids"],
                        rag_docs=rag_docs,
                        rag_source=rag_source,
                        user_prompt=user_prompt,
                    )
                return ExaminerRunMeta(
                    output=check2.output,
                    backend_used=used_backend,
                    passed_first_try=False,
                    retries_used=1,
                    violations_first_try=check1.violations,
                    final_violations=remaining,
                    latency_sec=round(time.perf_counter() - t0, 3),
                    selected_anchor_ids=retrieved["selected_anchor_ids"],
                    rag_docs=rag_docs,
                    rag_source=rag_source,
                    user_prompt=user_prompt,
                )

        # Final safety net: sanitize attempt 1 if parseable, else deterministic fallback
        sanitized1 = validate_examiner_output(
            raw, card, forbidden, allowed_doc_ids=allowed_doc_ids, sanitize=True
        )
        final_out = sanitized1.output if sanitized1.output is not None else _deterministic_fallback_output(card, self.retriever)
        return ExaminerRunMeta(
            output=final_out,
            backend_used=used_backend,
            passed_first_try=False,
            retries_used=1,
            violations_first_try=check1.violations,
            final_violations=_remaining_violations(final_out, card, forbidden, allowed_doc_ids),
            latency_sec=round(time.perf_counter() - t0, 3),
            selected_anchor_ids=retrieved["selected_anchor_ids"],
            rag_docs=rag_docs,
            rag_source=rag_source,
            user_prompt=user_prompt,
        )
