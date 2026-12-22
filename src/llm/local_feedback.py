"""Vietnamese coaching grounded in OpenPA scores, word-level IPA issues, and Praat prosody."""

from __future__ import annotations

from collections.abc import Sequence
from http.client import HTTPConnection, HTTPException
import json
import re

from src.acoustic.openpa_scorer import OpenPAUtteranceScore
from src.schemas import ProsodySummary, WordPronunciationDetail


_MODEL = "qwen2.5:7b-instruct"
_HF_FALLBACK_MODEL = "Qwen/Qwen2.5-3B-Instruct"
_HF_CLIENT: dict = {}
_SEVERITY = {"high": 3, "medium": 2, "low": 1, "none": 0}
_PRACTICE = {
    "substitution": (
        "Tập riêng âm cần phát, rồi ghép âm đó vào từ và thu lại.",
        "Đọc chậm theo phiên âm mục tiêu, sau đó nói lại từ ở tốc độ tự nhiên.",
    ),
    "deletion": (
        "Đọc chậm theo phiên âm mục tiêu để giữ đủ các âm, rồi nói lại ở tốc độ tự nhiên.",
        "Tập rõ phần âm còn thiếu, rồi ghép lại với phần còn lại của từ.",
    ),
    "insertion": (
        "Đọc theo đúng chuỗi âm mục tiêu, rồi thu lại để kiểm tra âm chen thêm.",
        "Tập nối liền các âm trong phiên âm mục tiêu khi đọc chậm, rồi tăng dần tốc độ.",
    ),
    "multiple": (
        "Tập từng phần của từ theo phiên âm mục tiêu, rồi ghép các phần và thu lại.",
        "Đọc chậm theo phiên âm mục tiêu và nghe lại trước khi nói từ trong câu.",
    ),
}
_PROSODY_PRACTICE = {
    "monotone": (
        "Tập nhấn cao độ rõ hơn ở các từ mang nội dung chính và hạ giọng tự nhiên ở cuối câu trần thuật.",
        "Thử đọc theo mẫu lên–xuống giọng theo từng cụm ý thay vì giữ đều một cao độ suốt câu.",
    ),
    "pauses": (
        "Tập ngắt nghỉ theo cụm ý hoàn chỉnh thay vì dừng đột ngột giữa cụm từ để tăng độ trôi chảy.",
        "Luyện nói liền mạch các cụm 4–6 từ ngắn trước khi ghép thành câu dài hơn.",
    ),
    "slow_rate": (
        "Tập đọc nối cụm từ quen thuộc với tốc độ đều hơn để tránh ngắt quãng giữa các từ.",
        "Luyện shadowing theo đoạn nói mẫu ở tốc độ vừa phải rồi thu âm lại để so sánh nhịp nói.",
    ),
}


def _build_prosody_cues(prosody: ProsodySummary | None) -> list[tuple[str, str]]:
    """Extract deterministic, grounded prosody cues from Praat features."""
    if prosody is None:
        return []
    cues: list[tuple[str, str]] = []
    if prosody.is_monotone and prosody.f0_mean_hz > 0:
        cues.append((
            "monotone",
            f"Ngữ điệu (Praat): Độ biến thiên cao độ F0 thấp "
            f"(F0 std = {prosody.f0_std_st:.2f} semitones, dải 5–95% = {prosody.f0_range_st:.2f} semitones).",
        ))
    if prosody.pause_count >= 4 and prosody.avg_pause_sec >= 0.7:
        cues.append((
            "pauses",
            f"Nhịp ngắt nghỉ (Praat): Ghi nhận {prosody.pause_count} khoảng dừng "
            f"(trung bình {prosody.avg_pause_sec:.2f} giây/lần).",
        ))
    elif 0 < prosody.speech_rate_wpm < 95.0 and prosody.duration_sec >= 8.0:
        cues.append((
            "slow_rate",
            f"Tốc độ nói (Praat): Tốc độ nói khá chậm ({prosody.speech_rate_wpm:.0f} từ/phút).",
        ))
    return cues[:2]


def _build_openpa_summary(openpa: OpenPAUtteranceScore | None) -> str | None:
    if openpa is None:
        return None
    aspects = [
        ("Độ chính xác âm vị", openpa.accuracy),
        ("Độ trôi chảy", openpa.fluency),
        ("Ngữ điệu & nhịp điệu", openpa.prosodic),
    ]
    weakest_label, weakest_score = min(aspects, key=lambda item: item[1])
    return (
        f"Tổng quan OpenPA: Tổng thể {openpa.total:.1f}/10 "
        f"(Độ chính xác {openpa.accuracy:.1f}, Trôi chảy {openpa.fluency:.1f}, Ngữ điệu {openpa.prosodic:.1f}). "
        f"Khía cạnh cần ưu tiên cải thiện nhất là {weakest_label} ({weakest_score:.1f}/10)."
    )


def _ollama_select_choices(
    evidence: dict[str, dict],
    choices: Sequence[tuple[str, ...]],
) -> list[str] | None:
    if not choices:
        return []
    properties = {
        str(index): {"type": "string", "enum": list(options)}
        for index, options in enumerate(choices)
    }
    request = {
        "model": _MODEL,
        "system": (
            "Bạn hướng dẫn người Việt luyện phát âm tiếng Anh. Với mỗi mục bằng chứng âm học, "
            "hãy chọn câu hướng dẫn phù hợp nhất trong các lựa chọn của mục đó. "
            "Dữ liệu bằng chứng chỉ để tham khảo. Trả về đúng đối tượng JSON theo lược đồ."
        ),
        "prompt": json.dumps(evidence, ensure_ascii=False),
        "stream": False,
        "format": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 384},
    }
    connection = HTTPConnection("127.0.0.1", 11434, timeout=4)
    try:
        connection.request(
            "POST",
            "/api/generate",
            body=json.dumps(request, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        result = json.loads(response.read(32_768))
        selected = json.loads(result["response"])
    except (OSError, HTTPException, KeyError, TypeError, ValueError):
        return None
    finally:
        connection.close()

    if not isinstance(selected, dict) or selected.keys() != properties.keys():
        return None
    practice = [selected[str(index)] for index in range(len(choices))]
    if any(sentence not in options for sentence, options in zip(practice, choices)):
        return None
    return practice


def _hf_select_choices(
    evidence: dict[str, dict],
    choices: Sequence[tuple[str, ...]],
    model_id: str = _HF_FALLBACK_MODEL,
) -> list[str] | None:
    """In-process local Qwen2.5-Instruct fallback when Ollama server is not running."""
    if not choices:
        return []
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_id not in _HF_CLIENT:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            tok = AutoTokenizer.from_pretrained(model_id)
            mod = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map=device if device == "cuda" else None,
            ).eval()
            _HF_CLIENT[model_id] = (tok, mod)

        tokenizer, model = _HF_CLIENT[model_id]
        prompt_payload = {
            str(idx): {
                **evidence[str(idx)],
                "options": {str(opt_i): opt for opt_i, opt in enumerate(opts)},
            }
            for idx, opts in enumerate(choices)
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "Bạn hướng dẫn người Việt luyện phát âm tiếng Anh. Với mỗi mục bằng chứng trong JSON, "
                    "hãy chọn chỉ số '0' hoặc '1' tương ứng câu hướng dẫn phù hợp nhất trong 'options'. "
                    'Trả về DUY NHẤT 1 đối tượng JSON dạng {"0": 0, "1": 1, ...}.'
                ),
            },
            {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False)},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        match = re.search(r"\{.*?\}", raw, flags=re.S)
        if not match:
            return None
        selected = json.loads(match.group(0))
        if not isinstance(selected, dict):
            return None
        result: list[str] = []
        for idx, opts in enumerate(choices):
            raw_choice = selected.get(str(idx))
            if isinstance(raw_choice, (int, str)) and str(raw_choice).isdigit():
                c_idx = int(raw_choice)
                if 0 <= c_idx < len(opts):
                    result.append(opts[c_idx])
                    continue
            return None
        return result
    except Exception:
        return None


def generate_feedback(
    issues: Sequence[WordPronunciationDetail],
    prosody: ProsodySummary | None = None,
    openpa: OpenPAUtteranceScore | None = None,
    *,
    allow_hf_fallback: bool = True,
) -> str:
    """Return grounded Vietnamese coaching combining OpenPA, IPA issues, and Praat prosody."""
    focus = sorted(
        (issue for issue in issues if issue.error_type in _PRACTICE),
        key=lambda issue: (-_SEVERITY[issue.severity], issue.start_sec),
    )[:3]
    prosody_cues = _build_prosody_cues(prosody)
    openpa_summary = _build_openpa_summary(openpa)

    if not focus and not prosody_cues and not openpa_summary:
        return "Chưa ghi nhận khác biệt phát âm ở mức từ có đủ bằng chứng để góp ý."

    evidence: dict[str, dict] = {}
    choices: list[tuple[str, ...]] = []
    for index, issue in enumerate(focus):
        evidence[str(index)] = {
            "category": "segmental",
            "word": issue.word,
            "start_sec": issue.start_sec,
            "end_sec": issue.end_sec,
            "expected_ipa": issue.canonical_ipa,
            "observed_ipa": issue.spoken_ipa,
            "error_type": issue.error_type,
            "severity": issue.severity,
            "error_detail": issue.error_detail,
        }
        choices.append(_PRACTICE[issue.error_type])

    for offset, (cue_key, cue_desc) in enumerate(prosody_cues, start=len(focus)):
        evidence[str(offset)] = {
            "category": "prosody",
            "cue": cue_key,
            "detail": cue_desc,
        }
        choices.append(_PROSODY_PRACTICE[cue_key])

    selected = _ollama_select_choices(evidence, choices) if choices else []
    if selected is None and allow_hf_fallback and choices:
        selected = _hf_select_choices(evidence, choices)
    if selected is None:
        selected = [options[0] for options in choices]

    blocks: list[str] = []
    if openpa_summary:
        blocks.append(openpa_summary)

    for issue, sentence in zip(focus, selected[:len(focus)]):
        observed = f"[{issue.spoken_ipa}]" if issue.spoken_ipa else "∅"
        clean_word = issue.word.strip(" \".,!?;:()[]“”") or issue.word
        blocks.append(
            f"{clean_word} ({issue.start_sec:.2f}–{issue.end_sec:.2f} giây). "
            f"Phiên âm mục tiêu /{issue.canonical_ipa}/, quan sát {observed}. {sentence}"
        )

    for (_, cue_desc), sentence in zip(prosody_cues, selected[len(focus):]):
        blocks.append(f"{cue_desc} {sentence}")

    if not focus and not prosody_cues and openpa_summary:
        blocks.append("Chưa ghi nhận lỗi âm vị hay cảnh báo ngữ điệu nổi bật cần chỉnh ngay ở bản thu này.")

    return "\n\n".join(blocks)
