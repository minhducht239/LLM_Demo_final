"""Vietnamese coaching based on selected word-level acoustic evidence."""

from __future__ import annotations

from collections.abc import Sequence
from http.client import HTTPConnection, HTTPException
import json

from src.schemas import WordPronunciationDetail


_MODEL = "qwen2.5:7b-instruct"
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


def _ollama_practice(issues: Sequence[WordPronunciationDetail]) -> list[str] | None:
    choices = [_PRACTICE[issue.error_type] for issue in issues]
    evidence = {
        str(index): {
            "word": issue.word,
            "start_sec": issue.start_sec,
            "end_sec": issue.end_sec,
            "expected_ipa": issue.canonical_ipa,
            "observed_ipa": issue.spoken_ipa,
            "error_type": issue.error_type,
            "error_detail": issue.error_detail,
        }
        for index, issue in enumerate(issues)
    }
    properties = {
        str(index): {"type": "string", "enum": options}
        for index, options in enumerate(choices)
    }
    request = {
        "model": _MODEL,
        "system": (
            "Bạn hướng dẫn người Việt luyện phát âm tiếng Anh. Với mỗi mục bằng chứng, "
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
    connection = HTTPConnection("127.0.0.1", 11434, timeout=75)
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
    practice = [selected[str(index)] for index in range(len(issues))]
    if any(sentence not in options for sentence, options in zip(practice, choices)):
        return None
    return practice


def generate_feedback(issues: Sequence[WordPronunciationDetail]) -> str:
    """Return coaching for the most salient detected differences in the clip."""
    focus = sorted(
        (issue for issue in issues if issue.error_type in _PRACTICE),
        key=lambda issue: (-_SEVERITY[issue.severity], issue.start_sec),
    )[:3]
    if not focus:
        return "Chưa ghi nhận khác biệt phát âm ở mức từ có đủ bằng chứng để góp ý."

    practice = _ollama_practice(focus)
    if practice is None:
        practice = [_PRACTICE[issue.error_type][0] for issue in focus]

    feedback = []
    for issue, sentence in zip(focus, practice):
        observed = f"[{issue.spoken_ipa}]" if issue.spoken_ipa else "∅"
        feedback.append(
            f"{issue.word} ({issue.start_sec:.2f}–{issue.end_sec:.2f} giây). "
            f"Phiên âm mục tiêu /{issue.canonical_ipa}/, quan sát {observed}. {sentence}"
        )
    return "\n\n".join(feedback)
