"""Streamlit panel showing whether the LLM examiner's answer passed post-check.

`render_postcheck_panel(vm)` reads only `vm["postcheck"]` and uses `.get` everywhere,
so a partial or empty dict renders without raising.
"""
from __future__ import annotations

from typing import Any

import streamlit as st

_BACKEND_LABELS = {
    "deterministic_fallback": "Quy tắc cục bộ (không gọi LLM)",
}

_VIOLATION_LABELS = {
    "invalid_evidence_ids": "ID bằng chứng không tồn tại",
    "unknown_timestamps_in_feedback": "Mốc thời gian không có trong thẻ bằng chứng",
    "unknown_words_in_feedback": "Từ không có trong thẻ bằng chứng",
    "anchor_leak": "Sao chép từ mẫu anchor",
    "band_out_of_range": "Band ngoài khoảng cho phép",
    "review_claimed_as_error": "Gợi ý nghe lại bị diễn đạt như lỗi",
    "speed_comment_in_feedback": "Nhận xét về tốc độ nói (ngoài tiêu chí Pronunciation)",
    "unknown_rag_doc_id": "Trích dẫn mã tài liệu RAG không tồn tại",
    "missing_rag_grounding": "Chưa trích dẫn tài liệu RAG đã truy xuất",
    "schema_error": "Sai định dạng JSON",
    "invalid_json": "Sai định dạng JSON",
}

_UNKNOWN_VIOLATION_LABEL = "Vi phạm khác"


def _as_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, (str, bytes)):
        return [str(value)]
    try:
        return [str(item) for item in value]
    except TypeError:
        return [str(value)]


def _violation_label(raw: str) -> str:
    prefix = raw.split(":", 1)[0].strip()
    return _VIOLATION_LABELS.get(prefix, _UNKNOWN_VIOLATION_LABEL)


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _render_status(passed_first_try: bool, retries: int, final_violations: list[str]) -> None:
    if final_violations:
        lines = [
            f"- {_violation_label(v)}: `{v}`" for v in final_violations
        ]
        st.error(
            "Câu trả lời vẫn không qua kiểm tra hậu kỳ sau khi sửa. Vi phạm còn lại:\n"
            + "\n".join(lines)
        )
    elif passed_first_try:
        st.success("Đạt kiểm tra hậu kỳ ngay lần đầu")
    else:
        st.warning(f"Đã tự sửa sau {retries} lần thử lại")


def _render_metrics(backend: str, latency_sec: float, retries: int, band_clamped: bool) -> None:
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Backend", _BACKEND_LABELS.get(backend, backend or "—"))
    col_b.metric("Độ trễ (s)", f"{latency_sec:.2f}")
    col_c.metric("Số lần thử lại", retries)
    col_d.metric("Band bị kẹp", "Có" if band_clamped else "Không")


def _render_first_attempt_violations(violations: list[str]) -> None:
    with st.expander("Chi tiết vi phạm lần đầu"):
        if not violations:
            st.caption("Không có vi phạm ở lần thử đầu tiên.")
            return
        for raw in violations:
            st.markdown(f"**{_violation_label(raw)}**")
            st.code(raw, language=None)


def _render_anchor_ids(anchor_ids: list[str], rag_source: str = "") -> None:
    shown = ", ".join(anchor_ids) if anchor_ids else "không có"
    suffix = f" · Nguồn RAG: `{rag_source}`" if rag_source else ""
    st.caption(f"Mẫu tham chiếu văn phong: {shown}{suffix}")


def render_postcheck_panel(vm: dict) -> None:
    postcheck = (vm or {}).get("postcheck") or {}
    if not postcheck:
        st.info("Chưa có dữ liệu kiểm tra hậu kỳ.")
        return

    backend = str(postcheck.get("backend") or "")
    rag_source = str(postcheck.get("rag_source") or "")
    passed_first_try = bool(postcheck.get("passed_first_try", False))
    retries = _as_int(postcheck.get("retries"))
    violations = _as_list(postcheck.get("violations"))
    final_violations = _as_list(postcheck.get("final_violations"))
    latency_sec = _as_float(postcheck.get("latency_sec"))
    anchor_ids = _as_list(postcheck.get("anchor_ids"))
    band_clamped = bool(postcheck.get("band_clamped", False))

    _render_status(passed_first_try, retries, final_violations)
    _render_metrics(backend, latency_sec, retries, band_clamped)
    _render_first_attempt_violations(violations)
    _render_anchor_ids(anchor_ids, rag_source)
