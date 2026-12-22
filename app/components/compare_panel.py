"""Streamlit panel: BEFORE vs AFTER evidence filtering.

Left column shows every word the acoustic stage flagged (raw output). Right
column shows what survives filtering and is sent to the LLM. Reads a plain
view-model dict; every key is optional so `{}` renders without raising.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

WARN_RATIO = 0.4
MISSING = "—"

RAW_COLUMNS = ["Từ", "Thời điểm", "Chuẩn", "Nói ra", "Loại lỗi", "Edit ratio"]


def _rows(value: Any) -> list[dict]:
    if not isinstance(value, (list, tuple)):
        return []
    return [r for r in value if isinstance(r, dict)]


def _phones(ipa: Any) -> list[str]:
    return ipa.split() if isinstance(ipa, str) else []


def _is_final_phone_missing(row: dict) -> bool:
    """Spoken form is at least one phone shorter and drops the last canonical phone."""
    canonical = _phones(row.get("canonical_ipa"))
    spoken = _phones(row.get("spoken_ipa"))
    if not canonical or len(canonical) - len(spoken) < 1:
        return False
    return canonical[-1] not in spoken


def _pattern_words(patterns: list[dict]) -> set[str]:
    words: set[str] = set()
    for p in patterns:
        for w in p.get("words") or []:
            if isinstance(w, str):
                words.add(w)
    return words


def summarize_filtering(vm: dict) -> dict:
    """Counts for the before/after comparison. Pure Python, no Streamlit."""
    vm = vm if isinstance(vm, dict) else {}
    raw = _rows(vm.get("raw_flagged"))
    patterns = _rows(vm.get("patterns"))
    review = _rows(vm.get("review"))

    total = len(raw)
    confirmed_words = len(_pattern_words(patterns))
    review_words = len(review)
    return {
        "total": total,
        "confirmed_words": confirmed_words,
        "review_words": review_words,
        "dropped": max(0, total - confirmed_words - review_words),
        "final_phone_missing": sum(1 for r in raw if _is_final_phone_missing(r)),
    }


def _fmt_num(value: Any, digits: int = 2) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{digits}f}"
    return MISSING


def _raw_frame(raw: list[dict]) -> pd.DataFrame:
    records = []
    for r in raw:
        start, end = r.get("start_sec"), r.get("end_sec")
        when = f"{_fmt_num(start)}–{_fmt_num(end)}s" if start is not None or end is not None else MISSING
        records.append(
            {
                "Từ": r.get("word") or MISSING,
                "Thời điểm": when,
                "Chuẩn": r.get("canonical_ipa") or MISSING,
                "Nói ra": r.get("spoken_ipa") or MISSING,
                "Loại lỗi": r.get("error_type") or MISSING,
                "Edit ratio": _fmt_num(r.get("phone_edit_ratio")),
            }
        )
    return pd.DataFrame(records, columns=RAW_COLUMNS)


def render_compare_panel(vm: dict) -> None:
    vm = vm if isinstance(vm, dict) else {}
    raw = _rows(vm.get("raw_flagged"))
    patterns = _rows(vm.get("patterns"))
    summary = summarize_filtering(vm)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Trước khi lọc (đầu ra thô)")
        st.caption(f"{summary['total']} từ bị gắn cờ bởi tầng âm học")
        st.dataframe(_raw_frame(raw), hide_index=True)
        total = summary["total"]
        n = summary["final_phone_missing"]
        if total and n / total >= WARN_RATIO:
            st.warning(f"{n}/{total} từ bị gắn cờ mất âm cuối: nhiều khả năng do cắt khung từ, cần lọc")

    with col_right:
        st.subheader("Sau khi lọc (bằng chứng gửi cho LLM)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mẫu lỗi xác nhận", len(patterns))
        m2.metric("Từ nên nghe lại", summary["review_words"])
        m3.metric("Từ bị loại/hạ cấp", summary["dropped"])

        for p in patterns:
            pid = p.get("id") or MISSING
            title = p.get("title_vi") or p.get("pattern") or MISSING
            occ = p.get("occurrences", 0)
            st.markdown(f"- {pid} · {title} ({occ} lần)")
