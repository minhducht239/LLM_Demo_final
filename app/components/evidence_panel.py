"""Streamlit panel that shows the evidence behind a pronunciation assessment.

The panel is defensive: ``vm`` is a plain dict and every field is read with
``.get`` so missing or malformed data never raises. Audio playback is optional
and only enabled when the raw wav bytes are provided.
"""

from __future__ import annotations

import io
import re
import wave
from typing import Any

import streamlit as st

_LOAD_LABELS_VI = {"high": "Cao", "medium": "Trung bình", "low": "Thấp"}
_MAX_REVIEW_AUDIO = 5
_CONFIDENCE_THRESHOLD = 0.86


def clip_wav_bytes(
    audio_bytes: bytes | None,
    start: float,
    end: float,
    pad: float = 0.15,
) -> bytes | None:
    """Return a wav clip covering ``[start - pad, end + pad]`` seconds.

    Assumes 16-bit PCM wav input. Returns ``None`` on any error so callers can
    skip playback silently.
    """
    if not audio_bytes:
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as src:
            params = src.getparams()
            rate = src.getframerate()
            total = src.getnframes()
            lo = max(0, int((float(start) - pad) * rate))
            hi = min(total, int((float(end) + pad) * rate))
            if hi <= lo:
                return None
            src.setpos(lo)
            frames = src.readframes(hi - lo)

        out = io.BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setnchannels(params.nchannels)
            dst.setsampwidth(params.sampwidth)
            dst.setframerate(rate)
            dst.writeframes(frames)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - any decode problem means "no playback"
        return None


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _fmt_range(start: Any, end: Any) -> str:
    if _is_number(start) and _is_number(end):
        return f"{start:.2f}–{end:.2f} s"
    return "không rõ thời điểm"


def _has_timestamps(item: dict) -> bool:
    return _is_number(item.get("start_sec")) and _is_number(item.get("end_sec"))


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _pattern_rows(patterns: list) -> list[dict]:
    rows = []
    for p in patterns:
        p = _as_dict(p)
        load = _text(p.get("load")).lower()
        words = _as_list(p.get("words"))
        rows.append(
            {
                "ID": _text(p.get("id")),
                "Mẫu lỗi": _text(p.get("title_vi") or p.get("pattern")),
                "Mức ảnh hưởng": _LOAD_LABELS_VI.get(load, _text(p.get("load"))),
                "Số lần": p.get("occurrences", 0),
                "Từ": ", ".join(_text(w) for w in words),
            }
        )
    return rows


def _example_line(ex: dict) -> str:
    return (
        f"{_text(ex.get('word'))} [{_fmt_range(ex.get('start_sec'), ex.get('end_sec'))}] "
        f"/{_text(ex.get('canonical_ipa'))}/ → /{_text(ex.get('spoken_ipa'))}/"
    )


def _render_patterns(patterns: list, audio_bytes: bytes | None) -> None:
    st.subheader("Mẫu lỗi đã xác nhận")
    if not patterns:
        st.success("Không có mẫu lỗi âm vị nào được xác nhận")
        return

    st.dataframe(_pattern_rows(patterns), hide_index=True)

    for p in patterns:
        p = _as_dict(p)
        label = f"{_text(p.get('id'))} · {_text(p.get('pattern'))}"
        with st.expander(label):
            examples = [_as_dict(e) for e in _as_list(p.get("examples"))]
            if not examples:
                st.caption("Chưa có ví dụ.")
            for ex in examples:
                st.code(_example_line(ex), language=None)
                if audio_bytes is not None and _has_timestamps(ex):
                    clip = clip_wav_bytes(audio_bytes, ex["start_sec"], ex["end_sec"])
                    if clip is not None:
                        st.audio(clip, format="audio/wav")


def _render_review(review: list, audio_bytes: bytes | None) -> None:
    st.subheader("Từ nên nghe lại")
    rows = []
    for r in review:
        r = _as_dict(r)
        rows.append(
            {
                "Từ": _text(r.get("word")),
                "Thời điểm": _fmt_range(r.get("start_sec"), r.get("end_sec")),
                "Ghi chú": _text(r.get("note")),
            }
        )
    if rows:
        st.dataframe(rows, hide_index=True)
    st.caption("Tín hiệu mâu thuẫn, chưa kết luận là lỗi.")

    if audio_bytes is not None:
        played = 0
        for r in review:
            if played >= _MAX_REVIEW_AUDIO:
                break
            r = _as_dict(r)
            if not _has_timestamps(r):
                continue
            clip = clip_wav_bytes(audio_bytes, r["start_sec"], r["end_sec"])
            if clip is None:
                continue
            st.caption(_text(r.get("word")))
            st.audio(clip, format="audio/wav")
            played += 1


def _needs_asr_warning(note: str) -> bool:
    if "ASR" not in note:
        return False
    for raw in re.findall(r"\d+\.\d+", note):
        if float(raw) < _CONFIDENCE_THRESHOLD:
            return True
    return False


def _render_prosody(vm: dict) -> None:
    st.subheader("Nhịp điệu & ngắt nghỉ")
    for line in _as_list(vm.get("prosody_lines")):
        st.markdown(f"- {_text(line)}")

    conclusion = _text(vm.get("prosody_conclusion"))
    if conclusion:
        st.info(conclusion)

    note = _text(vm.get("data_quality_note"))
    if note:
        if _needs_asr_warning(note):
            st.warning(note)
        else:
            st.caption(note)


def _render_rag_references(vm: dict) -> None:
    rag_docs = [_as_dict(d) for d in _as_list(vm.get("rag_docs"))]
    rag_citations = [_as_dict(c) for c in _as_list(vm.get("rag_citations"))]
    rag_source = _text(vm.get("rag_source"))
    if not rag_docs and not rag_citations:
        return

    st.subheader("Tài liệu IELTS truy xuất từ RAG (Qdrant)")
    if rag_source:
        st.caption(f"Nguồn RAG: `{rag_source}`")

    if rag_citations:
        cit_rows = [
            {
                "Mã": _text(c.get("doc_id")),
                "Tài liệu": _text(c.get("source")),
                "Trang": c.get("page", ""),
                "Nội dung đối chiếu": _text(c.get("supports")),
            }
            for c in rag_citations
        ]
        st.dataframe(cit_rows, hide_index=True)

    for d in rag_docs:
        band_tag = f" · Band {d['band']}" if d.get("band") is not None else ""
        title = f"{_text(d.get('doc_id'))} · {_text(d.get('source'))} (tr. {d.get('page', '?')}){band_tag}"
        with st.expander(title):
            st.write(_text(d.get("text")))


def render_evidence_panel(vm: dict, audio_bytes: bytes | None = None) -> None:
    """Render the evidence panel for a view model dict."""
    vm = _as_dict(vm)
    _render_patterns(_as_list(vm.get("patterns")), audio_bytes)
    _render_review(_as_list(vm.get("review")), audio_bytes)
    _render_prosody(vm)
    _render_rag_references(vm)
