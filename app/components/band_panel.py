"""Streamlit panel showing the IELTS pronunciation band result.

Reads a plain view-model dict; every key is optional so partial or empty
data renders without raising.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

AXIS_MIN = 1.0
AXIS_MAX = 9.0

INDICATOR_LABELS = {
    "range_of_features": "Phạm vi đặc trưng",
    "control": "Kiểm soát",
    "stress_rhythm_intonation": "Trọng âm/Nhịp/Ngữ điệu",
    "chunking": "Ngắt cụm",
    "intelligibility": "Độ dễ hiểu",
    "l1_accent_effect": "Ảnh hưởng giọng L1",
}

STATUS_LABELS = {
    "insufficient_data": "Chưa đủ dữ liệu",
}

MISSING = "—"


def _fmt_num(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.{digits}f}"
    return MISSING


def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _range_chart(band: float | None, band_range: Any) -> go.Figure | None:
    """Horizontal 1-9 axis with the suggested range shaded and the band as a marker."""
    lo = hi = None
    if isinstance(band_range, (list, tuple)) and len(band_range) == 2:
        lo, hi = _as_float(band_range[0]), _as_float(band_range[1])

    fig = go.Figure()
    if lo is not None and hi is not None:
        fig.add_shape(
            type="rect",
            x0=min(lo, hi),
            x1=max(lo, hi),
            y0=0.2,
            y1=0.8,
            fillcolor="rgba(128,128,128,0.30)",
            line=dict(color="rgba(128,128,128,0.7)", width=1),
            layer="below",
        )
    if band is not None:
        fig.add_trace(
            go.Scatter(
                x=[band],
                y=[0.5],
                mode="markers",
                marker=dict(
                    symbol="diamond",
                    size=16,
                    color="#6b7280",
                    line=dict(color="#9ca3af", width=2),
                ),
                hovertemplate="Band: %{x:.1f}<extra></extra>",
                showlegend=False,
            )
        )
    fig.update_xaxes(
        range=[AXIS_MIN, AXIS_MAX],
        dtick=1,
        showgrid=True,
        gridcolor="rgba(128,128,128,0.25)",
        tickfont=dict(color="rgba(128,128,128,1)"),
        linecolor="rgba(128,128,128,0.5)",
        zeroline=False,
    )
    fig.update_yaxes(visible=False, range=[0, 1], fixedrange=True)
    fig.update_layout(
        height=110,
        margin=dict(l=10, r=10, t=10, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _indicator_frame(rows: Any) -> pd.DataFrame:
    records = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        key = row.get("indicator", "")
        status = row.get("status", "")
        evidence = row.get("evidence_ids") or []
        if isinstance(evidence, (list, tuple)):
            evidence_text = ", ".join(str(e) for e in evidence)
        else:
            evidence_text = str(evidence)
        records.append(
            {
                "Tiêu chí": INDICATOR_LABELS.get(key, str(key)),
                "Trạng thái": STATUS_LABELS.get(status, str(status)),
                "Nhận định": str(row.get("judgement", "") or ""),
                "Bằng chứng ids": evidence_text,
            }
        )
    return pd.DataFrame(records, columns=["Tiêu chí", "Trạng thái", "Nhận định", "Bằng chứng ids"])


def render_band_panel(vm: dict) -> None:
    vm = vm if isinstance(vm, dict) else {}

    band = _as_float(vm.get("band"))
    band_range = vm.get("band_range")

    st.metric(
        "Pronunciation band (IELTS)",
        _fmt_num(band),
        help="Ước lượng band IELTS Pronunciation từ phân tích âm học; chỉ mang tính tham khảo.",
    )
    range_text = MISSING
    if isinstance(band_range, (list, tuple)) and len(band_range) == 2:
        lo, hi = band_range
        range_text = f"{_fmt_num(_as_float(lo))}–{_fmt_num(_as_float(hi))}"
    st.caption(f"Khoảng gợi ý (chưa hiệu chỉnh): {range_text}")

    fig = _range_chart(band, band_range)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    openpa = vm.get("openpa")
    if isinstance(openpa, dict) and openpa:
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Accuracy", _fmt_num(_as_float(openpa.get("accuracy"))))
        col_b.metric("Fluency", _fmt_num(_as_float(openpa.get("fluency"))))
        col_c.metric("Prosody", _fmt_num(_as_float(openpa.get("prosodic"))))
        col_d.metric("Total /10", _fmt_num(_as_float(openpa.get("total"))))

    indicators = vm.get("indicators")
    if indicators:
        st.dataframe(_indicator_frame(indicators), hide_index=True, use_container_width=True)

    st.subheader("Nhận xét giám khảo")
    st.write(vm.get("feedback_vi") or MISSING)
    justification = vm.get("rubric_justification")
    if justification:
        st.info(justification)

    drills = vm.get("drills") or []
    if drills:
        st.markdown("**Bài luyện**")
        st.markdown("\n".join(f"- {str(d)}" for d in drills))
