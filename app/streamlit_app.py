"""TV4 — Project 2 Interactive Streamlit Demo (4 Tabs).

Runs immediately out-of-the-box in Mock Mode using `tests/mocks/*.json` so all 4 members
can verify visualizations before full live acoustic + LoRA integration on Day 5 (13/12).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import plotly.graph_objects as go
import streamlit as st

from src.schemas import AcousticEvidenceReport, ExaminerOutput, LoRAScoreResult

MOCK_DIR = ROOT_DIR / "tests" / "mocks"


@st.cache_data
def load_mock_bundle() -> tuple[AcousticEvidenceReport, LoRAScoreResult, ExaminerOutput, ExaminerOutput]:
    evidence = AcousticEvidenceReport.model_validate(json.loads((MOCK_DIR / "sample_evidence.json").read_text(encoding="utf-8")))
    lora = LoRAScoreResult.model_validate(json.loads((MOCK_DIR / "sample_lora.json").read_text(encoding="utf-8")))
    out_b0 = ExaminerOutput.model_validate(json.loads((MOCK_DIR / "sample_examiner_b0.json").read_text(encoding="utf-8")))
    out_p5 = ExaminerOutput.model_validate(json.loads((MOCK_DIR / "sample_examiner_p5.json").read_text(encoding="utf-8")))
    return evidence, lora, out_b0, out_p5


def render_word_heatmap(evidence: AcousticEvidenceReport) -> None:
    chips = []
    for w in evidence.words:
        if w.severity == "high":
            bg, fg = "#FEE2E2", "#991B1B"
        elif w.severity in ("medium", "low") or w.error_type != "none":
            bg, fg = "#FEF3C7", "#92400E"
        else:
            bg, fg = "#DCFCE7", "#166534"
        tooltip = f"Expected: /{w.canonical_ipa}/ | Spoken: /{w.spoken_ipa}/ | GOP: {w.gop_score:.2f}"
        chips.append(
            f"<span title='{tooltip}' style='display:inline-block;padding:6px 10px;margin:4px;"
            f"border-radius:8px;background:{bg};color:{fg};font-weight:600;font-size:16px;'>"
            f"{w.word}</span>"
        )
    st.markdown(" ".join(chips), unsafe_allow_html=True)


def render_radar_chart(out: ExaminerOutput) -> go.Figure:
    cats = ["Segmental Accuracy", "Stress & Rhythm", "Intonation", "Intelligibility"]
    vals = [
        out.sub_scores.segmental_accuracy,
        out.sub_scores.stress_and_rhythm,
        out.sub_scores.intonation,
        out.sub_scores.intelligibility,
    ]
    fig = go.Figure(
        data=go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself", name=out.config_id)
    )
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 9])), showlegend=False, height=320)
    return fig


def main() -> None:
    st.set_page_config(page_title="IELTS Pronunciation AI Examiner (Project 2)", layout="wide")
    st.title("🎙️ IELTS Speaking AI Examiner — Pronunciation (Project 2)")
    st.caption("Audio-Aware Hybrid (Wav2Vec2-IPA + Praat Prosody + RAG + WavLM-LoRA + Groq Llama-3.3-70B)")

    mode = st.sidebar.radio("Chế độ chạy Demo", ["Mock Sample (Chạy nhanh không cần Key)", "Live Audio (Groq + RTX 4060)"])
    evidence, lora, out_b0, out_p5 = load_mock_bundle()

    if mode.startswith("Live"):
        st.sidebar.info("Live Mode sẽ kết nối trực tiếp TV1 (Acoustic) + TV3 (LoRA) + TV2 (Groq) sau mốc tích hợp M2 (13/12).")
        st.audio_input("Thu âm câu trả lời IELTS Speaking của bạn")

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Live Examiner & IPA Heatmap",
        "2. Prosody & Intonation (F0)",
        "3. So sánh B0 (Text-Only) vs. P5 (Audio-Aware)",
        "4. Benchmark & Multi-L1 Dashboard",
    ])

    with tab1:
        col_left, col_right = st.columns([1.3, 1.0])
        with col_left:
            st.subheader("Word-Level Pronunciation Heatmap")
            render_word_heatmap(evidence)
            st.markdown("#### Chi tiết Bằng chứng Âm vị (Grounded Evidence)")
            for item in out_p5.evidence:
                with st.expander(f"🔎 {item.word} — [{item.issue_category.upper()} | Impact: {item.impact_on_intelligibility.upper()}]"):
                    if item.expected_ipa and item.spoken_ipa:
                        st.write(f"**Expected IPA:** `/{item.expected_ipa}/` → **Spoken IPA:** `/{item.spoken_ipa}/`")
                    if item.timestamp_sec:
                        st.write(f"**Timestamp:** `{item.timestamp_sec[0]:.2f}s – {item.timestamp_sec[1]:.2f}s`")
                    st.write(item.explanation)

            st.markdown("#### Phản hồi & Bài tập Luyện phát âm")
            st.info(out_p5.feedback)
            for idx, drill in enumerate(out_p5.practice_drills, 1):
                st.write(f"**Drill {idx}:** {drill}")

        with col_right:
            st.metric("Predicted IELTS Pronunciation Band (P5)", f"Band {out_p5.pronunciation_band:.1f}", delta=f"LoRA Anchor: {lora.calibrated_ielts_band:.1f}")
            st.plotly_chart(render_radar_chart(out_p5), use_container_width=True)
            st.markdown("**Rubric Justification:**")
            st.write(out_p5.rubric_justification)

    with tab2:
        st.subheader("Đường cong Cao độ F0 (Pitch Contour) & Siêu đoạn tính")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("F0 Mean", f"{evidence.prosody.f0_mean_hz:.1f} Hz")
        c2.metric("Pitch Std (Intonation)", f"{evidence.prosody.f0_std_st:.2f} st", delta="Monotone!" if evidence.prosody.is_monotone else "Natural")
        c3.metric("Speech Rate", f"{evidence.prosody.speech_rate_wpm:.1f} WPM")
        c4.metric("Rhythm (nPVI)", f"{evidence.prosody.npvi_rhythm:.1f}")

        fig_f0 = go.Figure()
        fig_f0.add_trace(go.Scatter(
            x=[p.time_sec for p in evidence.prosody.pitch_contour],
            y=[p.f0_hz for p in evidence.prosody.pitch_contour],
            mode="lines+markers",
            name="F0 (Hz)",
        ))
        fig_f0.update_layout(xaxis_title="Time (s)", yaxis_title="Pitch F0 (Hz)", height=360)
        st.plotly_chart(fig_f0, use_container_width=True)

    with tab3:
        st.subheader("Chứng minh trực quan: Text-Only LLM (B0) vs. Audio-Aware Examiner (P5)")
        c_b0, c_p5 = st.columns(2)
        with c_b0:
            st.error(f"B0 (Text-Only Baseline) — Band {out_b0.pronunciation_band:.1f}")
            st.write("**Rubric Justification:**", out_b0.rubric_justification)
            st.write("**Feedback:**", out_b0.feedback)
            st.caption("⚠️ B0 chỉ đọc transcript sạch từ Whisper nên bị đánh lừa chấm cao và không thấy lỗi nuốt âm cuối / giọng monotone.")
        with c_p5:
            st.success(f"P5 (Proposed Audio-Aware + RAG + LoRA) — Band {out_p5.pronunciation_band:.1f}")
            st.write("**Rubric Justification:**", out_p5.rubric_justification)
            st.write("**Feedback:**", out_p5.feedback)
            st.caption("✅ P5 bắt chính xác 3 lỗi âm vị trọng yếu có mốc thời gian + cảnh báo ngữ điệu monotone (F0 std = 1.45 st).")

    with tab4:
        st.subheader("Benchmark & Multi-L1 Fairness Dashboard")
        st.info("TV4 nối trực tiếp file CSV/PNG kết quả thực nghiệm từ TV3 (`outputs/ablation_summary.csv`) vào tab này ở Ngày 8–9 (16–17/12).")


if __name__ == "__main__":
    main()
