"""Streamlit demo for pronunciation assessment of a single English clip."""

from __future__ import annotations

from hashlib import sha256
import json
import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import plotly.graph_objects as go
import streamlit as st

from src.llm.evidence_card import build_evidence_card
from src.llm.examiner import IELTSLLMExaminer
from src.llm.local_feedback import generate_feedback
from src.schemas import AcousticEvidenceReport, ExaminerOutput, LoRAScoreResult, WordPronunciationDetail

MOCK_DIR = ROOT_DIR / "tests" / "mocks"
LOGGER = logging.getLogger(__name__)
AUDIO_FORMATS = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4", "flac": "audio/flac"}
_WORD_PUNCT = ' ".,!?;:()[]“”'


def _clean_word(word: str) -> str:
    return word.strip(_WORD_PUNCT) or word


def _play_word(audio: bytes, extension: str, issue: WordPronunciationDetail) -> bytes:
    duration = issue.end_sec - issue.start_sec
    if duration <= 0:
        raise ValueError("Invalid word interval")

    with TemporaryDirectory(prefix="pronunciation-word-") as directory:
        clip_path = Path(directory) / f"clip.{extension}"
        word_path = Path(directory) / "word.wav"
        clip_path.write_bytes(audio)
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                "-ss", str(issue.start_sec), "-i", str(clip_path), "-t", str(duration),
                "-vn", "-ac", "1", "-ar", "16000", str(word_path),
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
        return word_path.read_bytes()


def render_live() -> None:
    st.caption("Thu âm hoặc tải lên một đoạn nói tự do bằng tiếng Anh.")
    source = st.radio("Nguồn âm thanh", ["Micrô", "Tệp âm thanh"], horizontal=True)
    if source == "Micrô":
        clip = st.audio_input("Thu âm")
        extension = "wav"
    else:
        clip = st.file_uploader("Tải tệp âm thanh", type=list(AUDIO_FORMATS))
        extension = Path(clip.name).suffix.lower().lstrip(".") if clip is not None else None

    if clip is None or extension not in AUDIO_FORMATS:
        st.session_state.pop("live_clip_result", None)
        return

    audio = clip.getvalue()
    clip_id = (extension, sha256(audio).hexdigest())
    cached = st.session_state.get("live_clip_result")
    if cached is not None and cached["clip_id"] != clip_id:
        st.session_state.pop("live_clip_result", None)
        cached = None

    if source != "Micrô":
        st.audio(audio, format=AUDIO_FORMATS[extension])
    if cached is None and st.button("Đánh giá phát âm", type="primary"):
        try:
            with st.spinner("Đang phân tích âm thanh…"):
                if "pronunciation_assessor" not in st.session_state:
                    from src.pronunciation import PronunciationAssessor

                    st.session_state.pronunciation_assessor = PronunciationAssessor()
                with TemporaryDirectory(prefix="pronunciation-clip-") as directory:
                    path = Path(directory) / f"clip.{extension}"
                    path.write_bytes(audio)
                    assessment = st.session_state.pronunciation_assessor.assess(path)
        except Exception:
            LOGGER.exception("Clip assessment failed")
            st.error("Không thể phân tích đoạn thu. Hãy thử lại hoặc chọn tệp âm thanh khác.")
            return

        st.session_state.live_clip_result = {
            "clip_id": clip_id,
            "assessment": assessment,
        }
        st.rerun()

    if cached is None:
        return

    assessment = cached["assessment"]
    if assessment.level is None:
        st.warning("Chưa đủ dữ liệu để ước lượng mức phát âm")
        if assessment.reason:
            st.caption(assessment.reason)
    else:
        if "examiner_meta" not in cached and assessment.evidence is not None:
            with st.spinner("Đang đối chiếu IELTS Rubric & sinh nhận xét giám khảo (LLM Examiner)…"):
                card = build_evidence_card(
                    assessment.evidence,
                    assessment.issues,
                    assessment.review_words,
                    assessment.openpa,
                )
                cached["evidence_card"] = card
                cached["examiner_meta"] = IELTSLLMExaminer(backend="auto").examine(card)

        ex_meta = cached.get("examiner_meta")
        if ex_meta is not None and assessment.openpa is not None:
            ex = ex_meta.output
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric(
                "IELTS Pronunciation Band",
                f"Band {ex.pronunciation_band:.1f}",
                delta=f"Khoảng gợi ý {ex.band_range_used[0]:.1f}–{ex.band_range_used[1]:.1f}",
            )
            c2.metric("OpenPA Tổng thể", f"{assessment.openpa.total:.1f} / 10")
            c3.metric("Độ chính xác", f"{assessment.openpa.accuracy:.1f} / 10")
            c4.metric("Độ trôi chảy", f"{assessment.openpa.fluency:.1f} / 10")
            c5.metric("Ngữ điệu", f"{assessment.openpa.prosodic:.1f} / 10")
            st.caption(
                f"Backend Examiner: `{ex_meta.backend_used}` | Post-check lần 1: "
                f"{'Đạt' if ex_meta.passed_first_try else f'Retry ({ex_meta.retries_used})'} | "
                "Khoảng IELTS Band ánh xạ tạm từ OpenPA (chưa hiệu chỉnh trên nhãn giám khảo người)."
            )
        elif assessment.openpa is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("OpenPA Tổng thể", f"{assessment.openpa.total:.1f} / 10")
            c2.metric("Độ chính xác", f"{assessment.openpa.accuracy:.1f} / 10")
            c3.metric("Độ trôi chảy", f"{assessment.openpa.fluency:.1f} / 10")
            c4.metric("Ngữ điệu", f"{assessment.openpa.prosodic:.1f} / 10")
        else:
            st.metric("Mức phát âm tham chiếu", assessment.level)

    issues = sorted(assessment.issues, key=lambda issue: issue.start_sec)
    review_words = sorted(assessment.review_words, key=lambda word: word.start_sec)
    if issues:
        st.subheader("Lỗi phát âm nghi ngờ (Tầng 3 — KoelLabs IPA)")
        rows = []
        for word in issues:
            rows.append({
                "Từ": _clean_word(word.word),
                "Thời gian (giây)": f"{word.start_sec:.2f}–{word.end_sec:.2f}",
                "IPA mục tiêu": f"/{word.canonical_ipa}/",
                "IPA quan sát": f"[{word.spoken_ipa}]" if word.spoken_ipa else "∅",
                "Mức độ": word.severity,
                "Chi tiết": word.error_detail or word.error_type,
            })
        st.table(rows)

    if review_words:
        st.subheader("Từ nên nghe lại (OpenPA & sai khác âm học)")
        st.caption("Các từ nội dung có điểm phát âm mức từ thấp hoặc khác biệt âm học đáng chú ý. Hãy nghe lại để tự kiểm tra.")
        review_rows = []
        for word in review_words:
            review_rows.append({
                "Từ": _clean_word(word.word),
                "Thời gian (giây)": f"{word.start_sec:.2f}–{word.end_sec:.2f}",
                "Ghi chú": word.error_detail or (f"edit_ratio = {word.phone_edit_ratio:.2f}" if word.phone_edit_ratio is not None else ""),
            })
        st.table(review_rows)

    words_to_play = issues + review_words
    if words_to_play:
        selected = st.selectbox(
            "Nghe lại từng từ",
            range(len(words_to_play)),
            index=None,
            placeholder="Chọn từ và mốc thời gian",
            format_func=lambda index: f"{_clean_word(words_to_play[index].word)} ({words_to_play[index].start_sec:.2f} giây)",
            key=f"live_word_{extension}_{clip_id[1]}",
        )
        if selected is not None:
            try:
                if cached.get("word_index") != selected:
                    cached["word_audio"] = _play_word(audio, extension, words_to_play[selected])
                    cached["word_index"] = selected
                st.audio(cached["word_audio"], format="audio/wav")
            except (OSError, subprocess.SubprocessError, ValueError):
                st.warning("Không phát được đoạn này. Bạn có thể nghe lại bản thu theo mốc thời gian.")

    if assessment.evidence is not None and assessment.evidence.prosody is not None:
        pros = assessment.evidence.prosody
        with st.expander("Phân tích ngữ điệu & nhịp điệu (Praat)", expanded=pros.is_monotone):
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Cao độ trung bình (F0)", f"{pros.f0_mean_hz:.1f} Hz")
            p2.metric(
                "Biến thiên cao độ",
                f"{pros.f0_std_st:.2f} st",
                delta="Đều giọng (Monotone)" if pros.is_monotone else "Tự nhiên",
                delta_color="inverse" if pros.is_monotone else "normal",
            )
            p3.metric("Tốc độ nói", f"{pros.speech_rate_wpm:.0f} từ/phút")
            p4.metric("Khoảng dừng", f"{pros.pause_count} ({pros.avg_pause_sec:.2f}s)")
            if pros.pitch_contour:
                fig_f0 = go.Figure()
                fig_f0.add_trace(go.Scatter(
                    x=[p.time_sec for p in pros.pitch_contour],
                    y=[p.f0_hz for p in pros.pitch_contour],
                    mode="lines",
                    name="F0 (Hz)",
                ))
                fig_f0.update_layout(xaxis_title="Thời gian (giây)", yaxis_title="F0 (Hz)", height=260)
                st.plotly_chart(fig_f0, use_container_width=True)

    if issues or assessment.level is not None:
        ex_meta = cached.get("examiner_meta")
        card = cached.get("evidence_card")
        if ex_meta is not None:
            ex = ex_meta.output
            st.subheader("Nhận xét giám khảo IELTS Pronunciation (LLM Examiner)")
            st.info(ex.feedback_vi)
            st.markdown(f"**Cơ sở đối chiếu Rubric:** {ex.rubric_justification}")
            if ex.indicator_assessment:
                with st.expander("Đánh giá chi tiết 6 IELTS Key Indicators", expanded=True):
                    st.table([
                        {
                            "Tiêu chí (Key Indicator)": item.indicator,
                            "Mã bằng chứng": ", ".join(item.evidence_ids) if item.evidence_ids else "Prosody / Tổng quan",
                            "Nhận định": item.judgement,
                        }
                        for item in ex.indicator_assessment
                    ])
            if ex.practice_drills:
                st.markdown("**Bài tập luyện phát âm ưu tiên:**")
                for idx_d, drill in enumerate(ex.practice_drills, 1):
                    st.write(f"{idx_d}. {drill}")
            if card is not None:
                with st.expander("Xem Evidence Card (<candidate_report>) gửi tới LLM"):
                    st.code(card.rendered_xml, language="xml")
        else:
            st.subheader("Gợi ý luyện phát âm")
            if "feedback" not in cached:
                with st.spinner("Đang chuẩn bị gợi ý…"):
                    prosody = assessment.evidence.prosody if assessment.evidence is not None else None
                    cached["feedback"] = generate_feedback(
                        issues,
                        prosody=prosody,
                        openpa=assessment.openpa,
                    )
            st.write(cached["feedback"])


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


def render_mock() -> None:
    evidence, lora, out_b0, out_p5 = load_mock_bundle()

    tab1, tab2, tab3 = st.tabs([
        "Bằng chứng phát âm",
        "Ngữ điệu (F0)",
        "So sánh B0 và P5",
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


def main() -> None:
    st.set_page_config(page_title="Đánh giá phát âm tiếng Anh", layout="wide")
    st.title("Đánh giá phát âm tiếng Anh")
    mode = st.sidebar.radio("Chế độ", ["Đánh giá bản thu", "Thử nghiệm với dữ liệu mẫu"])
    if mode == "Đánh giá bản thu":
        render_live()
    else:
        st.session_state.pop("live_clip_result", None)
        render_mock()


if __name__ == "__main__":
    main()
