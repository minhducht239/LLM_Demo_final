"""Streamlit demo: IELTS Pronunciation AI Examiner (offline fixtures + live analysis)."""

from __future__ import annotations

from hashlib import sha256
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env", override=True)
except ImportError:
    pass

import streamlit as st

from app.components.band_panel import render_band_panel
from app.components.compare_panel import render_compare_panel
from app.components.evidence_panel import render_evidence_panel
from app.components.postcheck_panel import render_postcheck_panel
from app.view_models import build_view_model, vm_to_json
from src.demo.fixture_loader import load_fixture_cases, run_case
from src.demo.run_logger import save_live_run
from src.llm.evidence_card import build_evidence_card
from src.llm.evidence_filter import filter_flagged_words
from src.llm.examiner import IELTSLLMExaminer

LOGGER = logging.getLogger(__name__)
DEFAULT_RESULTS = ROOT_DIR / "data" / "demo" / "demo_results.json"
AUDIO_DIR = ROOT_DIR / "demo_bundle" / "audio"
AUDIO_FORMATS = {"wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4", "flac": "audio/flac"}
DISCLAIMER = "Band IELTS tham chiếu — chưa hiệu chỉnh trên nhãn giám khảo người."

MODE_OFFLINE = "Demo offline (3 bản thu mẫu)"
MODE_LIVE = "Đánh giá bản thu (live)"
EXAMINERS = {
    "Quy tắc cục bộ (không cần mạng)": "fallback",
    "Groq": "groq",
    "Ollama": "ollama",
    "HF local": "hf",
}
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "ollama": "qwen2.5:7b",
    "hf": "Qwen/Qwen2.5-1.5B-Instruct",
}


def _results_path() -> Path:
    return Path(os.environ.get("DEMO_RESULTS_PATH") or DEFAULT_RESULTS)


@st.cache_data(show_spinner=False)
def _case_summaries(path: str) -> list[dict]:
    return [
        {"audio_file": c.audio_file, "transcript": c.raw.get("transcript", ""),
         "note": c.raw.get("speaker_note") or c.raw.get("note") or ""}
        for c in load_fixture_cases(path)
    ]


@st.cache_data(show_spinner=False)
def _run_offline(path: str, sample: str, backend: str, model: str) -> dict:
    """Run one fixture clip. Always returns a result; LLM failures keep the local-rules output."""
    case = next(c for c in load_fixture_cases(path) if c.audio_file == sample)
    error = None
    try:
        examiner = IELTSLLMExaminer(backend=backend, model_name=model or None)
        card, meta = run_case(case, examiner)
    except Exception as exc:  # noqa: BLE001 - surface any backend failure, keep demo usable
        LOGGER.exception("Examiner backend %s failed", backend)
        error = f"{type(exc).__name__}: {exc}"
        card, meta = run_case(case, IELTSLLMExaminer(backend="fallback"))
    return {
        "vm": build_view_model(case, card, meta),
        "xml": card.rendered_xml,
        "prompt": getattr(meta, "user_prompt", ""),
        "error": error,
        "backend": backend,
    }


def _sidebar_examiner() -> tuple[str, str]:
    label = st.sidebar.selectbox("Bộ chấm nhận xét", list(EXAMINERS))
    backend = EXAMINERS[label]
    model = ""
    if backend != "fallback":
        model = st.sidebar.text_input("Tên mô hình", value=DEFAULT_MODELS.get(backend, ""))
    if backend == "groq" and not os.environ.get("GROQ_API_KEY"):
        st.sidebar.warning("Chưa có GROQ_API_KEY trong môi trường: dùng quy tắc cục bộ.")
        backend, model = "fallback", ""
    return backend, model.strip()


def _show_result(
    vm: dict,
    xml: str,
    audio_bytes: bytes | None,
    error: str | None = None,
    *,
    full_prompt: str = "",
    saved_dir: str | None = None,
) -> None:
    if error:
        st.error(f"Bộ chấm LLM gặp lỗi, đang hiển thị kết quả quy tắc cục bộ. Chi tiết: {error}")
    if saved_dir:
        st.success(f"Đã lưu đầy đủ output từng tầng tại: `{saved_dir}`")
    tab_band, tab_evidence, tab_post, tab_compare = st.tabs(
        ["Tổng quan", "Bằng chứng", "Kiểm tra hậu kỳ", "Trước / sau khi lọc"]
    )
    with tab_band:
        render_band_panel(vm)
    with tab_evidence:
        render_evidence_panel(vm, audio_bytes)
    with tab_post:
        render_postcheck_panel(vm)
    with tab_compare:
        render_compare_panel(vm)
    with st.expander("Thẻ bằng chứng gửi cho LLM"):
        st.code(xml, language="xml")
    if full_prompt:
        with st.expander("Toàn bộ prompt gửi cho LLM (gồm RAG + thẻ bằng chứng)"):
            st.code(full_prompt, language="xml")
    with st.expander("View model (JSON)"):
        st.code(vm_to_json(vm), language="json")


def render_offline() -> None:
    backend, model = _sidebar_examiner()
    path = _results_path()
    if not path.exists():
        st.error(f"Không tìm thấy dữ liệu mẫu: {path}")
        return
    summaries = _case_summaries(str(path))
    by_name = {s["audio_file"]: s for s in summaries}
    sample = st.selectbox("Bản thu mẫu", list(by_name), format_func=lambda n: Path(n).name)
    info = by_name[sample]
    snippet = info["transcript"][:220] + ("…" if len(info["transcript"]) > 220 else "")
    st.caption(info["note"] or f"Nội dung: {snippet}")

    with st.spinner("Đang chấm…"):
        result = _run_offline(str(path), sample, backend, model)

    audio_path = AUDIO_DIR / Path(sample).name
    audio_bytes = audio_path.read_bytes() if audio_path.exists() else None
    if audio_bytes is None:
        up = st.file_uploader(f"Tải lên âm thanh cho {Path(sample).name} (tuỳ chọn, để nghe lại từng từ)",
                              type=list(AUDIO_FORMATS), key=f"up_{sample}")
        audio_bytes = up.getvalue() if up is not None else None
    _show_result(
        result["vm"],
        result["xml"],
        audio_bytes,
        result["error"],
        full_prompt=result.get("prompt", ""),
    )


def render_live() -> None:
    backend, model = _sidebar_examiner()
    st.caption("Thu âm hoặc tải lên một đoạn nói tự do bằng tiếng Anh.")
    source = st.radio("Nguồn âm thanh", ["Micrô", "Tệp âm thanh"], horizontal=True)
    if source == "Micrô":
        clip = st.audio_input("Thu âm")
        extension = "wav"
        clip_name = "mic_recording.wav"
    else:
        clip = st.file_uploader("Tải tệp âm thanh", type=list(AUDIO_FORMATS))
        extension = Path(clip.name).suffix.lower().lstrip(".") if clip is not None else None
        clip_name = clip.name if clip is not None else "live_clip.wav"

    if clip is None or extension not in AUDIO_FORMATS:
        st.session_state.pop("live_clip_result", None)
        return

    audio = clip.getvalue()
    clip_id = (extension, sha256(audio).hexdigest(), backend, model)
    cached = st.session_state.get("live_clip_result")
    if cached is not None and cached["clip_id"] != clip_id:
        st.session_state.pop("live_clip_result", None)
        cached = None

    if source != "Micrô":
        st.audio(audio, format=AUDIO_FORMATS[extension])

    if cached is None:
        if not st.button("Đánh giá phát âm", type="primary"):
            return
        try:
            with st.spinner("Đang phân tích âm thanh…"):
                if "pronunciation_assessor" not in st.session_state:
                    from src.pronunciation import PronunciationAssessor  # heavy deps, lazy

                    st.session_state.pronunciation_assessor = PronunciationAssessor()
                with TemporaryDirectory(prefix="pronunciation-clip-") as directory:
                    path = Path(directory) / f"clip.{extension}"
                    path.write_bytes(audio)
                    assessment = st.session_state.pronunciation_assessor.assess(path)
        except ImportError as exc:
            LOGGER.exception("Missing heavy dependencies")
            st.error(f"Thiếu thư viện cần cho chế độ live (torch/transformers...): {exc}. "
                     "Hãy dùng chế độ Demo offline hoặc cài đủ phụ thuộc.")
            return
        except Exception:
            LOGGER.exception("Clip assessment failed")
            st.error("Không thể phân tích đoạn thu. Hãy thử lại hoặc chọn tệp âm thanh khác.")
            return
        st.session_state.live_clip_result = {"clip_id": clip_id, "assessment": assessment}
        st.rerun()
        return

    assessment = cached["assessment"]
    if assessment.band_range is None or assessment.evidence is None:
        if "saved_dir" not in cached:
            try:
                saved = save_live_run(
                    audio_bytes=audio,
                    audio_name=clip_name,
                    extension=extension,
                    assessment=assessment,
                )
                cached["saved_dir"] = str(saved)
            except Exception:  # noqa: BLE001
                LOGGER.exception("Failed to save rejected live run")
                cached["saved_dir"] = None
        st.warning("Chưa đủ dữ liệu để ước lượng mức phát âm")
        if assessment.reason:
            st.caption(assessment.reason)
        if cached.get("saved_dir"):
            st.caption(f"Đã lưu bản thu & log Phase A tại: `{cached['saved_dir']}`")
        return

    if "result" not in cached:
        with st.spinner("Đang đối chiếu rubric IELTS và sinh nhận xét giám khảo…"):
            confirmed_words, review_words = filter_flagged_words(assessment.issues, assessment.review_words)
            card = build_evidence_card(assessment.evidence, confirmed_words,
                                       review_words, assessment.openpa,
                                       band_range=assessment.band_range)
            error = None
            try:
                meta = IELTSLLMExaminer(backend=backend, model_name=model or None).examine(card)
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Examiner backend %s failed", backend)
                error = f"{type(exc).__name__}: {exc}"
                meta = IELTSLLMExaminer(backend="fallback").examine(card)
            case = SimpleNamespace(audio_file=clip_name, openpa=assessment.openpa,
                                   issues=assessment.issues, review_words=assessment.review_words)
            vm = build_view_model(case, card, meta)
            saved_dir = None
            try:
                saved_dir = str(
                    save_live_run(
                        audio_bytes=audio,
                        audio_name=clip_name,
                        extension=extension,
                        assessment=assessment,
                        confirmed_words=confirmed_words,
                        review_words=review_words,
                        card=card,
                        meta=meta,
                        vm=vm,
                        error=error,
                    )
                )
            except Exception:  # noqa: BLE001
                LOGGER.exception("Failed to save live run outputs")
            cached["result"] = {
                "vm": vm,
                "xml": card.rendered_xml,
                "prompt": getattr(meta, "user_prompt", ""),
                "error": error,
                "saved_dir": saved_dir,
            }
    res = cached["result"]
    _show_result(
        res["vm"],
        res["xml"],
        audio,
        res["error"],
        full_prompt=res.get("prompt", ""),
        saved_dir=res.get("saved_dir"),
    )


def main() -> None:
    st.set_page_config(page_title="IELTS Pronunciation AI Examiner", layout="wide")
    st.title("IELTS Pronunciation AI Examiner")
    st.caption(DISCLAIMER)
    mode = st.sidebar.radio("Chế độ", [MODE_OFFLINE, MODE_LIVE])
    if mode == MODE_OFFLINE:
        st.session_state.pop("live_clip_result", None)
        render_offline()
    else:
        render_live()


if __name__ == "__main__":
    main()
