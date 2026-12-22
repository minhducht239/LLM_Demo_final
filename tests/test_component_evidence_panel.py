import io
import os
import sys
import wave

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from streamlit.testing.v1 import AppTest  # noqa: E402

from app.components.evidence_panel import clip_wav_bytes  # noqa: E402


def _make_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x10" * int(seconds * rate))
    return buf.getvalue()


def _script_full_vm():
    from app.components.evidence_panel import render_evidence_panel

    vm = {
        "patterns": [
            {
                "id": "P1",
                "pattern": "final_s",
                "title_vi": "Âm /s/ cuối từ",
                "load": "high",
                "occurrences": 3,
                "words": ["cats", "books"],
                "examples": [
                    {
                        "word": "cats",
                        "start_sec": 0.1,
                        "end_sec": 0.5,
                        "canonical_ipa": "kæts",
                        "spoken_ipa": "kæt",
                    }
                ],
            },
            {
                "id": "P2",
                "pattern": "th_stopping",
                "load": "low",
                "occurrences": 1,
                "words": ["think"],
                "examples": [],
            },
        ],
        "review": [
            {"word": "very", "start_sec": 0.2, "end_sec": 0.4, "note": "ASR không chắc"},
        ],
        "prosody_lines": ["Ngắt nghỉ ít", "Nhịp đều"],
        "prosody_conclusion": "Nhịp điệu tự nhiên.",
        "data_quality_note": "ASR confidence 0.72, kết quả cần thận trọng.",
        "priority": [{"id": "P1", "why": "ảnh hưởng cao"}],
    }
    render_evidence_panel(vm)


def _script_empty_vm():
    from app.components.evidence_panel import render_evidence_panel

    render_evidence_panel({})


def _script_with_audio():
    import io
    import wave

    from app.components.evidence_panel import render_evidence_panel

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x10" * 16000)
    vm = {
        "patterns": [
            {
                "id": "P1",
                "pattern": "final_s",
                "load": "medium",
                "occurrences": 1,
                "words": ["cats"],
                "examples": [
                    {"word": "cats", "start_sec": 0.1, "end_sec": 0.5,
                     "canonical_ipa": "kæts", "spoken_ipa": "kæt"}
                ],
            }
        ],
        "review": [{"word": "very", "start_sec": 0.2, "end_sec": 0.4, "note": "x"}],
        "prosody_lines": [],
        "prosody_conclusion": "",
        "data_quality_note": "",
    }
    render_evidence_panel(vm, audio_bytes=buf.getvalue())


def test_full_vm_renders_without_exception():
    at = AppTest.from_function(_script_full_vm).run(timeout=30)
    assert not at.exception
    subheaders = [s.value for s in at.subheader]
    assert "Mẫu lỗi đã xác nhận" in subheaders
    assert "Từ nên nghe lại" in subheaders
    assert "Nhịp điệu & ngắt nghỉ" in subheaders
    assert len(at.expander) == 2
    assert len(at.dataframe) == 2
    assert len(at.warning) == 1  # ASR confidence 0.72 < 0.86


def test_empty_vm_renders_without_exception():
    at = AppTest.from_function(_script_empty_vm).run(timeout=30)
    assert not at.exception
    assert any("Không có mẫu lỗi" in s.value for s in at.success)


def test_audio_playback_renders_without_exception():
    at = AppTest.from_function(_script_with_audio).run(timeout=30)
    assert not at.exception
    # one clip for the example, one for the review row
    assert len(at.get("audio")) == 2


def test_clip_wav_bytes_length():
    src = _make_wav(seconds=1.0, rate=16000)
    clip = clip_wav_bytes(src, start=0.2, end=0.5, pad=0.15)
    assert isinstance(clip, bytes)
    # window is (end - start) + 2 * pad = 0.3 + 0.3 = 0.6 s
    expected_frames = int(0.6 * 16000)
    expected_len = 44 + expected_frames * 2
    assert abs(len(clip) - expected_len) <= 0.1 * expected_len
    with wave.open(io.BytesIO(clip), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 16000


def test_clip_wav_bytes_bad_input_returns_none():
    assert clip_wav_bytes(b"not a wav", 0.0, 1.0) is None
    assert clip_wav_bytes(None, 0.0, 1.0) is None
