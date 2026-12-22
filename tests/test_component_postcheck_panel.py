from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]

PASSED_FIRST = {
    "backend": "groq",
    "passed_first_try": True,
    "retries": 0,
    "violations": [],
    "final_violations": [],
    "latency_sec": 1.234,
    "anchor_ids": ["anc_01", "anc_02"],
    "band_clamped": False,
}

RETRIED_FIXED = {
    "backend": "groq",
    "passed_first_try": False,
    "retries": 1,
    "violations": ["unknown_words_in_feedback: 'gizmo'"],
    "final_violations": [],
    "latency_sec": 2.5,
    "anchor_ids": ["anc_03"],
    "band_clamped": True,
}

FINAL_VIOLATIONS = {
    "backend": "deterministic_fallback",
    "passed_first_try": False,
    "retries": 2,
    "violations": ["band_out_of_range: 9.0", "anchor_leak: sample sentence"],
    "final_violations": ["band_out_of_range: 9.0"],
    "latency_sec": 0.01,
    "anchor_ids": [],
    "band_clamped": False,
}


def _run(vm: dict) -> AppTest:
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from app.components.postcheck_panel import render_postcheck_panel\n"
        f"render_postcheck_panel({vm!r})\n"
    )
    at = AppTest.from_string(script)
    at.run(timeout=30)
    return at


def test_passed_first_try_shows_success():
    at = _run({"postcheck": PASSED_FIRST})
    assert not at.exception
    assert any("ngay lần đầu" in s.value for s in at.success)
    assert not at.error
    assert len(at.metric) == 4
    labels = [m.label for m in at.metric]
    assert labels == ["Backend", "Độ trễ (s)", "Số lần thử lại", "Band bị kẹp"]
    assert [m.value for m in at.metric][3] == "Không"


def test_retried_and_fixed_shows_warning():
    at = _run({"postcheck": RETRIED_FIXED})
    assert not at.exception
    assert any("Đã tự sửa sau 1 lần thử lại" in w.value for w in at.warning)
    assert not at.error
    assert [m.value for m in at.metric][3] == "Có"
    assert any(
        "Từ không có trong thẻ bằng chứng" in md.value for md in at.markdown
    )


def test_final_violations_shows_error():
    at = _run({"postcheck": FINAL_VIOLATIONS})
    assert not at.exception
    assert len(at.error) == 1
    assert "band_out_of_range: 9.0" in at.error[0].value
    assert "Band ngoài khoảng cho phép" in at.error[0].value
    assert [m.value for m in at.metric][0] == "Quy tắc cục bộ (không gọi LLM)"


def test_empty_dict_renders_without_exception():
    at = _run({})
    assert not at.exception
    assert not at.error
    assert len(at.info) == 1


def test_empty_postcheck_renders_without_exception():
    at = _run({"postcheck": {}})
    assert not at.exception
    assert len(at.info) == 1


def test_partial_postcheck_renders_without_exception():
    at = _run({"postcheck": {"backend": "groq", "latency_sec": "bad"}})
    assert not at.exception
    assert [m.value for m in at.metric][1] == "0.00"
