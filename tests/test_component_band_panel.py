"""Component test: render_band_panel renders the band metric and tolerates empty input."""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _app_full():
    from app.components.band_panel import render_band_panel

    vm = {
        "band": 6.5,
        "band_range": [6.0, 7.0],
        "band_center": 6.5,
        "openpa": {"accuracy": 7.0, "fluency": 6.2, "prosodic": 6.8, "total": 6.6},
        "indicators": [
            {
                "indicator": "range_of_features",
                "status": "adequate",
                "judgement": "Phạm vi âm vị đủ rộng.",
                "evidence_ids": ["e1", "e2"],
            },
            {
                "indicator": "control",
                "status": "insufficient_data",
                "judgement": "",
                "evidence_ids": [],
            },
        ],
        "rubric_justification": "Căn cứ theo rubric.",
        "feedback_vi": "Phát âm khá rõ ràng.",
        "drills": ["Luyện trọng âm từ 2 âm tiết", "Đọc nối cụm từ"],
        "priority": [{"id": "p1", "why": "Ngữ điệu"}],
    }
    render_band_panel(vm)


def _app_empty():
    from app.components.band_panel import render_band_panel

    render_band_panel({})


def test_band_panel_renders_metric_and_sections():
    at = AppTest.from_function(_app_full).run(timeout=30)
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Pronunciation band (IELTS)" in labels
    band_metric = next(m for m in at.metric if m.label == "Pronunciation band (IELTS)")
    assert band_metric.value == "6.5"
    assert "Accuracy" in labels and "Total /10" in labels
    assert len(at.dataframe) == 1
    assert any(s.value == "Nhận xét giám khảo" for s in at.subheader)


def test_band_panel_empty_dict_renders_without_exception():
    at = AppTest.from_function(_app_empty).run(timeout=30)
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Pronunciation band (IELTS)" in labels
