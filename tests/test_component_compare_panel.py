"""Compare panel: summarize_filtering counts are correct and the panel renders in Streamlit."""
from streamlit.testing.v1 import AppTest

from app.components.compare_panel import summarize_filtering

HANDMADE_VM = {
    "raw_flagged": [
        # spoken shorter by 1 and final canonical phone 'k' missing -> counted
        {"word": "think", "start_sec": 0.5, "end_sec": 0.9, "canonical_ipa": "θ ɪ ŋ k",
         "spoken_ipa": "θ ɪ ŋ", "error_type": "deletion", "severity": 2, "phone_edit_ratio": 0.25},
        # identical -> not flagged for final phone
        {"word": "cat", "start_sec": 1.0, "end_sec": 1.3, "canonical_ipa": "k æ t",
         "spoken_ipa": "k æ t", "error_type": "substitution", "severity": 1, "phone_edit_ratio": 0.1},
        # shorter and final 'p' missing -> counted
        {"word": "ship", "start_sec": 2.0, "end_sec": 2.4, "canonical_ipa": "ʃ ɪ p",
         "spoken_ipa": "s ɪ", "error_type": "substitution", "severity": 2, "phone_edit_ratio": 0.4},
        # shorter and final 'd' missing -> counted
        {"word": "bed", "start_sec": 3.0, "end_sec": 3.3, "canonical_ipa": "b ɛ d",
         "spoken_ipa": "b ɛ", "error_type": "deletion", "severity": 1, "phone_edit_ratio": 0.33},
        # longer than canonical -> not counted
        {"word": "go", "start_sec": 4.0, "end_sec": 4.2, "canonical_ipa": "g oʊ",
         "spoken_ipa": "g oʊ ə", "error_type": "insertion", "severity": 1, "phone_edit_ratio": 0.5},
    ],
    "patterns": [
        {"id": "P1", "pattern": "final_consonant", "title_vi": "Mất phụ âm cuối", "load": 3,
         "occurrences": 2, "words": ["think", "ship"]},
        {"id": "P2", "pattern": "vowel_length", "title_vi": "Nguyên âm dài/ngắn", "load": 1,
         "occurrences": 1, "words": ["think"]},
    ],
    "review": [{"word": "bed", "start_sec": 3.0, "note": "nghe lại"}],
}


def test_summarize_filtering_counts_handmade_vm():
    summary = summarize_filtering(HANDMADE_VM)
    assert summary == {
        "total": 5,
        "confirmed_words": 2,  # "think" appears in two patterns but counts once
        "review_words": 1,
        "dropped": 2,  # 5 - 2 - 1
        "final_phone_missing": 3,
    }


def test_summarize_filtering_empty_and_bad_input():
    empty = {
        "total": 0,
        "confirmed_words": 0,
        "review_words": 0,
        "dropped": 0,
        "final_phone_missing": 0,
    }
    assert summarize_filtering({}) == empty
    assert summarize_filtering(None) == empty


def test_summarize_dropped_never_negative():
    vm = {
        "raw_flagged": [{"word": "a", "canonical_ipa": "a", "spoken_ipa": "a"}],
        "patterns": [{"words": ["a", "b", "c"]}],
        "review": [{"word": "d"}],
    }
    assert summarize_filtering(vm)["dropped"] == 0


def test_panel_renders_handmade_vm_without_exception():
    def app():
        from app.components.compare_panel import render_compare_panel

        render_compare_panel({
            "raw_flagged": [
                {"word": "think", "start_sec": 0.5, "end_sec": 0.9, "canonical_ipa": "θ ɪ ŋ k",
                 "spoken_ipa": "θ ɪ ŋ", "error_type": "deletion", "phone_edit_ratio": 0.25},
                {"word": "ship", "start_sec": 2.0, "end_sec": 2.4, "canonical_ipa": "ʃ ɪ p",
                 "spoken_ipa": "s ɪ", "error_type": "substitution", "phone_edit_ratio": 0.4},
                {"word": "go", "start_sec": 4.0, "end_sec": 4.2, "canonical_ipa": "g oʊ",
                 "spoken_ipa": "g oʊ ə", "error_type": "insertion", "phone_edit_ratio": 0.5},
            ],
            "patterns": [{"id": "P1", "title_vi": "Mất phụ âm cuối", "occurrences": 2,
                          "words": ["think", "ship"]}],
            "review": [{"word": "bed", "start_sec": 3.0, "note": "nghe lại"}],
        })

    at = AppTest.from_function(app).run()
    assert not at.exception
    # 2 of 3 rows lose the final phone (0.67 >= 0.4) -> warning shown
    assert any("mất âm cuối" in w.value for w in at.warning)


def test_panel_renders_empty_vm_without_exception():
    def app():
        from app.components.compare_panel import render_compare_panel

        render_compare_panel({})

    at = AppTest.from_function(app).run()
    assert not at.exception
    assert not at.warning
