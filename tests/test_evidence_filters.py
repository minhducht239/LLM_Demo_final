"""Acceptance: A6 evidence filters (strategy §4) run on the offline demo path, not only in live mode."""
import re
from pathlib import Path

from src.demo.fixture_loader import load_fixture_cases, run_case
from src.llm.evidence_filter import filter_flagged_words

FIXTURE = Path(__file__).parent / "fixtures" / "demo_results.json"


def _case(name: str):
    return [c for c in load_fixture_cases(FIXTURE) if c.audio_file == name][0]


def _words(items) -> set[str]:
    return {re.sub(r"[^a-z']", "", w.word.lower()) for w in items}


def test_low_asr_confidence_words_are_never_confirmed():
    for case in load_fixture_cases(FIXTURE):
        confirmed, review = filter_flagged_words(case.issues, case.review_words)
        assert all(w.asr_confidence >= 0.90 for w in confirmed), case.audio_file
    # hqtv: 'recognize' (0.865) and "that's" (0.835) must be demoted, not dropped silently
    confirmed, review = filter_flagged_words(_case("suitcase_hqtv.wav").issues, _case("suitcase_hqtv.wav").review_words)
    assert {"recognize", "that's"} <= _words(review)
    assert not ({"recognize", "that's"} & _words(confirmed))


def test_openpa_high_word_score_with_high_edit_is_demoted_to_review():
    # 'rushed': OpenPA word score 8.3/10 contradicts edit=1.00
    case = _case("suitcase_hjk.wav")
    confirmed, review = filter_flagged_words(case.issues, case.review_words)
    assert "rushed" in _words(review) and "rushed" not in _words(confirmed)
    assert "rush" in _words(confirmed)  # genuine /ʌ/→/ɑ/ stays confirmed


def test_low_functional_load_schwa_pairs_are_dropped_everywhere():
    case = _case("suitcase_pnv.wav")  # 'actually' has /ə/→/ʌ/ (transcription-scheme noise)
    confirmed, review = filter_flagged_words(case.issues, case.review_words)
    assert "actually" not in _words(confirmed)


def test_no_word_is_both_confirmed_and_review_and_nothing_invented():
    for case in load_fixture_cases(FIXTURE):
        confirmed, review = filter_flagged_words(case.issues, case.review_words)
        keys_c = {(w.word, w.start_sec) for w in confirmed}
        keys_r = {(w.word, w.start_sec) for w in review}
        assert not (keys_c & keys_r)
        original = {(w.word, w.start_sec) for w in [*case.issues, *case.review_words]}
        assert (keys_c | keys_r) <= original


def test_run_case_uses_the_filter_and_real_word_count():
    expected = {"suitcase_hjk.wav": 128, "suitcase_hqtv.wav": 32, "suitcase_pnv.wav": 72}
    for case in load_fixture_cases(FIXTURE):
        card, _ = run_case(case)
        assert card.scored_words == expected[case.audio_file]
        confirmed_words = {ex["word"].lower().strip(".,") for p in card.confirmed_patterns for ex in p.examples}
        assert not ({"recognize", "that's", "rushed"} & confirmed_words)
    assert "clip ngắn" not in run_case(_case("suitcase_hjk.wav"))[0].data_quality_note.lower()
