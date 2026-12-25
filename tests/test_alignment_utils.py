import pytest

from inference.game.alignment_utils import align_notes_to_words


def test_onset_assignment_keeps_the_timeline_when_a_note_crosses_a_word_boundary():
    # C4 is sung 0.00-0.25 and runs past the word boundary at 0.10,
    # D4 follows directly at 0.25-0.70.
    note_seq, note_dur, note_slur = align_notes_to_words(
        word_dur=[0.10, 0.60],
        word_vuv=[1, 1],
        note_seq=["C4", "D4"],
        note_dur=[0.25, 0.45],
        assign_by_onset=True,
    )

    assert note_seq == ["C4", "D4"]
    assert note_dur == pytest.approx([0.25, 0.45])
    assert note_slur == [0, 0]


def test_onset_assignment_still_fills_a_real_gap_with_a_rest():
    # C4 0.00-0.25 crosses the boundary at 0.10, then silence until D4 at 0.40.
    note_seq, note_dur, _ = align_notes_to_words(
        word_dur=[0.10, 0.60],
        word_vuv=[1, 1],
        note_seq=["C4", "rest", "D4"],
        note_dur=[0.25, 0.15, 0.30],
        assign_by_onset=True,
    )

    assert sum(note_dur) == pytest.approx(0.70)
    assert sum(note_dur[: note_seq.index("D4")]) == pytest.approx(0.40)
