"""Tests for monotonic cursor tracking, phonetic similarity, and gap recovery."""
from __future__ import annotations

from inference.LyricFA.tools.sequence_aligner import SequenceAligner


def test_cursor_prevents_jumping_back_to_earlier_partial_match():
    ref_text = list("去相信或忘记") + list("轻声细语越发清晰的回忆我们曾相依")
    ref_pron = [
        "qu", "xiang", "xin", "huo", "wang", "ji",
        "qing", "sheng", "xi", "yu", "yue", "fa", "qing", "xi",
        "de", "hui", "yi", "wo", "men", "ceng", "xiang", "yi",
    ]
    aligner = SequenceAligner()

    # Previous chunk ended right before the final two syllables ("相依").
    _, _, _, end1, _ = aligner.find_best_match_and_return_lyrics(
        ["qing", "sheng", "xi", "yu", "yue", "fa", "qing", "xi", "de", "hui", "yi", "wo", "men", "ceng"],
        ref_text,
        ref_pron,
    )
    assert end1 == len(ref_pron) - 2

    # ASR heard "相遇" (xiang yu) instead of "相依" (xiang yi).
    # With cursor hint it must resolve to the ending "相依", NOT earlier "相信".
    matched_text, matched_pron, start2, end2, _ = aligner.find_best_match_and_return_lyrics(
        ["xiang", "yu"],
        ref_text,
        ref_pron,
        hint_start=end1,
    )
    assert matched_text == "相 依"
    assert matched_pron == "xiang yi"
    assert start2 == end1
    assert end2 == len(ref_pron)


def test_phonetic_similarity_prefers_closer_syllable():
    aligner = SequenceAligner()
    assert aligner._substitution_cost_between("xin", "xing") < aligner._substitution_cost_between("xin", "guo")
    assert aligner._substitution_cost_between("yi", "yu") < aligner._substitution_cost_between("yi", "keng")
    assert aligner._substitution_cost_between("xiang", "xiang") == 0.0


def test_interior_dropped_syllable_is_recovered():
    ref_text = list("因为已来不及这一切措手不及")
    ref_pron = ["yin", "wei", "yi", "lai", "bu", "ji", "zhe", "yi", "qie", "cuo", "shou", "bu", "ji"]
    aligner = SequenceAligner()

    # ASR dropped "yi" in the middle between "wei" and "lai".
    matched_text, matched_pron, _, _, _ = aligner.find_best_match_and_return_lyrics(
        ["yin", "wei", "lai", "bu", "ji"],
        ref_text,
        ref_pron,
    )
    assert matched_text == "因 为 已 来 不 及"
    assert matched_pron == "yin wei yi lai bu ji"


def test_repeated_exact_phrase_advances_with_cursor():
    ref_text = list("我爱你") + list("很多很多话") + list("我爱你")
    ref_pron = ["wo", "ai", "ni", "hen", "duo", "hen", "duo", "hua", "wo", "ai", "ni"]
    aligner = SequenceAligner()

    _, _, start1, end1, _ = aligner.find_best_match_and_return_lyrics(
        ["wo", "ai", "ni"], ref_text, ref_pron, hint_start=None
    )
    assert (start1, end1) == (0, 3)

    _, _, start2, end2, _ = aligner.find_best_match_and_return_lyrics(
        ["wo", "ai", "ni"], ref_text, ref_pron, hint_start=6
    )
    assert (start2, end2) == (8, 11)
