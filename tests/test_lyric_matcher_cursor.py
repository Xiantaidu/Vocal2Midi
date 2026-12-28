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


def test_forward_jump_penalty_prevents_skipping_to_later_chorus():
    """1-2 ASR errors in an early chorus must not jump +80 tokens to a later identical chorus."""
    chorus_text = list("落叶散落在无人的街角")
    chorus_pron = ["luo", "ye", "san", "luo", "zai", "wu", "ren", "de", "jie", "jiao"]
    filler_text = list("风吹过山谷里星光闪烁不停歇") * 7  # 91 tokens
    filler_pron = ["feng", "chui", "guo", "shan", "gu", "li", "xing", "guang", "shan", "shuo", "bu", "ting", "xie"] * 7

    ref_text = chorus_text + filler_text + chorus_text
    ref_pron = chorus_pron + filler_pron + chorus_pron
    aligner = SequenceAligner()

    # ASR misheard "街角" (jie jiao) as "节交" (jie xiao) on the FIRST chorus (hint_start=0).
    noisy_chorus = ["luo", "ye", "san", "luo", "zai", "wu", "ren", "de", "jie", "xiao"]
    matched_text, _, start, end, _ = aligner.find_best_match_and_return_lyrics(
        noisy_chorus, ref_text, ref_pron, hint_start=0
    )
    assert (start, end) == (0, len(chorus_pron))
    assert matched_text == " ".join(chorus_text)


def test_asymmetric_semiglobal_preserves_noisy_tail_syllables():
    """Noisy tail syllables should align to the reference tail instead of being silently deleted."""
    ref_text = list("可是已来不及这告别措手不及")
    ref_pron = ["ke", "shi", "yi", "lai", "bu", "ji", "zhe", "gao", "bie", "cuo", "shou", "bu", "ji"]
    aligner = SequenceAligner()

    # Last two syllables are slightly distorted ("bu ji" -> "bo qi")
    asr_pron = ["ke", "shi", "yi", "lai", "bu", "ji", "zhe", "gao", "bie", "cuo", "shou", "bo", "qi"]
    matched_text, _, start, end, _ = aligner.find_best_match_and_return_lyrics(
        asr_pron, ref_text, ref_pron, hint_start=0
    )
    assert (start, end) == (0, len(ref_pron))
    assert matched_text == " ".join(ref_text)


def test_completely_unrelated_input_returns_no_match():
    """Completely unrelated syllables must be rejected rather than returning a spurious span."""
    ref_text = list("落叶散落在无人的街角")
    ref_pron = ["luo", "ye", "san", "luo", "zai", "wu", "ren", "de", "jie", "jiao"]
    aligner = SequenceAligner()

    unrelated = ["keng", "pao", "miao", "zhu", "teng", "guai", "qiong", "beng"]
    matched_text, matched_pron, start, end, reason = aligner.find_best_match_and_return_lyrics(
        unrelated, ref_text, ref_pron, hint_start=0
    )
    assert matched_text == ""
    assert matched_pron == ""
    assert (start, end) == (-1, -1)
    assert reason


def test_long_input_with_extra_asr_words_still_aligns():
    """Input longer than reference should still recover the full reference span."""
    ref_text = list("我们曾相依")
    ref_pron = ["wo", "men", "ceng", "xiang", "yi"]
    aligner = SequenceAligner()

    long_asr = ["ah", "wo", "men", "ceng", "xiang", "yi", "oh", "yeah"]
    matched_text, _, start, end, _ = aligner.find_best_match_and_return_lyrics(
        long_asr, ref_text, ref_pron, hint_start=0
    )
    assert (start, end) == (0, len(ref_pron))
    assert matched_text == " ".join(ref_text)


def test_short_unrelated_input_requires_exact_syllable_match():
    """Short inputs (<= 4 syllables) without any exact syllable match must be rejected."""
    ref_text = list("你问我爱你有多深我爱你有几分月亮代表我的心")
    ref_pron = [
        "ni", "wen", "wo", "ai", "ni", "you", "duo", "shen",
        "wo", "ai", "ni", "you", "ji", "fen",
        "yue", "liang", "dai", "biao", "wo", "de", "xin",
    ]
    aligner = SequenceAligner()

    # "谢谢大家" has a close syllable ("da" ~ "dai") but zero exact matches.
    unrelated_short = ["xie", "xie", "da", "jia"]
    for hint in (None, 0, 10, 14):
        matched_text, matched_pron, start, end, reason = aligner.find_best_match_and_return_lyrics(
            unrelated_short, ref_text, ref_pron, hint_start=hint
        )
        assert matched_text == ""
        assert matched_pron == ""
        assert (start, end) == (-1, -1)
        assert reason

    # Even if a 4-syllable unrelated phrase collides on 1 exact homophone ("xie" in "那些"),
    # hit rate 1/4 < 0.40 still rejects the spurious replacement.
    homophone_ref_text = list("记得起那些不经意的夜深人静")
    homophone_ref_pron = ["ji", "de", "qi", "na", "xie", "bu", "jing", "yi", "de", "ye", "shen", "ren", "jing"]
    matched_text, matched_pron, start, end, reason = aligner.find_best_match_and_return_lyrics(
        unrelated_short, homophone_ref_text, homophone_ref_pron, hint_start=0
    )
    assert matched_text == ""
    assert matched_pron == ""
    assert (start, end) == (-1, -1)
    assert reason


class _RecordingMatcher:
    """Minimal matcher wrapper exposing SequenceAligner and recording cursor hints."""

    def __init__(self, lyric_text_list: list[str], lyric_phonetic_list: list[str]):
        self.lyric_text_list = lyric_text_list
        self.lyric_phonetic_list = lyric_phonetic_list
        self.aligner = SequenceAligner()
        self.hint_starts: list[int | None] = []
        self.spans: list[tuple[int | None, int | None]] = []

    def align_lyric_with_asr_span(self, asr_phonetic, lyric_text, lyric_phonetic, hint_start=None):
        self.hint_starts.append(hint_start)
        matched_text, matched_pron, start, end, reason = self.aligner.find_best_match_and_return_lyrics(
            asr_phonetic,
            lyric_text,
            lyric_phonetic,
            hint_start=hint_start,
        )
        self.spans.append((start, end))
        return matched_text, matched_pron, start, end, reason


def test_pinyin_asr_process_carries_cursor_across_chunks(tmp_path):
    from inference.API.lfa_api import process_asr_to_phonemes

    ref_text = list("去相信或忘记") + list("轻声细语越发清晰的回忆我们曾相依")
    ref_pron = [
        "qu", "xiang", "xin", "huo", "wang", "ji",
        "qing", "sheng", "xi", "yu", "yue", "fa", "qing", "xi",
        "de", "hui", "yi", "wo", "men", "ceng", "xiang", "yi",
    ]
    matcher = _RecordingMatcher(ref_text, ref_pron)
    asr_results = [
        {"phonemes": ["qing", "sheng", "xi", "yu", "yue", "fa", "qing", "xi", "de", "hui", "yi", "wo", "men", "ceng"]},
        # ASR heard "xiang yu" instead of "xiang yi"; cursor must keep it at the ending.
        {"phonemes": ["xiang", "yu"]},
    ]

    chars_dict, _ = process_asr_to_phonemes(
        asr_results,
        [0, 1],
        tmp_path,
        language="zh-pinyin",
        matcher=matcher,
        lyric_output_mode="pinyin",
        use_asr_phonemes=True,
    )

    assert matcher.hint_starts == [None, 20]
    assert matcher.spans == [(6, 20), (20, 22)]
    assert chars_dict["chunk_1"] == ["xiang", "yi"]
    assert (tmp_path / "chunk_1.lab").read_text(encoding="utf-8") == "xiang yi"


def test_romaji_asr_process_carries_cursor_across_chunks(tmp_path):
    from inference.API.lfa_api import process_asr_to_phonemes

    ref_text = list("きみをまつよる") + list("とおいそらへとどく") + list("きみをまつよる")
    ref_pron = [
        "ki", "mi", "o", "ma", "tsu", "yo", "ru",
        "to", "o", "i", "so", "ra", "e", "to", "do", "ku",
        "ki", "mi", "o", "ma", "tsu", "yo", "ru",
    ]
    matcher = _RecordingMatcher(ref_text, ref_pron)
    asr_results = [
        {"phonemes": ["ki", "mi", "o", "ma", "tsu", "yo", "ru"]},
        {"phonemes": ["to", "o", "i", "so", "ra", "e", "to", "do", "ku"]},
        {"phonemes": ["ki", "mi", "o", "ma", "tsu", "yo", "ru"]},
    ]

    chars_dict, _ = process_asr_to_phonemes(
        asr_results,
        [0, 1, 2],
        tmp_path,
        language="ja",
        matcher=matcher,
        lyric_output_mode="romaji",
        use_asr_phonemes=True,
    )

    assert matcher.hint_starts == [None, 7, 16]
    assert matcher.spans == [(0, 7), (7, 16), (16, 23)]
    assert chars_dict["chunk_2"] == ["ki", "mi", "o", "ma", "tsu", "yo", "ru"]
    assert (tmp_path / "chunk_2.lab").read_text(encoding="utf-8") == "ki mi o ma tsu yo ru"


def test_short_unrelated_chunk_preserves_asr_and_cursor_across_chunks(tmp_path):
    from inference.API.lfa_api import process_asr_to_phonemes

    ref_text = list("你问我爱你有多深") + list("月亮代表我的心")
    ref_pron = [
        "ni", "wen", "wo", "ai", "ni", "you", "duo", "shen",
        "yue", "liang", "dai", "biao", "wo", "de", "xin",
    ]
    matcher = _RecordingMatcher(ref_text, ref_pron)
    asr_results = [
        {"phonemes": ["ni", "wen", "wo", "ai", "ni", "you", "duo", "shen"]},
        # Unrelated short spoken interjection ("谢谢大家") must stay raw ASR and NOT move cursor.
        {"phonemes": ["xie", "xie", "da", "jia"]},
        {"phonemes": ["yue", "liang", "dai", "biao", "wo", "de", "xin"]},
    ]

    chars_dict, _ = process_asr_to_phonemes(
        asr_results,
        [0, 1, 2],
        tmp_path,
        language="zh-pinyin",
        matcher=matcher,
        lyric_output_mode="pinyin",
        use_asr_phonemes=True,
    )

    assert matcher.hint_starts == [None, 8, 8]
    assert matcher.spans == [(0, 8), (-1, -1), (8, 15)]
    assert chars_dict["chunk_1"] == ["xie", "xie", "da", "jia"]
    assert chars_dict["chunk_2"] == ["yue", "liang", "dai", "biao", "wo", "de", "xin"]
