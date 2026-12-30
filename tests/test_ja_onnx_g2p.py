"""Kashi integration for the shared ONNX runtime, TiFA and LyricFA."""
from pathlib import Path

import pytest
from inference.ja_onnx_g2p import has_local_unidic, resolve_ja_model_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = resolve_ja_model_dir()
TIFA_MODEL_DIR = PROJECT_ROOT / "models" / "tifa-1.0-onnx"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "model.onnx").is_file() or not has_local_unidic(),
    reason="Kashi model or local UniDic bundle not present",
)
requires_tifa = pytest.mark.skipif(
    not (TIFA_MODEL_DIR / "vocabulary.json").is_file(),
    reason="tifa-1.0-onnx model bundle not present",
)


@pytest.fixture(scope="module")
def runtime():
    from inference.ja_onnx_g2p import get_ja_onnx_runtime

    rt = get_ja_onnx_runtime()
    assert rt is not None
    return rt


def test_runtime_disambiguates_polyphones(runtime):
    out = runtime.predict("今日はいい天気ですね")
    assert out["reading"].startswith("きょう")


def test_runtime_reads_digit_strings(runtime):
    assert runtime.predict("12年")["reading"].startswith("じゅうに")


def test_runtime_scores_within_fixed_words_across_model_windows(runtime, monkeypatch):
    from inference.kashi_g2p_ja.g2p_onnx_runtime import SEQ_LEN

    sample = "私は東京へ行く " * 12
    spans = [(offset + start, offset + end) for offset in range(0, len(sample), 8)
             for start, end in ((0, 1), (1, 2), (2, 4), (4, 5), (5, 7))]
    original_score = runtime.score
    windows = []
    cursor = 0

    def checked_score(text, edges):
        nonlocal cursor
        windows.append(text)
        offset = sample.index(text, cursor)
        cursor = offset + len(text)
        assert len(text) <= SEQ_LEN
        for edge in edges:
            assert any(start <= offset + edge.start < offset + edge.end <= end
                       for start, end in spans)
        return original_score(text, edges)

    monkeypatch.setattr(runtime, "score", checked_score)
    words = runtime.predict_words(sample)
    assert len(windows) > 1
    assert [word["surface"] for word in words] == ["私", "は", "東京", "へ", "行く"] * 12
    assert all(word["readings"] for word in words)


def test_particle_candidates_use_unidic_context(runtime):
    words = runtime.predict_words("私は東京へ行く")
    readings = {word["surface"]: [kana for kana, _ in word["readings"]] for word in words}
    assert readings["は"][:2] == ["わ", "は"]
    assert readings["へ"][:2] == ["え", "へ"]
    assert runtime.predict_words("はな")[0]["readings"][0][0] == "はな"


def test_analyze_lyric_text_keeps_kana_and_romaji_aligned(runtime):
    from inference.LyricFA.tools.JaG2p import JaG2p

    g2p = JaG2p()
    kana, romaji = g2p.analyze_lyric_text("感情線を抜けて 反戦国 ICBM ラーメン")

    # the lyric matcher consumes these as parallel arrays and indexes the
    # kana list by phonetic position: equal length is the core invariant
    assert len(kana) == len(romaji)
    joined = " ".join(romaji)
    # digraph halves re-merged: じょ is one mora "jo", never ji+yo
    assert "jo" in romaji and "ji yo" not in joined
    # は in 反戦国 keeps the orthographic reading (per-mora conversion used to
    # rewrite every standalone は to わ, giving "wa n se n")
    assert "ha n se n" in joined and "wa n se n" not in joined
    # latin resolves through the model's alnum table instead of leaking the
    # raw non-phoneme token into the phonetics
    assert "icbm" not in romaji and "bi" in romaji
    # prolonged mark repeats the preceding vowel (ラーメン -> ra a me n)
    assert "ra a me n" in joined


def test_particle_rewrite_applies_only_in_word_context(runtime):
    from inference.LyricFA.tools.JaG2p import JaG2p

    g2p = JaG2p()
    # full-text conversion: the kanji word edge before は marks the boundary,
    # so the particle still reads as わ
    assert g2p.convert("私は") == "wa ta shi wa"
    # Matching unspaced kana keeps は literal even if MeCab assigns a particle.
    kana, romaji = g2p.analyze_lyric_text("くらぶはんせん")
    assert "ha n se n" in " ".join(romaji)


def test_ja_reference_lyric_lists_stay_aligned():
    from inference.LyricFA.tools.lyric_matcher import LyricMatcher

    matcher = LyricMatcher("ja")
    data = matcher.process_lyric_text("感情線を抜けて 反戦国 ICBM")
    assert len(data.text_list) == len(data.phonetic_list)
    assert "icbm" not in data.phonetic_list
    assert "wa n se n" not in " ".join(data.phonetic_list)


@requires_tifa
def test_tifa_converter_claims_complete_japanese_runs():
    from inference.TiFA.japanese_onnx import JapaneseOnnxConverter

    conv = JapaneseOnnxConverter(
        dict_path=str(TIFA_MODEL_DIR / "dictionaries" / "japanese_dict_full.txt")
    )
    assert conv.find("普通の世界") == (0, 5)
    assert conv.find("お母さん") == (0, 4)
    assert conv.find("あいしてる") == (0, 5)
    assert conv.find("12年") == (0, 3)
    assert conv.find("hello") is None


@requires_tifa
def test_tifa_converter_emits_unidic_words_with_kana_scripts():
    from inference.TiFA.g2p.encoding import encode_paths
    from inference.TiFA.japanese_onnx import JapaneseOnnxConverter

    conv = JapaneseOnnxConverter(
        dict_path=str(TIFA_MODEL_DIR / "dictionaries" / "japanese_dict_full.txt")
    )
    words = conv.convert("普通の世界")
    assert [word.text for word in words] == ["普通", "の", "世界"]
    for word in words:
        assert word.readings
        groups = word.readings[0].paths[0]
        assert groups
        for group in groups:
            assert group.script and group.phonemes
    # scripts carry kana for per-mora display; phonemes are in-vocab CV pairs
    ordinary = next(word for word in words if word.text == "普通")
    assert [group.script for group in ordinary.readings[0].paths[0]] == ["ふ", "つ"]

    for word in words:
        word.language = "ja"
    from inference.TiFA.lib.vocabulary import Vocabulary
    from inference.TiFA.aligner import GLOBAL_SYMBOLS, STOP_SYMBOLS

    vocabulary = Vocabulary.from_file(TIFA_MODEL_DIR / "vocabulary.json")
    data, lexicon, texts = encode_paths(
        words, vocabulary, "discard", languages=["ja"],
        global_symbols=GLOBAL_SYMBOLS, stop_symbols=STOP_SYMBOLS,
    )
    assert data["paths"].any()
    assert texts == ["普通", "の", "世界"]


@requires_tifa
def test_tifa_converter_beams_reading_candidates():
    """Beam N-best over the scored candidate graph feeds TiFA's polling DP:
    polyphone words carry multiple ranked readings, model-best first."""
    from inference.TiFA.japanese_onnx import JapaneseOnnxConverter

    conv = JapaneseOnnxConverter(
        dict_path=str(TIFA_MODEL_DIR / "dictionaries" / "japanese_dict_full.txt")
    )
    words = conv.convert("私は東京へ行く")
    by_text = {word.text: word for word in words}
    assert len(by_text["私"].readings) >= 2, "polyphone must carry candidates"
    assert [group.script for group in by_text["私"].readings[0].paths[0]] == ["わ", "た", "し"]
    assert [word.text for word in words] == ["私", "は", "東京", "へ", "行く"]
    assert [group.script for group in by_text["行く"].readings[0].paths[0]] == ["い", "く"]
    assert [group.script for group in by_text["は"].readings[0].paths[0]] == ["わ"]
    assert [group.script for group in by_text["へ"].readings[0].paths[0]] == ["え"]


@requires_tifa
def test_tifa_converter_uses_contextual_reading_and_skips_long_marks():
    from inference.TiFA.japanese_onnx import JapaneseOnnxConverter

    conv = JapaneseOnnxConverter(
        dict_path=str(TIFA_MODEL_DIR / "dictionaries" / "japanese_dict_full.txt")
    )
    words = conv.convert("東京タワー")
    assert [word.text for word in words] == ["東京", "タワー"]
    assert [group.script for group in words[0].readings[0].paths[0]] == ["と", "きょ"]
    assert [group.script for group in words[1].readings[0].paths[0]] == ["た", "わ"]


@requires_tifa
def test_tifa_converter_preserves_number_counter_pronunciations():
    from inference.TiFA.japanese_onnx import JapaneseOnnxConverter

    dictionary = TIFA_MODEL_DIR / "dictionaries" / "japanese_dict_full.txt"
    words = JapaneseOnnxConverter(str(dictionary)).convert("3人で10月に会う")
    readings = {word.text: "".join(group.script for group in word.readings[0].paths[0])
                for word in words}
    assert readings["3人"] == "さんにん"
    assert readings["10月"] == "じゅうがつ"


def test_tifa_kana_reading_keeps_dictionary_alternatives(tmp_path):
    from inference.TiFA.japanese_onnx import JapaneseOnnxConverter

    dictionary = tmp_path / "japanese.txt"
    dictionary.write_text("a\ta\na\tA\n", encoding="utf-8")
    word, = JapaneseOnnxConverter(str(dictionary)).convert("あー")
    reading, = word.readings
    assert [[(group.script, group.phonemes) for group in path] for path in reading.paths] == [
        [("あ", ["a"])],
        [("あ", ["A"])],
    ]


@requires_tifa
def test_factory_prefers_onnx_converter_for_kanji():
    from inference.TiFA.g2p_pipeline import build_g2p_pipeline

    pipeline = build_g2p_pipeline(TIFA_MODEL_DIR)
    words = pipeline.convert("普通の世界", languages=["ja"])
    texts = [word.text for word in words]
    assert "普通" in texts and "世界" in texts
    # ONNX readings are beam-ranked candidates: the model's best first,
    # TiFA's scoring DP polls among them against the audio
    ordinary = next(word for word in words if word.text == "普通")
    assert ordinary.readings
    assert [group.script for group in ordinary.readings[0].paths[0]] == ["ふ", "つ"]


def test_jag2p_uses_onnx_backend_for_kanji():
    from inference.LyricFA.tools.JaG2p import JaG2p

    g2p = JaG2p()
    # particle は must read as わ (wa), not orthographic ha
    assert g2p.convert("私は") == "wa ta shi wa"
    moras = g2p.convert("今日はいい天気ですね").split()
    assert moras[:3] == ["kyo", "u", "wa"]
    kana = g2p.split_kana_no_regex("東京タワー")
    assert kana[:4] == ["と", "う", "きょ", "う"]


def test_jag2p_falls_back_to_pyopenjtalk_without_onnx(monkeypatch):
    import importlib.util

    import inference.LyricFA.tools.JaG2p as jag2p_module

    monkeypatch.setattr(jag2p_module, "_get_onnx_runtime", lambda _dir=None: None)
    g2p = jag2p_module.JaG2p()
    moras = g2p.convert("今日はいい天気ですね").split()
    assert moras, "pyopenjtalk fallback must still produce moras"
    if importlib.util.find_spec("pyopenjtalk") is not None:
        assert moras[:1] == ["kyo"]


def test_jag2p_explicit_pyopenjtalk_engine():
    import importlib.util

    from inference.LyricFA.tools.JaG2p import JaG2p

    if importlib.util.find_spec("pyopenjtalk") is None:
        pytest.skip("pyopenjtalk is not installed")
    g2p = JaG2p(engine="pyopenjtalk")
    moras = g2p.convert("今日はいい天気ですね").split()
    assert moras[:1] == ["kyo"]


@requires_tifa
def test_tifa_g2p_pipeline_with_pyopenjtalk():
    import importlib.util
    from inference.TiFA.g2p_pipeline import build_g2p_pipeline

    if importlib.util.find_spec("pyopenjtalk") is None:
        pytest.skip("pyopenjtalk is not installed")
    pipeline = build_g2p_pipeline(TIFA_MODEL_DIR, japanese_g2p_engine="pyopenjtalk")
    words = pipeline.convert("普通の世界", languages=["ja"])
    texts = [w.text for w in words]
    assert "普通" in texts or any("普通" in t for t in texts)

