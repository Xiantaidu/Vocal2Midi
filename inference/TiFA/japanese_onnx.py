"""Convert Kashi readings to TiFA paths compatible with G2pFlow 0.5.1."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from inference.ja_onnx_g2p import get_ja_onnx_runtime
from inference.kashi_g2p_ja.g2p_onnx_runtime import hira, normalize_surface
from inference.kashi_g2p_ja.segmentation import Word
from inference.TiFA.g2p.converters.base import (
    Converter, G2PConversionError, G2PGroup, G2PReading, G2PWord,
)
from inference.TiFA.g2p.converters.dictionary import load_pronunciation_dict
from inference.TiFA.g2p.converters.japanese import _BASE_KANA_TO_ROMAJI, _is_japanese_char
from inference.TiFA.g2p.converters.text import find_run, is_kana
from inference.TiFA.g2p.registry import converter

_BEAM_SIZE = 16
_ROMAJI_KEYS = {
    **_BASE_KANA_TO_ROMAJI,
    "くゎ": "kwa", "ぐゎ": "gwa",
    "ぢゃ": "ja", "ぢゅ": "ju", "ぢょ": "jo", "ぢぇ": "je",
    "づぁ": "za", "づぉ": "zo",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
    "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ゎ": "wa", "ゕ": "ka", "ゖ": "ke",
    "ゟ": "yo ri", "ヿ": "ko to", "ー": "", "゜": "",
    "ヷ": "va", "ヸ": "vi", "ヹ": "ve", "ヺ": "vo",
}
_VOICED = dict(zip("かきくけこさしすせそたちつてとはひふへほうわゐゑを",
                   "がぎぐげござじずぜぞだぢづでどばびぶべぼゔヷヸヹヺ"))
_PLAIN = {voice: plain for plain, voice in _VOICED.items()}
_PLAIN.update(zip("ぱぴぷぺぽ", "はひふへほ"))


@dataclass
class _KanaUnit:
    start: int
    end: int
    tokens: list[tuple[str, str]]


def _kana_units(spelling: str) -> list[_KanaUnit]:
    """Split a reading on romaji dictionary keys and keep their kana labels."""
    text = hira(spelling)
    units = []
    previous_unit = None
    previous_kana = ""
    start = 0
    while start < len(text):
        char = text[start]
        if char in "ゝゞ":
            if previous_unit is None:
                raise KeyError(char)
            plain = _PLAIN.get(previous_kana[0], previous_kana[0])
            initial = _VOICED[plain] if char == "ゞ" else plain
            previous_kana = initial + previous_kana[1:]
            previous_unit.tokens.extend((previous_kana, key) for key in _ROMAJI_KEYS[previous_kana].split())
            previous_unit.end = start + 1
            start += 1
            continue
        pair = text[start:start + 2]
        kana = pair if pair in _ROMAJI_KEYS else char
        end = start + len(kana)
        labels = {"ゟ": ("よ", "り"), "ヿ": ("こ", "と")}.get(kana, (kana,))
        keys = _ROMAJI_KEYS[kana].split()
        unit = _KanaUnit(start, end, list(zip(labels, keys)))
        units.append(unit)
        if keys:
            previous_unit = unit
            previous_kana = labels[-1]
        start = end
    return units


def _kana_only(text: str) -> bool:
    return bool(text) and all(is_kana(char) for char in text)


def _crosses_boundary(left: str, right: str) -> bool:
    try:
        return any(unit.start < len(left) < unit.end for unit in _kana_units(left + right))
    except KeyError:
        return False


def _prepare_words(words: list[Word]) -> list[Word]:
    prepared = []
    for word in words:
        if prepared:
            previous = prepared[-1]
            if (previous.end == word.start and _kana_only(previous.surface)
                    and _kana_only(word.surface) and _crosses_boundary(previous.surface, word.surface)):
                prepared[-1] = Word(previous.start, word.end, previous.surface + word.surface)
                continue
        prepared.append(word)
    return prepared


class JapaneseOnnxConverter(Converter):
    """Return fixed-word candidates with TiFA's kana labels for display."""

    def __init__(self, dict_path: str, model_dir: str | None = None):
        self._phonemes = load_pronunciation_dict(dict_path)
        self._model_dir = model_dir

    def find(self, text: str) -> tuple[int, int] | None:
        return find_run(text, lambda ch: _is_japanese_char(ch) or ch.isdecimal() or "ｦ" <= ch <= "ﾟ")

    def _reading_paths(self, spellings: list[str]) -> list[G2PReading]:
        readings = []
        seen = set()
        for spelling in spellings:
            try:
                tokens = [token for unit in _kana_units(spelling) for token in unit.tokens]
                alternatives = [self._phonemes[key] for _, key in tokens]
            except KeyError:
                continue
            paths = list(dict.fromkeys(tuple(tuple(phones) for phones in path)
                                       for path in product(*alternatives)))
            identity = tuple(key for _, key in tokens), tuple(paths)
            if identity in seen:
                continue
            seen.add(identity)
            readings.append(G2PReading(paths=[
                [G2PGroup(script=kana, phonemes=list(phones))
                 for (kana, _), phones in zip(tokens, path)]
                for path in paths
            ]))
            if len(readings) == _BEAM_SIZE:
                break
        return readings

    def convert(self, text: str) -> list[G2PWord]:
        if not text.strip():
            return []
        runtime = get_ja_onnx_runtime(self._model_dir)
        if runtime is None:
            raise G2PConversionError([text])
        # Keep the original Japanese text and offsets. Vocal2Midi also accepts
        # halfwidth kana and fullwidth decimal digits in mixed lyrics.
        if any("ｦ" <= ch <= "ﾟ" or "０" <= ch <= "９" for ch in text):
            text = normalize_surface(text)
        words = _prepare_words(runtime.segment_words(text))
        ranked, _ = runtime.score_words(text, words, beam_size=_BEAM_SIZE)
        joined = []
        for word, candidates in zip(words, ranked):
            has_pron = _kana_only(word.pronunciation)
            if _kana_only(word.surface):
                spellings = [word.pronunciation, word.surface] if has_pron else [word.surface]
            else:
                spellings = [
                    word.pronunciation if has_pron and hira(spelling) == hira(word.kana) else spelling
                    for _, spelling in candidates if _kana_only(spelling)
                ]
            if not spellings:
                raise G2PConversionError([word.surface])
            if joined and joined[-1][0].end == word.start:
                previous, preceding = joined[-1]
                if any(_crosses_boundary(left, right) for left, right in product(preceding, spellings)):
                    spellings = list(dict.fromkeys(left + right for left, right in product(preceding, spellings)))
                    joined.pop()
                    word = Word(previous.start, word.end, previous.surface + word.surface)
            joined.append((word, spellings))

        out = []
        for word, spellings in joined:
            readings = self._reading_paths(spellings)
            if not readings:
                raise G2PConversionError([word.surface])
            sounded = [G2PReading(paths=[path for path in reading.paths if path]) for reading in readings]
            sounded = [reading for reading in sounded if reading.paths]
            if sounded:
                out.append(G2PWord(word.surface, readings=sounded))
        return out


@converter(id="japanese-onnx", language="ja")
class RegisteredJapaneseOnnxConverter(JapaneseOnnxConverter):
    """Register the local Kashi converter in TiFA."""
