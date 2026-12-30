"""Load the packaged UniDic and determine word boundaries before scoring."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from threading import local

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNIDIC_DIR = PROJECT_ROOT / "models" / "unidic" / "2025.12"
UNIDIC_FILES = ("sys.dic", "unk.dic", "matrix.bin", "char.bin", "dicrc")
_taggers = local()


def create_unidic_tagger(dictionary: str | Path = UNIDIC_DIR):
    import fugashi

    directory = Path(dictionary).resolve()
    missing = [name for name in UNIDIC_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete UniDic in {directory}: {', '.join(missing)}")
    rc = directory / "mecabrc"
    rc_path = rc.as_posix() if rc.is_file() else os.devnull
    return fugashi.Tagger(f'-r "{rc_path}" -d "{directory.as_posix()}"')


@dataclass(frozen=True)
class Word:
    start: int
    end: int
    surface: str
    pronunciation: str = ""
    particle: bool = False
    kana: str = ""


def segment(text: str, dictionary: Path, counters: frozenset[str]) -> list[Word]:
    # MeCab taggers are mutable. A runtime may serve concurrent workers.
    if getattr(_taggers, "dictionary", None) != dictionary:
        _taggers.tagger = create_unidic_tagger(dictionary)
        _taggers.dictionary = dictionary
    words = []
    cursor = 0
    for node in _taggers.tagger(text):
        surface = str(node.surface)
        start = text.index(surface, cursor)
        cursor = start + len(surface)
        pron = getattr(node.feature, "pron", "") or ""
        kana = getattr(node.feature, "kana", "") or ""
        word = Word(start, cursor, surface,
                    pronunciation="" if pron in ("*", "-") else pron,
                    particle=getattr(node.feature, "pos1", "") == "助詞",
                    kana="" if kana in ("*", "-") else kana)
        if words and words[-1].end == start and words[-1].surface.isdecimal():
            previous = words[-1]
            if surface.isdecimal() or surface in counters:
                pronunciation = previous.pronunciation + word.pronunciation
                if not previous.pronunciation or not word.pronunciation:
                    pronunciation = ""
                kana = previous.kana + word.kana if previous.kana and word.kana else ""
                words[-1] = Word(previous.start, cursor, text[previous.start:cursor], pronunciation, kana=kana)
                continue
        words.append(word)
    return words
