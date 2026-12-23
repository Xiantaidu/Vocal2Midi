from dataclasses import dataclass, field

import textgrid

from inference.TiFA.textgrid import save_full_song_textgrid


@dataclass
class Phone:
    start: float
    end: float
    text: str


@dataclass
class Word:
    start: float
    end: float
    text: str
    phonemes: list = field(default_factory=list)


def test_full_song_textgrid_restores_slice_offsets_and_keeps_cut_silence_blank(tmp_path):
    chunks = [
        {"offset": 1.0, "waveform": [0.0] * 200},
        {"offset": 4.0, "waveform": [0.0] * 200},
    ]
    predictions = {
        "chunk_0": (
            tmp_path / "chunk_0.wav",
            2.0,
            [Word(0.2, 1.2, "歌词一", [Phone(0.2, 0.6, "a"), Phone(0.6, 1.2, "i")])],
        ),
        "chunk_1": (
            tmp_path / "chunk_1.wav",
            2.0,
            [Word(0.0, 1.0, "歌词二", [Phone(0.0, 0.4, "u"), Phone(0.4, 1.0, "e")])],
        ),
    }
    output = tmp_path / "song.TextGrid"

    save_full_song_textgrid(predictions, chunks, 7.0, output, sample_rate=100)

    grid = textgrid.TextGrid.fromFile(str(output))
    words = grid.getFirst("words")
    phones = grid.getFirst("phones")
    assert grid.maxTime == 7.0
    assert [(interval.minTime, interval.maxTime, interval.mark) for interval in words] == [
        (0.0, 1.2, ""),
        (1.2, 2.2, "歌词一"),
        (2.2, 4.0, ""),
        (4.0, 5.0, "歌词二"),
        (5.0, 7.0, ""),
    ]
    assert [(interval.minTime, interval.maxTime, interval.mark) for interval in phones] == [
        (0.0, 1.2, ""),
        (1.2, 1.6, "a"),
        (1.6, 2.2, "i"),
        (2.2, 4.0, ""),
        (4.0, 4.4, "u"),
        (4.4, 5.0, "e"),
        (5.0, 7.0, ""),
    ]


def test_full_song_textgrid_accepts_layout_only_chunks_with_num_samples(tmp_path):
    """Batch slicing strips chunk audio and leaves only num_samples in the layout."""
    chunks = [{"offset": 1.0, "waveform": None, "num_samples": 200}]
    predictions = {
        "chunk_0": (
            tmp_path / "chunk_0.wav",
            2.0,
            [Word(0.2, 1.2, "歌词一", [Phone(0.2, 0.6, "a"), Phone(0.6, 1.2, "i")])],
        ),
    }
    output = tmp_path / "song.TextGrid"

    save_full_song_textgrid(predictions, chunks, 7.0, output, sample_rate=100)

    grid = textgrid.TextGrid.fromFile(str(output))
    words = [(i.minTime, i.maxTime, i.mark) for i in grid.getFirst("words") if i.mark]
    phones = [(i.minTime, i.maxTime, i.mark) for i in grid.getFirst("phones") if i.mark]
    assert words == [(1.2, 2.2, "歌词一")]
    assert phones == [(1.2, 1.6, "a"), (1.6, 2.2, "i")]
