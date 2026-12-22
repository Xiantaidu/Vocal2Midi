import gc
import pathlib
import sys
import traceback

import librosa
import numpy as np

ROOT_DIR = pathlib.Path(__file__).parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.io.note_io import NoteInfo, pad_1d_arrays
from inference.game.alignment_utils import align_notes_to_words
from inference.game.ggml_runtime import GameGgmlModel
import logging

logger = logging.getLogger(__name__)


_SINGABLE_JA_PHONEMES = {"a", "i", "u", "e", "o"}
_SINGABLE_ZH_FALLBACK_VOWELS = set("aeiouv")
# ARPABET vowels in the English CMU dict (ds_cmudict-07b.txt).
_SINGABLE_EN_PHONEMES = {
    "aa", "ae", "ah", "ao", "aw", "ax", "ay",
    "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw",
}
_NON_SINGABLE_WORD_TOKENS = {"SP", "AP", "EP", "br", "sil", "pau"}


def _normalize_ts(ts) -> list[float]:
    if ts is None:
        return []
    if hasattr(ts, "tolist"):
        ts = ts.tolist()
    return [float(t) for t in ts]


def _resolve_game_language_id(game_model: GameGgmlModel, language: str | None = None) -> int:
    # The GAME model config carries a language id map (en/ja/yue/zh), but it is
    # intentionally NOT used: GAME runs language-neutral.
    del game_model, language
    return 0


def _normalize_phone_text(phone_text: str) -> str:
    return str(phone_text or "").split("/")[-1].strip()


def _is_singable_phone(phone_text: str, language: str | None) -> bool:
    phone_raw = _normalize_phone_text(phone_text)
    phone = phone_raw.lower()
    lang = (language or "").lower()

    if not phone or phone == "sp":
        return False
    if lang == "ja":
        return phone in _SINGABLE_JA_PHONEMES or phone_raw == "N"
    if lang == "en":
        # ARPABET: consonants like "v" must not be treated as vowels (the zh
        # fallback would match the letter "v" inside the phone name).
        return phone in _SINGABLE_EN_PHONEMES

    if phone in {"n", "ng", "m"}:
        return False
    return any(ch in _SINGABLE_ZH_FALLBACK_VOWELS for ch in phone)


def _find_word_nucleus_start(word, language: str | None) -> float | None:
    phonemes = getattr(word, "phonemes", None) or []
    for phoneme in phonemes:
        if _is_singable_phone(getattr(phoneme, "text", ""), language):
            return float(phoneme.start)
    if (language or "").lower() == "yue":
        # Syllabic nasals in Cantonese (m, ng) act as nucleus when no other vowel is present
        for phoneme in phonemes:
            p_text = _normalize_phone_text(getattr(phoneme, "text", "")).lower()
            if p_text in {"m", "ng"}:
                return float(phoneme.start)
    return None


def _english_syllable_chunks(word):
    """Split one aligned English word into per-syllable time chunks.

    Each chunk starts at its vowel nucleus while an inter-syllable onset stays
    in the preceding chunk, so word-initial consonants are sung inside the
    previous note. Returns [(start, end), ...] or None when no singable vowel.
    """
    phones = getattr(word, "phonemes", None) or []
    if not phones:
        return None

    vowel_idx = [i for i, ph in enumerate(phones) if _is_singable_phone(getattr(ph, "text", ""), "en")]
    if not vowel_idx:
        return None

    bounds = [float(phones[vowel_idx[0]].start)]
    for k in range(1, len(vowel_idx)):
        bounds.append(float(phones[vowel_idx[k]].start))
    bounds.append(float(word.end))
    return list(zip(bounds, bounds[1:]))


def _extract_vowel_boundaries_english(result_word, original_chars: list[str]):
    """Per-syllable chunk boundaries for English.

    Each chunk becomes one align unit for GAME; chunk 0 carries the whole word
    as its lyric and every later chunk carries "+" (the syllable-position
    marker). Melisma notes inside a chunk use the caller's sustain symbol.
    """
    word_durs = []
    word_vuvs = []
    lyrics = []

    char_idx = 0
    last_end = 0.0

    for i, word in enumerate(result_word):
        if word.text in _NON_SINGABLE_WORD_TOKENS:
            if word.end > last_end:
                word_durs.append(word.end - last_end)
                word_vuvs.append(0)
                lyrics.append("")
                last_end = word.end
            continue

        lyric = word.text
        if char_idx < len(original_chars):
            while char_idx < len(original_chars) and original_chars[char_idx].lower() != word.text.lower():
                char_idx += 1
            if char_idx < len(original_chars):
                lyric = original_chars[char_idx]
                char_idx += 1

        chunks = _english_syllable_chunks(word)
        if chunks is None:
            if word.end > last_end:
                word_durs.append(word.end - last_end)
                word_vuvs.append(0)
                lyrics.append("")
                last_end = word.end
            continue

        # The final chunk extends to the next singable word's vowel nucleus, so
        # that word's onset consonants are sung inside this note (no vuvs=0 hole
        # per word boundary); after SP/AP the caller's gap entry applies.
        note_end = float(word.end)
        if i + 1 < len(result_word) and result_word[i + 1].text not in _NON_SINGABLE_WORD_TOKENS:
            next_nucleus = _find_word_nucleus_start(result_word[i + 1], "en")
            if next_nucleus is not None:
                note_end = max(note_end, float(next_nucleus))
        chunks[-1] = (chunks[-1][0], note_end)

        if chunks[0][0] > last_end + 0.005:
            word_durs.append(chunks[0][0] - last_end)
            word_vuvs.append(0)
            lyrics.append("")
        elif chunks[0][0] < last_end:
            chunks[0] = (last_end, max(chunks[0][1], last_end + 0.001))

        for k, (chunk_start, chunk_end) in enumerate(chunks):
            if chunk_end <= chunk_start:
                continue
            word_durs.append(chunk_end - chunk_start)
            word_vuvs.append(1)
            lyrics.append(lyric if k == 0 else "+")
        last_end = chunks[-1][1]

    return word_durs, word_vuvs, lyrics


_GAME_MODEL_CACHE: dict[tuple[str, str], GameGgmlModel] = {}


def load_game_model(model_dir: str, device=None, use_cache: bool = True):
    """Load the native game.cpp (GAME-ggml) runtime.

    Cached in-process: the long-lived ``game_ggml_cli serve`` process keeps
    the GGUF weights resident (Vulkan on Windows/Linux, Metal on macOS) across
    songs.  ``device`` is still part of the cache key for API compatibility;
    the native runtime selects the best backend it was built with.
    """
    resolved = str(pathlib.Path(model_dir))
    key = (resolved, str(device or "").strip().lower() or "auto")
    if use_cache:
        cached = _GAME_MODEL_CACHE.get(key)
        if cached is not None:
            logger.info(f"Reusing cached GAME model from '{resolved}'.")
            return cached

    logger.info(f"Loading GAME ggml runtime from '{model_dir}'...")
    try:
        model = GameGgmlModel(pathlib.Path(model_dir), requested_device=device)
    except Exception as e:
        raise RuntimeError(
            f"Error loading GAME ggml runtime: {e}\n"
            "Please ensure the GAME ggml directory contains game_ggml_cli, "
            "game_medium.gguf and config.json. Run "
            "`python scripts/download_game_runtime.py` to fetch the "
            "full-precision (non-Q8) Vulkan/Metal package."
        )

    logger.info(f"GAME ggml runtime loaded successfully with provider: {model.provider_name}.")
    if use_cache:
        _GAME_MODEL_CACHE[key] = model
    return model


def release_game_models() -> None:
    """Drop every cached GAME suite so its sessions leave VRAM."""
    while _GAME_MODEL_CACHE:
        _key, model = _GAME_MODEL_CACHE.popitem()
        shutdown = getattr(model, "shutdown", None)
        if callable(shutdown):
            shutdown()
        del model
    gc.collect()


def extract_vowel_boundaries(result_word, original_chars: list[str], language: str | None = None):
    if (language or "").lower() == "en":
        return _extract_vowel_boundaries_english(result_word, original_chars)

    word_durs = []
    word_vuvs = []
    lyrics = []

    char_idx = 0
    last_end = 0.0

    ignore_tokens = _NON_SINGABLE_WORD_TOKENS
    is_romaji = (
        (language or "").lower() == "ja"
        and len(original_chars) > 0
        and all(c.isascii() or c == "" for c in original_chars)
        and all(w.text.isascii() for w in result_word if w.text and w.text not in ignore_tokens)
    )

    for i, word in enumerate(result_word):
        if word.text in ignore_tokens:
            if word.end > last_end:
                word_durs.append(word.end - last_end)
                word_vuvs.append(0)
                lyrics.append("")
                last_end = word.end
            continue

        vowel_start = _find_word_nucleus_start(word, language)
        if vowel_start is None:
            if word.end > last_end:
                word_durs.append(word.end - last_end)
                word_vuvs.append(0)
                lyrics.append("")
                last_end = word.end
            # Display tokens pair with singable words by position: a skipped
            # word still owns its token, else every later lyric shifts by one.
            if not is_romaji and char_idx < len(original_chars):
                char_idx += 1
            continue

        if vowel_start > last_end + 0.005:
            word_durs.append(vowel_start - last_end)
            word_vuvs.append(0)
            lyrics.append("")
        elif vowel_start < last_end:
            vowel_start = last_end

        next_vowel_start = word.end
        if i + 1 < len(result_word):
            next_w = result_word[i + 1]
            if next_w.text not in ignore_tokens:
                next_nucleus_start = _find_word_nucleus_start(next_w, language)
                if next_nucleus_start is not None:
                    next_vowel_start = next_nucleus_start

        note_end = next_vowel_start
        if i + 1 < len(result_word) and result_word[i + 1].text in ignore_tokens:
            note_end = word.end

        dur = note_end - vowel_start
        if dur < 0:
            dur = 0.0
        if dur <= 0:
            # A zero-length voiced entry cannot carry a note; drop it but keep
            # consuming its display token so the later lyrics stay paired.
            if not is_romaji and char_idx < len(original_chars):
                char_idx += 1
            continue

        word_durs.append(dur)
        word_vuvs.append(1)

        if is_romaji:
            while char_idx < len(original_chars) and original_chars[char_idx].lower() != word.text.lower():
                char_idx += 1
            if char_idx < len(original_chars):
                lyrics.append(original_chars[char_idx])
                char_idx += 1
            else:
                lyrics.append(word.text)
        else:
            if char_idx < len(original_chars):
                lyrics.append(original_chars[char_idx])
                char_idx += 1
            else:
                lyrics.append(word.text)

        last_end = note_end

    return word_durs, word_vuvs, lyrics


def _run_game_inference_batch(
    *,
    game_model: GameGgmlModel,
    waveforms_np: list[np.ndarray],
    waveform_durations_np: list[float],
    known_durations_np: list[np.ndarray] | None,
    seg_threshold: float,
    seg_radius: float,
    est_threshold: float,
    ts,
    language: str | None = None,
):
    padded_wavs = pad_1d_arrays(waveforms_np).astype(np.float32, copy=False)
    padded_kd = None
    if known_durations_np is not None:
        padded_kd = pad_1d_arrays(known_durations_np, pad_value=0.0).astype(np.float32, copy=False)

    boundary_radius = int(round(seg_radius / game_model.timestep))
    return game_model.infer_batch(
        waveforms=padded_wavs,
        durations=np.asarray(waveform_durations_np, dtype=np.float32),
        known_durations=padded_kd,
        boundary_threshold=float(seg_threshold),
        boundary_radius=boundary_radius,
        score_threshold=float(est_threshold),
        language=_resolve_game_language_id(game_model, language),
        ts=_normalize_ts(ts),
    )


def extract_chunk_notes(
    chunks,
    sr,
    game_model,
    ts,
    seg_threshold,
    seg_radius,
    est_threshold,
    batch_size=4,
    cancel_checker=None,
    language=None,
):
    """Run GAME on every chunk without lyric constraints.

    Returns one note list per chunk (same order as ``chunks``) with absolute
    onsets and empty lyrics; lyrics are mapped onto these notes afterwards, so
    alignment errors can no longer bend the transcribed melody.
    """
    logger.info("[Hybrid Pipeline] Extracting notes with GAME ggml...")

    chunk_notes = [[] for _ in chunks]
    batch_infos = []
    for chunk_idx, chunk in enumerate(chunks):
        if cancel_checker and cancel_checker():
            raise InterruptedError("GAME task cancelled")
        batch_infos.append(
            {
                "chunk_idx": chunk_idx,
                "waveform": chunk["waveform"],
                "waveform_duration": len(chunk["waveform"]) / sr,
                "offset": chunk["offset"],
            }
        )

    for i in range(0, len(batch_infos), batch_size):
        if cancel_checker and cancel_checker():
            raise InterruptedError("GAME task cancelled")
        batch = batch_infos[i : i + batch_size]

        waveforms_np = [info["waveform"] for info in batch]
        waveform_durations_np = [info["waveform_duration"] for info in batch]
        known_durations_np = [np.zeros(1, dtype=np.float32) for _ in batch]

        try:
            batch_results = _run_game_inference_batch(
                game_model=game_model,
                waveforms_np=waveforms_np,
                waveform_durations_np=waveform_durations_np,
                known_durations_np=known_durations_np,
                seg_threshold=seg_threshold,
                seg_radius=seg_radius,
                est_threshold=est_threshold,
                ts=ts,
                language=language,
            )
        except Exception:
            logger.error("Error during GAME ggml inference batch:", exc_info=True)
            raise

        for result, info in zip(batch_results, batch):
            durations, presence, scores = result
            valid = durations > 0
            note_dur = durations[valid].tolist()
            note_presence = presence[valid].tolist()
            note_scores = scores[valid].tolist()
            if not note_dur:
                logger.warning(f"[Warning] GAME returned no note durations for chunk at {info['offset']:.2f}s; skipping.")
                continue

            notes = chunk_notes[info["chunk_idx"]]
            current_onset = info["offset"]
            for n_dur, n_presence, n_score in zip(note_dur, note_presence, note_scores):
                if n_presence:
                    notes.append(
                        NoteInfo(
                            onset=current_onset,
                            offset=current_onset + n_dur,
                            pitch=float(n_score),
                            lyric="",
                        )
                    )
                current_onset += n_dur

    return chunk_notes


def extract_pitches_and_align(
    chunks,
    sr,
    pred_dict,
    chars_dict,
    game_model,
    ts,
    seg_threshold,
    seg_radius,
    est_threshold,
    batch_size=4,
    cancel_checker=None,
    language=None,
):
    """Run the legacy lyric-duration-constrained GAME note extraction.

    The return value is a flat note list and the chunk indexes for which GAME
    produced a usable lyric-constrained result. Callers can run the ordinary
    pitch-only extraction for the remaining chunks.
    """
    logger.info("[Hybrid Pipeline] Extracting lyric-constrained pitches with GAME ggml...")
    sustain_lyric = "-"
    batch_infos = []
    processed_chunk_indices = set()

    for chunk_index, chunk in enumerate(chunks):
        if cancel_checker and cancel_checker():
            raise InterruptedError("GAME task cancelled")
        stem = f"chunk_{chunk_index}"
        prediction = (pred_dict or {}).get(stem)
        if prediction is None or not prediction[2]:
            logger.warning("[Warning] %s: missing or empty alignment; skipping lyric-constrained extraction.", stem)
            continue

        word_durations, word_vuvs, lyrics = extract_vowel_boundaries(
            prediction[2], (chars_dict or {}).get(stem, []), language=language
        )
        if not word_durations:
            logger.warning("[Warning] %s: no usable word durations; skipping lyric-constrained extraction.", stem)
            continue

        batch_infos.append(
            {
                "chunk_idx": chunk_index,
                "waveform": chunk["waveform"],
                "waveform_duration": len(chunk["waveform"]) / sr,
                "word_durations": word_durations,
                "known_durations": np.asarray(word_durations, dtype=np.float32),
                "offset": chunk["offset"],
                "word_vuvs": word_vuvs,
                "lyrics": lyrics,
            }
        )

    notes: list[NoteInfo] = []
    for start in range(0, len(batch_infos), batch_size):
        if cancel_checker and cancel_checker():
            raise InterruptedError("GAME task cancelled")
        batch = batch_infos[start : start + batch_size]
        try:
            batch_results = _run_game_inference_batch(
                game_model=game_model,
                waveforms_np=[item["waveform"] for item in batch],
                waveform_durations_np=[item["waveform_duration"] for item in batch],
                known_durations_np=[item["known_durations"] for item in batch],
                seg_threshold=seg_threshold,
                seg_radius=seg_radius,
                est_threshold=est_threshold,
                ts=ts,
                language=language,
            )
        except Exception:
            logger.error("Error during lyric-constrained GAME ggml inference batch:", exc_info=True)
            raise

        for result, item in zip(batch_results, batch):
            durations, presence, scores = result
            valid = durations > 0
            note_durations = durations[valid].tolist()
            if not note_durations:
                logger.warning("[Warning] GAME returned no note durations for chunk at %.2fs; skipping.", item["offset"])
                continue

            note_sequence = [
                librosa.midi_to_note(float(pitch), unicode=False, cents=True) if voiced else "rest"
                for pitch, voiced in zip(scores[valid], presence[valid])
            ]
            aligned_sequence, aligned_durations, slurs = align_notes_to_words(
                item["word_durations"],
                item["word_vuvs"],
                note_sequence,
                note_durations,
                apply_word_uv=True,
                assign_by_onset=False,
            )

            lyric_index = 0
            current_onset = item["offset"]
            pending_lyric = ""
            for note_text, duration, slur in zip(aligned_sequence, aligned_durations, slurs):
                if slur == 0:
                    if lyric_index < len(item["lyrics"]):
                        lyric = item["lyrics"][lyric_index]
                        pending_lyric = lyric if item["word_vuvs"][lyric_index] == 1 else ""
                    else:
                        pending_lyric = ""
                    lyric_index += 1

                if note_text != "rest":
                    pitch = librosa.note_to_midi(note_text, round_midi=False)
                    lyric = pending_lyric or sustain_lyric
                    pending_lyric = ""
                    can_merge = (
                        notes
                        and abs(notes[-1].offset - current_onset) < 0.01
                        and abs(notes[-1].pitch - pitch) < 0.1
                        and lyric == sustain_lyric
                    )
                    if can_merge:
                        notes[-1].offset += duration
                    else:
                        notes.append(
                            NoteInfo(
                                onset=current_onset,
                                offset=current_onset + duration,
                                pitch=pitch,
                                lyric=lyric,
                            )
                        )
                current_onset += duration
            processed_chunk_indices.add(item["chunk_idx"])

    return notes, processed_chunk_indices


def extract_pitches_only(
    chunks,
    sr,
    game_model,
    ts,
    seg_threshold,
    seg_radius,
    est_threshold,
    batch_size=4,
    cancel_checker=None,
    language=None,
):
    """Flat list of the GAME notes of every chunk, without lyrics."""
    chunk_notes = extract_chunk_notes(
        chunks, sr, game_model, ts,
        seg_threshold, seg_radius, est_threshold, batch_size,
        cancel_checker=cancel_checker,
        language=language,
    )
    return [note for notes in chunk_notes for note in notes]
