from inference.LyricFA.tools.ZhG2p import ZhG2p
from inference.LyricFA.tools.JaG2p import JaG2p, KATA_TO_ROMAJI
from inference.LyricFA.tools.lyric_matcher import LyricMatcher
from inference.t2s_utils import traditional_to_simplified

import re
import logging

logger = logging.getLogger(__name__)

_zh_g2p = None
_ja_g2p = None
_ROMAJI_TO_KANA_MORA = {}

# English words for the HFA CMU dictionary: letters joined by apostrophes/hyphens
# (e.g. don't, world-class), lowercased. Curly apostrophes are normalized.
_ENGLISH_DICT_WORD_RE = re.compile(r"[A-Za-z]+(?:['\-][A-Za-z]+)*")


def _split_english_words(text: str) -> list[str]:
    """Split English ASR/reference text into lowercase CMU-dictionary-friendly words."""
    cleaned = str(text or "").replace("’", "'")
    return [word.lower() for word in _ENGLISH_DICT_WORD_RE.findall(cleaned)]

for _kata_token, _romaji_token in KATA_TO_ROMAJI.items():
    _ROMAJI_TO_KANA_MORA.setdefault(_romaji_token.lower(), JaG2p._katakana_to_hiragana(_kata_token))
_ROMAJI_TO_KANA_MORA.setdefault("n", "ん")


def _normalize_asr_phoneme_token(token: str) -> str:
    t = (token or "").strip()
    if not t:
        return ""
    low = t.lower()
    # HFA phoneme mode uses SP as silence separator; 'sil' is not a vocab token.
    if low in {"sil", "sp", "pau", "br"}:
        return "SP"
    if low == "ap":
        return "AP"
    if low == "ep":
        return "EP"
    if low in {"<blank>", "pad", "<unk>", "unk"}:
        return ""
    return t


def _phoneme_tokens_to_romaji_moras(tokens):
    """Convert phoneme-ASR token stream to romaji-mora tokens for HFA dictionary mode."""
    if not tokens:
        return []

    vowel_map = {"a": "a", "i": "i", "u": "u", "e": "e", "o": "o", "I": "i", "U": "u"}
    special_join = {
        ("sh", "a"): "sha", ("sh", "i"): "shi", ("sh", "u"): "shu", ("sh", "e"): "she", ("sh", "o"): "sho",
        ("ch", "a"): "cha", ("ch", "i"): "chi", ("ch", "u"): "chu", ("ch", "e"): "che", ("ch", "o"): "cho",
        ("j", "a"): "ja", ("j", "i"): "ji", ("j", "u"): "ju", ("j", "e"): "je", ("j", "o"): "jo",
        ("ts", "u"): "tsu",
        # Canonical Japanese romaji for CV combinations that should not surface as
        # raw phoneme concatenations like "nyi / ryi / hyi / myi".
        ("k", "i"): "ki", ("g", "i"): "gi",
        ("s", "i"): "shi", ("z", "i"): "ji",
        ("t", "i"): "ti", ("d", "i"): "di",
        ("n", "i"): "ni", ("h", "i"): "hi",
        ("b", "i"): "bi", ("p", "i"): "pi",
        ("m", "i"): "mi", ("r", "i"): "ri",
        ("f", "u"): "fu",
        # Palatal-series + i are usually represented by their base i-row kana.
        ("ky", "i"): "ki", ("gy", "i"): "gi",
        ("ny", "i"): "ni", ("hy", "i"): "hi",
        ("my", "i"): "mi", ("ry", "i"): "ri",
        ("by", "i"): "bi", ("py", "i"): "pi",
        ("ty", "i"): "chi", ("ty", "u"): "chu", ("ty", "o"): "cho",
        ("dy", "i"): "ji", ("dy", "u"): "ju", ("dy", "o"): "jo",
    }
    consonants = {
        "b", "by", "ch", "d", "dy", "f", "fy", "g", "gw", "gy", "h", "hy", "j", "k", "kw", "ky",
        "m", "my", "n", "ny", "p", "py", "r", "ry", "s", "sh", "t", "ts", "ty", "v", "w", "y", "z"
    }

    out = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "SP":
            i += 1
            continue
        if t in {"AP", "EP"}:
            out.append(t)
            i += 1
            continue
        if t == "N":
            out.append("n")
            i += 1
            continue
        if t == "cl":
            out.append("cl")
            i += 1
            continue
        if t in vowel_map:
            out.append(vowel_map[t])
            i += 1
            continue

        if i + 1 < len(tokens) and tokens[i + 1] in vowel_map and t in consonants:
            v_raw = tokens[i + 1]
            v = vowel_map[v_raw]
            out.append(special_join.get((t, v), f"{t}{v}"))
            i += 2
            continue

        out.append(t.lower())
        i += 1

    return out


def _align_direct_phoneme_moras_with_matcher(
    language,
    lyric_output_mode,
    matcher,
    romaji_moras,
    hint_start=None,
):
    """Try to snap direct phoneme-ASR mora output to the provided reference lyrics."""
    if not matcher or not romaji_moras:
        return None

    # AP/EP are not part of lyric pronunciations and hurt sequence matching.
    asr_phonetic = [t for t in romaji_moras if t not in {"AP", "EP"}]
    if not asr_phonetic:
        return None

    span_fn = getattr(matcher, "align_lyric_with_asr_span", None)
    if callable(span_fn):
        matched_text, matched_phonetic, match_start, match_end, reason = span_fn(
            asr_phonetic=asr_phonetic,
            lyric_text=matcher.lyric_text_list,
            lyric_phonetic=matcher.lyric_phonetic_list,
            hint_start=hint_start,
        )
    else:
        match_start, match_end = None, None
        matched_text, matched_phonetic, reason = matcher.align_lyric_with_asr(
            asr_phonetic=asr_phonetic,
            lyric_text=matcher.lyric_text_list,
            lyric_phonetic=matcher.lyric_phonetic_list,
        )
    if not matched_phonetic:
        return None

    chars = _select_matched_display_tokens(language, lyric_output_mode, matched_text, matched_phonetic)
    return {
        "matched_text": matched_text,
        "matched_phonetic": matched_phonetic,
        "match_start": match_start,
        "match_end": match_end,
        "reason": reason or "",
        "chars": chars,
    }


def _direct_moras_to_display_tokens(language, lyric_output_mode, romaji_moras):
    mode = _normalize_lyric_output_mode(language, lyric_output_mode)
    filtered = [str(token).lower() for token in romaji_moras if token and token not in {"AP", "EP", "SP"}]
    if language == "ja" and mode == "kana":
        return [_ROMAJI_TO_KANA_MORA.get(token, token) for token in filtered]
    return filtered


def _normalize_lyric_output_mode(language, lyric_output_mode):
    language = (language or "zh").lower()
    mode = (lyric_output_mode or "").lower()
    valid_modes = {
        "zh": {"pinyin", "hanzi"},
        "zh-pinyin": {"pinyin"},
        "ja": {"romaji", "kana"},
        "en": {"word"},
        "yue": {"jyutping", "hanzi"},
    }
    defaults = {"zh": "hanzi", "zh-pinyin": "pinyin", "ja": "romaji", "en": "word", "yue": "hanzi"}
    return mode if mode in valid_modes.get(language, set()) else defaults.get(language, "hanzi")


def _build_display_tokens(text, language, lyric_output_mode, g2p_model):
    mode = _normalize_lyric_output_mode(language, lyric_output_mode)
    if language == "en":
        return _split_english_words(text)
    if language == "ja":
        if mode == "kana" and hasattr(g2p_model, "split_kana_no_regex"):
            return g2p_model.split_kana_no_regex(text)
        return g2p_model.convert(text, include_tone=False, convert_number=True).split()
    if language == "yue":
        if mode == "jyutping":
            return g2p_model.convert(text, include_tone=False, convert_number=True).split()
        return g2p_model.split_string_no_regex(text)

    if mode == "pinyin":
        return g2p_model.convert(text, include_tone=False, convert_number=True).split()
    return g2p_model.split_string_no_regex(text)


def _select_matched_display_tokens(language, lyric_output_mode, matched_text, matched_phonetic):
    mode = _normalize_lyric_output_mode(language, lyric_output_mode)
    phonetic_mode = (
        (language == "zh" and mode == "pinyin")
        or (language == "zh-pinyin")
        or (language == "ja" and mode == "romaji")
        or (language == "yue" and mode == "jyutping")
        or language == "en"
    )
    source = matched_phonetic if phonetic_mode else matched_text
    return source.split() if source else []


def _join_display_tokens(language, lyric_output_mode, tokens):
    mode = _normalize_lyric_output_mode(language, lyric_output_mode)
    if (
        (language == "zh" and mode == "pinyin")
        or language == "zh-pinyin"
        or (language == "ja" and mode == "romaji")
        or (language == "yue" and mode == "jyutping")
        or language == "en"
    ):
        return " ".join(tokens)
    return "".join(tokens)

def get_zh_g2p():
    global _zh_g2p
    if _zh_g2p is None:
        _zh_g2p = ZhG2p("mandarin")
    return _zh_g2p

_yue_g2p = None

def get_yue_g2p():
    global _yue_g2p
    if _yue_g2p is None:
        _yue_g2p = ZhG2p("cantonese")
    return _yue_g2p

def get_ja_g2p(engine: str = "kashi-g2p-onnx", model_dir=None):
    global _ja_g2p
    norm_engine = str(engine or "kashi-g2p-onnx").strip().lower()
    if (
        _ja_g2p is None
        or getattr(_ja_g2p, "engine", None) != norm_engine
        or getattr(_ja_g2p, "model_dir", None) != model_dir
    ):
        _ja_g2p = JaG2p(engine=norm_engine, model_dir=model_dir)
    return _ja_g2p

def create_lyric_matcher(language, original_lyrics, **kwargs):
    """
    Creates and initializes a LyricMatcher if original_lyrics is provided.
    """
    matcher = None
    if original_lyrics and original_lyrics.strip():
        matcher_lang = language if language in ["zh", "en", "ja", "yue"] else "zh"
        matcher = LyricMatcher(matcher_lang, **kwargs)
        lyric_data = matcher.process_lyric_text(original_lyrics)
        matcher.lyric_text_list = lyric_data.text_list
        matcher.lyric_phonetic_list = lyric_data.phonetic_list
    return matcher

def process_asr_to_phonemes(
    all_results,
    chunk_indices,
    temp_dir_path,
    language,
    matcher,
    lyric_output_mode=None,
    use_asr_phonemes=False,
    write_asr_phoneme_lab=False,
    japanese_g2p_engine="kashi-g2p-onnx",
    kashi_g2p_model_path="",
):
    """
    Processes batched ASR text, aligns with original lyrics if available, 
    and generates .lab phoneme files.
    """
    # English uses dictionary word lookups inside HubertFA, so its G2P model is
    # unnecessary here; the .lab content is the lowercased word sequence itself.
    g2p_model = None
    if language == "ja":
        g2p_model = get_ja_g2p(engine=japanese_g2p_engine, model_dir=kashi_g2p_model_path)
    elif language == "yue":
        g2p_model = get_yue_g2p()
    elif language != "en":
        g2p_model = get_zh_g2p()

    def _convert_to_lab_text(text_value: str) -> str:
        if language == "en":
            return " ".join(_split_english_words(text_value))
        return g2p_model.convert(text_value, include_tone=False, convert_number=True)

    chars_dict = {}
    chunk_logs = []
    lyric_cursor = None

    def _extract_text(res):
        if res is None:
            return ""
                                    
        text_attr = getattr(res, "text", None)
        if text_attr is not None:
            return str(text_attr)
                              
        if isinstance(res, dict):
            text_val = res.get("text") or res.get("transcript") or ""
            return str(text_val)
            
        return str(res)
    
    for idx, res in enumerate(all_results):
        chunk_idx = chunk_indices[idx]
        stem = f"chunk_{chunk_idx}"
        matched_lyric_text = ""
        matched_lyric_phonetic = ""
        match_reason = ""
        
        raw_text = _extract_text(res)
        if language == "yue":
            raw_text = traditional_to_simplified(raw_text)
        text = raw_text
        direct_phoneme_tokens = []
        if use_asr_phonemes and isinstance(res, dict):
            tokens = res.get("phonemes")
            if isinstance(tokens, list):
                direct_phoneme_tokens = []
                for t in tokens:
                    nt = _normalize_asr_phoneme_token(str(t))
                    if nt:
                        direct_phoneme_tokens.append(nt)
        if not text.strip() and not direct_phoneme_tokens:
            reason = "ASR output empty or failed"
            logger.warning(f"[Warning] {stem}: {reason}; skipping this chunk for lyric alignment.")
            log_lines = [
                f"[{stem}]",
                f"ASR Output: {raw_text or '[Empty or Failed]'}",
            ]
            log_lines.append("Status: Ignored")
            chunk_logs.append("\n".join(log_lines) + "\n")
            continue

        match_status = "No original lyrics provided"
        # TiFA reads chunk_N.txt in preference to the .lab. Default to the raw
        # ASR text, but when the matcher corrected the reading feed TiFA the
        # matched phonetics so the reference reading reaches the notes.
        tifa_text = raw_text
        if direct_phoneme_tokens:
            if language == "zh-pinyin":
                # Pinyin ASR emits whole toneless syllables already; no mora joining.
                romaji_moras = [token for token in direct_phoneme_tokens if token != "SP"]
            else:
                romaji_moras = _phoneme_tokens_to_romaji_moras(direct_phoneme_tokens)
            matched_direct = _align_direct_phoneme_moras_with_matcher(
                language,
                lyric_output_mode,
                matcher,
                romaji_moras,
                hint_start=lyric_cursor,
            )
            if matched_direct:
                match_end = matched_direct.get("match_end")
                if match_end is not None and match_end > 0:
                    lyric_cursor = int(match_end)
                pinyin_str = matched_direct["matched_phonetic"]
                chars = matched_direct["chars"]
                matched_lyric_text = matched_direct["matched_text"]
                matched_lyric_phonetic = matched_direct["matched_phonetic"]
                match_reason = matched_direct["reason"]
                match_status = "Direct phoneme ASR -> Matched original lyrics"
                tifa_text = pinyin_str
            else:
                if use_asr_phonemes and language in {"ja", "zh-pinyin"}:
                    pinyin_str = " ".join(token for token in romaji_moras if token not in {"AP", "EP", "SP"})
                    chars = _direct_moras_to_display_tokens(language, lyric_output_mode, romaji_moras)
                    match_status = "Direct pinyin ASR" if language == "zh-pinyin" else "Direct mora ASR"
                elif write_asr_phoneme_lab:
                    pinyin_str = " ".join(direct_phoneme_tokens)
                    chars = romaji_moras or direct_phoneme_tokens
                    match_status = "Direct phoneme ASR -> Raw phoneme lab"
                else:
                    pinyin_str = " ".join(romaji_moras or direct_phoneme_tokens)
                    chars = romaji_moras or direct_phoneme_tokens
                    match_status = "Direct phoneme ASR -> Romaji moras"
        elif matcher:
            asr_text_list, asr_phonetic_list = matcher.process_asr_content(text)
            if asr_phonetic_list:
                matched_text, matched_phonetic, match_start, match_end, reason = matcher.align_lyric_with_asr_span(
                    asr_phonetic=asr_phonetic_list,
                    lyric_text=matcher.lyric_text_list,
                    lyric_phonetic=matcher.lyric_phonetic_list,
                    hint_start=lyric_cursor,
                )
                match_reason = reason or ""
                if matched_phonetic:
                    if match_end is not None and match_end > 0:
                        lyric_cursor = int(match_end)
                    pinyin_str = matched_phonetic
                    chars = _select_matched_display_tokens(language, lyric_output_mode, matched_text, matched_phonetic)
                    matched_lyric_text = matched_text
                    matched_lyric_phonetic = matched_phonetic
                    match_status = "Matched with original lyrics"
                    tifa_text = pinyin_str
                else:
                    pinyin_str = _convert_to_lab_text(text)
                    chars = _build_display_tokens(text, language, lyric_output_mode, g2p_model)
                    match_status = "Fallback to ASR (No match found)"
            else:
                pinyin_str = _convert_to_lab_text(text)
                chars = _build_display_tokens(text, language, lyric_output_mode, g2p_model)
                match_status = "Fallback to ASR (No phonetics)"
        else:
            pinyin_str = _convert_to_lab_text(text)
            chars = _build_display_tokens(text, language, lyric_output_mode, g2p_model)
            match_status = "Direct ASR (No original lyrics)"

        (temp_dir_path / f"{stem}.lab").write_text(pinyin_str, encoding="utf-8")
        if tifa_text:
            (temp_dir_path / f"{stem}.txt").write_text(tifa_text, encoding="utf-8")
        chars_dict[stem] = chars

        assigned_lyrics = _join_display_tokens(language, lyric_output_mode, chars)
        log_lines = [
            f"[{stem}]",
            f"ASR Output: {raw_text}",
            f"Match Status: {match_status}",
        ]

        if matched_lyric_text:
            log_lines.append(f"Matched Lyric Segment: {matched_lyric_text}")
        if matched_lyric_phonetic:
            log_lines.append(f"Matched Lyric Phonetic: {matched_lyric_phonetic}")
        if match_reason:
            log_lines.append(f"Match Reason: {match_reason}")

        log_lines.extend([
            f"Final Assigned Lyrics: {assigned_lyrics}",
            f"FA Pinyin (.lab): {pinyin_str}",
        ])

        chunk_logs.append("\n".join(log_lines) + "\n")
            
    return chars_dict, chunk_logs
