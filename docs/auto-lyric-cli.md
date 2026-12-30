# Auto Lyric CLI

`scripts/auto_lyric_cli.py` is Vocal2Midi's headless mode. It runs the full extraction pipeline — slicing, ASR, optional forced alignment, GAME note extraction, quantization, and export — from the command line without the GUI.

Every option defaults to the corresponding value in the GUI settings. Explicit flags override those saved values.

## Quick start

```bash
# Single file, MIDI output with GUI defaults
python scripts/auto_lyric_cli.py song.wav

# Whole folder, MIDI + USTX with pitch curve
python scripts/auto_lyric_cli.py D:\songs -o D:\out --language zh --formats mid ustx --pitch-curve

# Pitch only; skips ASR and alignment
python scripts/auto_lyric_cli.py song.wav --no-lyrics --formats mid

# Japanese song with reference lyrics
python scripts/auto_lyric_cli.py song.wav --language ja --lyric-format romaji --lyrics-file lyrics.txt
```

## Inputs and output directory

| Option | Description |
|---|---|
| `inputs` | One or more audio files or directories. Directories are scanned recursively, or only at the top level with `--no-recursive`. |
| `-o, --output-dir DIR` | Output directory. Created if missing. Default: the GUI save directory. |
| `--no-recursive` | Do not descend into subdirectories for directory inputs. |

Supported input extensions are `.wav`, `.m4a`, `.flac`, `.mp3`, `.ogg`, `.opus`, `.wma`, `.webm`, `.aif`, and `.aiff`. Files inside the output directory are skipped automatically.

## Language and lyric format

| Language | Valid lyric formats | Default format |
|---|---|---|
| `zh` | `pinyin`, `hanzi` | `hanzi` |
| `ja` | `romaji`, `kana` | `romaji` |
| `en` | `word` | `word` |
| `yue` | `jyutping`, `hanzi` | `hanzi` |

| Option | Description |
|---|---|
| `--language {zh,ja,en,yue}` | Lyric language. Default: `zh`. |
| `--lyric-format {pinyin,hanzi,romaji,kana,word,jyutping}` | Lyric output format. Must be valid for the selected language. Default: the GUI setting for that language. |

A batch runs in one language. Split mixed-language folders into separate runs.

## Reference lyrics

| Option | Description |
|---|---|
| `--lyrics TEXT` | Inline reference lyrics for alignment. |
| `--lyrics-file PATH` | Read reference lyrics from a UTF-8 text file. Overrides `--lyrics`. |
| `--lyrics-dir DIR` | For each input, use `<ancestor-directory-name>.txt` from this directory. For example, `audio/song1/clip.wav` uses `DIR/song1.txt`. |
| `--no-lyrics` | Run pitch-only extraction and skip ASR and alignment entirely. Cannot be combined with lyric input options. |

`--lyrics-dir` cannot be combined with `--lyrics` or `--lyrics-file`. When reference lyrics are provided, the pipeline matches them against the transcription before alignment.

## ASR and alignment engines

| Option | Description |
|---|---|
| `--chinese-asr {pinyin,qwen}` | Chinese ASR engine. `qwen` uses Qwen3-ASR text plus G2P; `pinyin` uses the direct PinyinASR model. Default: the GUI setting. |
| `--japanese-asr {romaji,qwen}` | Japanese ASR engine. `romaji` uses the direct RomajiASR mora model; `qwen` uses Qwen3-ASR text plus Japanese G2P. Default: the GUI setting. |
| `--japanese-g2p {kashi-g2p-onnx,pyopenjtalk}` | Japanese G2P engine. Default: the GUI setting, `kashi-g2p-onnx`. |
| `--aligner {tifa,hfa}` | Forced-alignment engine. `tifa` runs TiFA; `hfa` runs HubertFA. Default: the GUI setting, `tifa`. |

Notes:

- Cantonese (`yue`) requires `--aligner tifa`; HubertFA is not supported for Cantonese.
- `--chinese-asr pinyin` can only produce pinyin output. If `--lyric-format hanzi` is selected, the pipeline warns and falls back to pinyin.
- `--formats full_textgrid` requires `--aligner tifa`.
- Model directories for engines that are not used are not required.

## Slicing

| Option | Description |
|---|---|
| `--slicing {smart,heuristic,default,grid}` | Audio slicing strategy. Default: `smart`. |
| `--min-seconds FLOAT` | Minimum slice length in seconds. Must satisfy `0 < min <= max`. |
| `--max-seconds FLOAT` | Maximum slice length in seconds. Must be greater than `0`. |

## Quantization and note extraction

| Option | Description |
|---|---|
| `--quant-step {0,480,240,120,60,30}` | Quantization grid in MIDI ticks: `0` off, `480` quarter note, `240` eighth note, `120` sixteenth note, `60` thirty-second note, `30` sixty-fourth note. Default: `0`. |
| `--quant-mode {smart,simple}` | `smart` uses rhythmic alignment; `simple` snaps to the grid. Default: `smart`. |
| `--quant-simplicity FLOAT` | Smart-quantization tolerance. Higher values are more forgiving. Default: `0.0`. |
| `--game-first` / `--no-game-first` | In `--game-first` mode, GAME extracts notes independently before aligned lyrics are mapped onto them. By default, alignment constrains GAME note extraction. |
| `--tempo FLOAT` | Tempo in BPM used for quantization and MIDI export. Default: `120`. |

## Output formats

| Option | Description |
|---|---|
| `--formats FORMAT ...` | One or more output formats: `mid`, `txt`, `csv`, `ustx`, `vsqx`, `svp`, `chunks`, `asr_match_log`, or `full_textgrid`. Default: `mid`. |

- `chunks` writes sliced WAV files.
- `asr_match_log` writes per-chunk ASR and lyric-matching details.
- `full_textgrid` writes a full-song `.TextGrid` with `words` and `phones` tiers. Slice-relative intervals are shifted back to source-audio time. Slices without successful alignment remain blank.

## Pitch options

| Option | Description |
|---|---|
| `--pitch-curve` / `--no-pitch-curve` | Embed the RMVPE pitch curve in USTX, VSQX, and SVP output. Requires an RMVPE model when enabled. Default: the GUI setting. |
| `--round-pitch` / `--no-round-pitch` | Round pitch values in text outputs. Default: the GUI setting. |
| `--pitch-format {name,number}` | Pitch notation for TXT and CSV outputs. Default: the GUI setting. |

## Performance and decoding options

| Option | Description |
|---|---|
| `--device {dml,cpu,cuda,metal}` | Device for ONNX stages and the GGUF Qwen CPU decoder. Legacy `cuda` values are normalized to `dml`. GAME uses its own compiled Vulkan or Metal backend. |
| `--batch-size N` | GAME inference batch size. |
| `--asr-batch-size N` | ASR chunk batch size. |
| `--t0 FLOAT` | D3PM starting time. |
| `--nsteps N` | D3PM sampling steps. Must be positive. |
| `--seg-threshold FLOAT` | Boundary decode threshold. |
| `--seg-radius FLOAT` | Boundary decode radius in seconds. |
| `--est-threshold FLOAT` | Note-existence threshold. |

A batch shares one ASR worker process, so the ASR model is loaded once when at least one file reaches the text-ASR stage.

## Model path options

| Option | Default path |
|---|---|
| `--game-model DIR` | `models/GAME-1.0-medium-ggml` |
| `--tifa-model DIR` | `models/tifa-1.0-onnx` |
| `--hfa-model DIR` | `models/1218_hfa_model_new_dict` |
| `--asr-model DIR` | `models/Qwen3-ASR-1.7B-dml` |
| `--phoneme-asr-model DIR` | `models/romajiASR` |
| `--pinyin-asr-model DIR` | `models/pinyinASR` |
| `--kashi-g2p-model DIR` | `models/kashi-g2p-onnx-v1.1.0` |
| `--rmvpe-model PATH` | `models/RMVPE` |

Only model paths required by the selected language, engines, and output formats are validated.

## Batch behavior and exit codes

- Files are processed sequentially in deterministic sorted order.
- A failing file is reported and skipped; remaining files continue.
- Ctrl+C cancels the batch and releases the shared ASR worker.

| Exit code | Meaning |
|---|---|
| `0` | All files processed successfully |
| `1` | At least one file failed |
| `2` | Invalid arguments, configuration, or model path |
| `130` | Cancelled by the user |

## See also

- [`scripts/auto_lyric_cli.md`](../scripts/auto_lyric_cli.md) — additional option reference
- [`scripts/slice_asr_cli.py`](../scripts/slice_asr_cli.py) — slicing and raw ASR extraction without alignment or GAME export
