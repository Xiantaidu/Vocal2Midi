# Batch Slice + ASR CLI

`scripts/slice_asr_cli.py` is a folder-oriented command-line tool for slicing audio files and running the local Qwen3-ASR model. It writes sliced WAV files and `.lab` transcripts, with optional JSON timing and ASR metadata.

## Quick start

Run from the repository root:

```bash
python scripts/slice_asr_cli.py <input_dir> <output_dir> \
  --asr-model models/Qwen3-ASR-1.7B-dml \
  --device dml \
  --language zh
```

Process a Japanese file without slicing:

```bash
python scripts/slice_asr_cli.py input output \
  --asr-model models/Qwen3-ASR-1.7B-dml \
  --device dml \
  --language ja \
  --no-slice
```

## Positional arguments

| Argument | Description |
|---|---|
| `input_dir` | Directory containing input audio files. |
| `output_dir` | Directory for sliced WAV files, `.lab` transcripts, and JSON files. Created if missing. |

## ASR and runtime options

| Option | Description |
|---|---|
| `--asr-model DIR` | Local Qwen3-ASR model directory. Required. |
| `--device {dml,cpu,cuda,metal}` | Runtime device. Legacy `cuda` values are accepted and normalized to `dml`. Default: the detected runtime device (`dml` on supported Windows systems). |
| `--language {zh,ja,en,yue}` | ASR language. Default: `zh`. |
| `--asr-batch-size N` | ASR batch size. Default: `4`. Must be greater than `0`. |
| `--keep-model` | Load the ASR runtime once and reuse it across the whole batch instead of starting a new worker for each file. |

## Slicing options

| Option | Description |
|---|---|
| `--slicing-method METHOD` | Slicing strategy: `default`, `smart`, `heuristic`, or `grid`. Default: `default`. |
| `--min-seconds FLOAT` | Minimum target chunk duration in seconds. Must be paired with `--max-seconds`. |
| `--max-seconds FLOAT` | Maximum target chunk duration in seconds. Must be paired with `--min-seconds`. |
| `--no-slice` | Bypass slicing and send the whole file to ASR as a single chunk. |
| `--rmvpe-model PATH` | RMVPE model used for voiced/unvoiced detection during `smart` slicing. Default: `models/RMVPE/rmvpe.onnx`. Pass an empty string to disable RMVPE-assisted slicing. |
| `--rmvpe-batch-size N` | RMVPE batch size. Default: `8`. Must be greater than `0`. |
| `--keep-rmvpe` | Load the RMVPE runtime once and reuse it across the batch. Only applies when `--slicing-method smart` uses a non-empty `--rmvpe-model`. |

Slice duration bounds are validated when both are provided:

- `--min-seconds` must be greater than or equal to `0`
- `--max-seconds` must be greater than `0`
- `--min-seconds` must be less than or equal to `--max-seconds`

## File scanning and batching

Supported input extensions are `.wav`, `.m4a`, `.mp3`, `.flac`, `.ogg`, `.opus`, `.aif`, `.aiff`, `.wma`, and `.webm`.

- Directory scanning is recursive by default. Use `--no-recursive` to scan only the top level.
- Files are sorted into a deterministic processing order.
- `--file-batch-size N` controls how many audio files are processed per batch. Default: `1`.
- Outputs already recorded for the same source file are skipped by default. Use `--no-skip-existing` to reprocess them.
- A file that fails during loading, slicing, or ASR is reported and skipped; the remaining files continue.

## Outputs

For each source file, the CLI writes:

```text
<output_dir>/
  slices/<source_key>/<source_key>_chunk0000_off..._dur...wav
  labs/<source_key>/<source_key>_chunk0000_off....lab
  jsons/<source_key>.json          # only with --save-json
  jsons/_source_index.json         # batch index for existing-output detection
```

`source_key` combines the sanitized file stem and the first eight characters of the source file's MD5 hash, so different files with the same name do not collide.

`.lab` files contain the ASR text for each chunk. `--save-json` also writes slice timing and ASR results for later inspection or reuse.

## Re-slicing from a JSON timing file

Pass `--from-json` together with `--source-audio` to slice an existing audio file using recorded timestamps:

```bash
python scripts/slice_asr_cli.py <input_dir> <output_dir> \
  --asr-model models/Qwen3-ASR-1.7B-dml \
  --from-json jsons/song.json \
  --source-audio audio/song.wav
```

In this mode, the positional `input_dir` is not scanned, but the parser still requires it and `--asr-model`. Sliced WAV files are written directly under `<output_dir>`, with a `.lab` file alongside each chunk when the JSON contains transcript text.

## Exit status

- `0`: all discovered files completed without a recorded failure
- `1`: at least one file was skipped because of a processing error
