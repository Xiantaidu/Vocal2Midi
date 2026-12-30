# Acknowledgements

Vocal2Midi builds on several open-source projects for transcription, alignment, pitch extraction, runtime support, and UI tooling.

## Repository license

The overall Vocal2Midi repository is distributed under the **Apache License 2.0**.

Third-party components, vendored code, bundled data, dictionaries, and other embedded materials may retain their own original licenses, copyright notices, and attribution requirements. Where such notices are present, they remain applicable to the corresponding materials.

## Core upstream projects

| Project | Role in Vocal2Midi | Upstream repository |
| --- | --- | --- |
| GAME | note and pitch extraction | https://github.com/openvpi/GAME |
| TIFA | default forced alignment engine for Chinese, Japanese, English, and Cantonese | https://github.com/openvpi/TIFA |
| RomajiASR | Japanese mora / romaji singing ASR used by the Japanese lyric path | https://github.com/Xiantaidu/RomajiASR |
| PinyinASR | lightweight Chinese pinyin singing ASR used by the Chinese lyric path | https://github.com/Xiantaidu/PinyinASR |
| kashi-g2p | Japanese G2P model and pronunciation candidates for forced alignment | https://github.com/Xiantaidu/kashi-g2p |
| HubertFA | phoneme-level forced alignment | https://github.com/wolfgitpr/HubertFA |
| LyricFA | lyric matching and G2P-based lyric alignment helpers | https://github.com/wolfgitpr/LyricFA |
| FunASR | broader ASR foundation referenced by the Qwen3-ASR integration path | https://github.com/modelscope/FunASR |
| llama.cpp | Platform-aware decoder runtime used by the Qwen3-ASR path | https://github.com/ggml-org/llama.cpp |
| FFmpeg | Audio decoding via a bundled command-line binary | https://ffmpeg.org/ |
| ONNX Runtime | DirectML and CPU inference execution | https://github.com/microsoft/onnxruntime |
| Fluent UI System Icons | Icon artwork for the desktop UI | https://github.com/microsoft/fluentui-system-icons |

## Icon artwork

The desktop UI is built directly on PySide6 via the in-repository compatibility
layer `gui/fluent_compat.py`. Its icon artwork is taken from Microsoft's Fluent
UI System Icons, which is distributed under the **MIT License**. The icon files
and their license text live in `gui/assets/icons/`.

## Japanese dictionaries

UniDic CWJ 2025.12 is developed by the National Institute for Japanese Language
and Linguistics. The bundled copy uses the BSD license option and includes the
upstream notices under `models/unidic/2025.12/license/`.

The Kashi lexicon contains material from JMdict and KANJIDIC2, the property of
the Electronic Dictionary Research and Development Group. Vocal2Midi uses that
material under the [EDRDG license](https://www.edrdg.org/edrdg/licence.html).
The full notices ship with the Kashi model and lexicon.

## Vendored components in this repository

The repository currently includes local copies or adapted subsets of some upstream projects:

- `inference/TiFA/`
- `inference/romaji_asr/`
- `inference/pinyin_asr/`
- `inference/kashi_g2p_ja/`
- `inference/HubertFA/`
- `inference/LyricFA/`
- `inference/qwen3asr_dml/gguf/`

These copies may contain project-specific edits for integration, runtime changes, or interface compatibility.

## FFmpeg

The repository bundles `ffmpeg.exe` (FFmpeg 7.1.1) for audio decoding. It is
invoked as a separate process and is licensed under the **LGPL-2.1-or-later**;
no GPL or non-free components are enabled. The license text, exact build
recipe, and written offer for the corresponding source code live in
[`third_party/ffmpeg/`](third_party/ffmpeg/).

## Additional libraries

Vocal2Midi also relies on widely used libraries from the Python audio and scientific stack, including `librosa`, `numpy`, `scipy`, `soundfile`, `textgrid`, `PyYAML`, and related tooling listed in `requirements.txt`.

## Thanks

Thanks to the maintainers and contributors of the upstream projects above, and to the singing synthesis / music information retrieval community whose open tooling makes this kind of integration work possible.
