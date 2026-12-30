# Vocal2Midi

<img src="icon.png" width="72" alt="Vocal2Midi" />

<p>
  <a href="https://github.com/Xiantaidu/Vocal2Midi"><img src="https://img.shields.io/badge/version-v2.0.0-blue.svg?style=flat-square" alt="Version"></a> <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%20--%203.12-3776AB.svg?style=flat-square&logo=python&logoColor=white" alt="Python"></a> <a href="#运行时设备规则"><img src="https://img.shields.io/badge/platform-Windows-0078D6.svg?style=flat-square" alt="Platform"></a> <a href="#运行时设备规则"><img src="https://img.shields.io/badge/accel-DML%2FCPU-success.svg?style=flat-square" alt="Acceleration"></a> <a href="#gui-工作流"><img src="https://img.shields.io/badge/UI-PySide6-005FB8.svg?style=flat-square&logo=qt&logoColor=white" alt="UI"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-yellow.svg?style=flat-square" alt="License"></a>
</p>

[English](README.md)

Vocal2Midi 是一个桌面工具与推理流水线，用于将人声音频转换为带歌词对齐的 MIDI、USTX、VSQX 和编辑产物，在 Windows 上由 Fluent GUI 外壳驱动。

## 功能亮点

- 一体化的 人声转 MIDI 工作流
- 支持中文、日文、英文和粤语歌词处理
- 可选择两套强制对齐引擎：默认 **TiFA** 和 **HubertFA**
- 多种 ASR 引擎：Qwen3-ASR、RomajiASR 和轻量级 PinyinASR
- 可选择日文 G2P 引擎：使用本地 UniDic 分词的 **kashi-g2p-onnx**，以及 **pyopenjtalk**
- 智能节奏量化引擎，可配置量化步长
- 现代 Fluent GUI 工作流，支持多文件批处理和实时深色/浅色主题
- 无头批处理 CLI [`auto_lyric_cli.py`](scripts/auto_lyric_cli.py) 和文件夹切片 CLI [`slice_asr_cli.py`](scripts/slice_asr_cli.py)
- 面向 Windows 分发的便携文件夹打包流程
- 混合推理栈：使用原生 [game.cpp](https://github.com/KakaruHayate/game.cpp) (ggml) 进行音符提取，使用 ONNX Runtime 进行 ASR、对齐和 RMVPE

## Vocal2Midi 的工作方式

可选的 GAME-first 模式将音符提取和歌词对齐作为两个独立分支运行，然后将歌词映射到 GAME 音符上。默认模式则使用对齐后的歌词时值作为 GAME 音符提取的约束。

```text
audio -> optional RMVPE pitch curve -> slicing --+-> GAME note extraction ---------> lyric mapping -> quantization -> export
                                                 |
                                                 +-> ASR: Qwen3-ASR, PinyinASR, or RomajiASR
                                                     -> lyric matching / .lab generation
                                                     -> forced alignment: TiFA or HubertFA ---/
```

GAME-first 可通过 GUI 中保存的开关启用，也可在 CLI 中使用 `--game-first`：

```text
audio -> optional RMVPE pitch curve -> slicing -> ASR/alignment -> lyric-constrained GAME -> export
```

在 GAME-first 模式下，强制对齐器只决定哪个音节从哪个音符开始。GAME 合并为一个连音音符的多个音节会在对齐边界处拆分；没有任何音符可以承接的歌词会被丢弃并发出警告，而不是导致后面的所有词发生偏移。

如果没有提供歌词，则跳过歌词分支，直接导出 GAME 音符。

## 运行时栈

| 组件 | 当前后端 | 位置 |
| --- | --- | --- |
| Qwen3-ASR | ONNX Runtime + `llama.cpp` | `inference/qwen3asr_dml/` |
| PinyinASR | ONNX Runtime | `inference/pinyin_asr/` |
| RomajiASR | ONNX Runtime | `inference/romaji_asr/` |
| kashi-g2p | ONNX Runtime | `inference/kashi_g2p_ja/` |
| TiFA | ONNX Runtime | `inference/TiFA/` |
| HubertFA | ONNX Runtime | `inference/HubertFA/` |
| GAME | game.cpp（ggml；Windows/Linux 使用 Vulkan，macOS 使用 Metal；全精度 FP32，非 Q8） | `inference/game/` |
| RMVPE | ONNX Runtime | `inference/API/rmvpe_api.py` |
| 设备规范化 | DirectML / CPU 辅助函数 | `inference/device_utils.py` |

## 仓库结构

```text
application/   应用层编排与配置对象
docs/          架构说明与支持文档
models/        本地模型目录
gui/           PySide6 桌面界面 v2.0.0
inference/     ASR、对齐、音高提取、切片、量化、导出
scripts/       批处理 CLI 与便携版构建辅助脚本
tests/         自动化测试
```

## 快速开始

### 1. 安装依赖

使用 Python 3.10、3.11 或 3.12，然后安装：

```bash
pip install -r requirements.txt
```

主要运行时依赖包括：

- `onnxruntime-directml`
- `PySide6`
- `librosa`
- `soundfile`
- `mido`
- `pyopenjtalk`
- `opencc-python-reimplemented`

仓库还附带一个 `environment.yml` 作为参考环境快照。

### 2. 准备模型目录

默认情况下，GUI 会在以下位置查找模型：

| 组件 | 默认路径 |
| --- | --- |
| GAME | `models/GAME-1.0-medium-ggml` |
| TiFA 默认对齐器 | `models/tifa-1.0-onnx` |
| HubertFA | `models/1218_hfa_model_new_dict` |
| Qwen3-ASR | `models/Qwen3-ASR-1.7B-dml` |
| 日文 Mora ASR | `models/romajiASR` |
| PinyinASR | `models/pinyinASR` |
| 日文 G2P Kashi v1.1.0 | `models/kashi-g2p-onnx-v1.1.0` |
| Kashi 使用的 UniDic CWJ 2025.12 | `models/unidic/2025.12` |
| RMVPE | `models/RMVPE` |

可以在 GUI 设置面板中修改这些路径。

<details>
<summary>GAME runtime download and trust notice（GAME 运行时下载与信任说明）</summary>

GAME 默认路径用于存放原生 game.cpp 运行时，而不是 ONNX 会话。请下载适用于当前平台的**全精度（非 Q8）**包到该目录：

```bash
python scripts/download_game_runtime.py
```

该辅助脚本会从 [game.cpp 发布页](https://github.com/KakaruHayate/game.cpp/releases) 选择 `windows-x64-vulkan`、`linux-x64-vulkan`、`macos-arm64-metal` 或 `macos-x64-metal`，并解压 `game_ggml_cli`、GGML 共享库、`game_medium.gguf`、`config.json`，以及在 macOS 上的 `default.metallib`。

> **信任边界：** GAME 模型目录是一个原生运行时目录：Vocal2Midi 会启动其中的 `game_ggml_cli` 可执行文件（可通过 `V2M_GAME_GGML_CLI` 显式覆盖该可执行文件）。只使用经过 SHA-256 校验的下载器输出，或者你信任的 game.cpp 包/构建。

</details>

### 3. 启动 GUI

在普通开发环境中：

```bash
python app_fluent.py
```

### macOS

macOS 部署方式与 Windows **不同**：仓库不附带 macOS 二进制文件，因此 `llama.cpp` 运行时和 `ffmpeg` 需要在本地构建或安装，依赖项也来自另一份 requirements 文件。完整说明见 [readme_macos.md](readme_macos.md)。

## GUI 工作流

GUI 是交互式使用 Vocal2Midi 的主要方式。它可以：

- 选择模型路径，并在 TiFA 和 HubertFA 对齐器之间切换
- 选择中文 ASR（Qwen3 或 PinyinASR）和日文 ASR（RomajiASR 或 Qwen3）
- 在 `kashi-g2p-onnx` 和 `pyopenjtalk` 之间选择日文 G2P
- 选择运行时设备：`dml` 或 `cpu`
- 处理单个音频文件，或以批处理模式处理多个文件
- 设置切片方式和切片长度边界
- 选择语言和歌词输出格式：汉字、拼音、罗马字、假名、单词或粤拼
- 选择量化模式：智能节奏对齐或简单量化
- 为每首歌曲启用 GAME-first 音符提取和歌词映射
- 实时切换界面语言和主题
- 提供可选的参考歌词
- 导出 MIDI、USTX、VSQX、文本、CSV、切片音频和对齐产物

应用层任务入口是 [`application/pipeline.py`](application/pipeline.py) 中的 `run_auto_lyric_job`，它会分发到 [`inference/pipeline/auto_lyric_hybrid.py`](inference/pipeline/auto_lyric_hybrid.py) 中的混合推理流水线。

## 语言行为

### 中文

- 通过 `Qwen3-ASR` 或轻量级 `PinyinASR` 进行转写。
- 歌词匹配器和 G2P 路径会为 TiFA 或 HubertFA 对齐准备 `.lab` 内容。
- 根据模式，歌词可以导出为汉字或拼音形式。

### 日文

在主混合歌词流水线中：

- `romaji` 和 `kana` 歌词模式使用专用的 **mora ASR** 路径
- 根据模式，歌词可以导出为罗马字或假名形式。
- 如果提供了参考歌词，参考文本会经过 `pyopenjtalk` 或 `kashi-g2p-onnx` 处理，转换为假名 mora token，再转换为罗马字 mora token 用于匹配

这样可以让日文歌词匹配与基于 mora 的 ASR 路径保持一致，而不是走旧的音素 ASR 强制对齐分支。

### 英文

- Qwen3-ASR 使用 `English` 语言提示进行转写；CJK 混入、数字和标点会被清除，只保留便于词典匹配的单词。
- `word` 歌词输出模式为每个英文单词分配一个音符。
- 对齐后，多音节单词会被拆分为按音节划分的时间片段，例如 impossible -> im/poss/ible，并作为对齐单元送入 GAME：单词歌词落在第一个音符上，后续音节位置标记为 `+`，音节内部的一字多音音符回退为 `-`。
- 如果提供了参考歌词，会先与 ASR 输出逐词匹配，再进行对齐。

### 粤语

- 使用专用的粤语 G2P 和音素映射进行 TiFA 强制对齐。
- HubertFA 不支持粤语；粤语对齐需要使用 TiFA，GUI 中会为粤语禁用 HubertFA。
- 歌词可以按粤拼或汉字格式进行对齐和导出。

## 运行时设备规则

当前界面中可见的设备选项为：

- `dml`
- `cpu`

说明：

- 在 Windows 上，`dml` 是默认设备，使用 DirectML GPU 加速
- 如果 DirectML 不可用，ONNX Runtime 会自动回退到 CPU
- 旧设备值（如 `cuda`）会被规范化为 `dml`
- GAME 不使用 ONNX provider 选择：game.cpp 会自动选择其编译时包含的 Vulkan（Windows/Linux）或 Metal（macOS）后端，仅在 GPU 后端不可用时回退到 CPU 后端

## 切片

当前面向用户的切片时长设置支持：

- 最小切片长度：`0` 到 `60` 秒
- 最大切片长度：`0` 到 `60` 秒

当前默认值：

- 最小：`5.0` 秒
- 最大：`10.0` 秒

## 命令行

Vocal2Midi 包含两个无头命令行工具。完整选项说明请参阅对应文档：

- [批量切片 + ASR CLI](docs/batch-slice-asr-cli.md) — 对音频进行切片并运行本地 Qwen3-ASR，生成切片 WAV、`.lab` 转写文本和可选的 JSON 元数据。
- [自动歌词 CLI](docs/auto-lyric-cli.md) — 无需 GUI 即可运行完整提取流水线，包括切片、ASR、对齐、GAME 音符提取、量化和导出。

## Windows 安装脚本

仓库还包含 Windows 辅助脚本：

- [`install.bat`](install.bat)
- [`run.bat`](run.bat)

这些脚本适用于较小的分发模型：用户在首次设置时下载或初始化运行时，而不是获得完整打包的 `python/` 文件夹。

## 导出格式

根据所选工作流，Vocal2Midi 可以导出 `.mid`、`.ustx`、`.vsqx`、`.svp`、`.txt`、`.csv`、`TextGrid`、切片 `.wav` 文件、`.lab` 和 ASR 匹配日志。

## 项目说明

- 主推理路径已经从早期依赖大量 Torch 的运行时设计迁移出来。
- 模型资源应位于本地 `models/` 目录或用户提供的其他路径。
- 代码库仍在清理中，因此你可能仍会看到一些遗留名称或早期迭代的 UI 字符串。

## 许可证

整个 Vocal2Midi 仓库采用 **Apache License 2.0** 分发。详见 [LICENSE](LICENSE)。

第三方组件、内置代码、模型资源、词典和其他嵌入材料可能带有各自的原始许可证、声明或署名要求。这些原始声明仍然适用于对应材料。详见 [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) 以及任何内嵌的许可证文件。

随附的 `ffmpeg.exe` 是独立作品，采用 **LGPL-2.1-or-later** 许可；它作为子进程被调用，并未链接进 Vocal2Midi。其许可证文本、确切构建配方和源代码提供说明位于 [third_party/ffmpeg/](third_party/ffmpeg/)。

## 开发与测试

仓库在 `tests/` 下包含一组自动化测试。

示例：

```bash
python -m pytest tests/test_auto_lyric_hybrid_pipeline.py
python -m pytest tests/test_gui_components.py tests/test_auto_lyric_cli.py
python -m pytest tests/test_asr_api.py tests/test_game_api.py tests/test_rmvpe_api.py
```

架构细节请参阅 [docs/architecture.md](docs/architecture.md)。

## 相关文件

- 主 GUI 入口：[`app_fluent.py`](app_fluent.py)
- macOS 指南：[readme_macos.md](readme_macos.md)
- 架构说明：[docs/architecture.md](docs/architecture.md)
- 第三方致谢：[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)
- 许可证：[LICENSE](LICENSE)
