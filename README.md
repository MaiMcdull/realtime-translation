# 🎙️ Real-Time Vietnamese Speech Translation

> 基于 Whisper + Qwen 大模型的越南语实时语音识别与多语言翻译系统

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![PyQt6](https://img.shields.io/badge/PyQt6-6.6+-41cd52.svg)](https://www.riverbankcomputing.com/software/pyqt/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📖 简介

本系统实现**越南语音频 → 实时语音识别(ASR) → 中文/英文翻译**的完整流水线。适用于会议同传、直播字幕、语音助手等场景。

核心流程：系统音频采集 → VAD 语音活动检测 → PhoWhisper 越南语识别 → Qwen 大模型翻译 → 实时字幕展示

### ✨ 功能特性

- **实时语音识别**：基于 `PhoWhisper` 的越南语 ASR，支持热词增强与自适应噪声门控
- **多语言翻译**：越南语 → 中文 / 英文，基于 Qwen 大模型（DashScope API）
- **防幻觉机制**：低温参数 + 严格系统指令，杜绝模型编造内容
- **上下文感知**：滑动历史窗口 + 回溯修正（refinement），保持长对话翻译一致性
- **智能 VAD**：Silero VAD 主引擎 + 自适应能量阈值回退，精准切分语音片段
- **专业词汇**：内置 200+ 领域词汇（教育、政治、体育、文化、科技等），热词增强识别准确率
- **可视化界面**：
  - 实时音频波形图
  - ASR 置信度彩色进度条
  - 暗色/亮色主题切换
  - 字体大小可调
  - CSV/TXT 导出翻译记录
- **多线程架构**：音频采集与 ASR/翻译分离，确保低延迟实时响应

## 🏗️ 系统架构

```
┌──────────────────────────────────────────────────────────────┐
│                       Audio Source                            │
│              (扬声器回环 / 麦克风 / 系统音频)                     │
└──────────────────────────┬───────────────────────────────────┘
                           │ PCM int16 @ 48kHz/16kHz
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                   AudioRecorder (PyAudio)                     │
│         重采样至 16kHz → 队列缓冲 → 浮点归一化                    │
└──────────────────────────┬───────────────────────────────────┘
                           │ float32 chunks
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                   Capture Thread (20Hz)                       │
│   ┌──────────┐    ┌──────────────┐    ┌──────────────────┐   │
│   │ 降噪/归一 │───▶│  VAD 切分     │───▶│  语音片段队列      │   │
│   │ 能量检测  │    │ (Silero VAD) │    │ (Queue<ndarray>) │   │
│   └──────────┘    └──────────────┘    └────────┬─────────┘   │
└─────────────────────────────────────────────────┼────────────┘
                                                  │
                           ┌──────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                    Worker Thread                              │
│   ┌──────────────────┐        ┌──────────────────────────┐   │
│   │  PhoWhisper ASR   │──────▶│  Qwen Translator          │   │
│   │  (Hotword Boost)  │  文本  │  (Context-Aware + Refine) │   │
│   └──────────────────┘        └────────────┬─────────────┘   │
└─────────────────────────────────────────────┼────────────────┘
                                              │
                           ┌──────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                      PyQt6 UI (Main Thread)                   │
│   ┌───────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│   │ 原文/译文  │  │ 波形图    │  │ 置信度条  │  │ 导出/主题  │  │
│   │ 实时字幕   │  │ 音量显示  │  │ ASR质量   │  │ CSV/TXT   │  │
│   └───────────┘  └──────────┘  └──────────┘  └───────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### 线程模型

| 线程 | 频率 | 职责 |
|------|------|------|
| **Capture** | 20Hz | 音频读取、VAD切分、波形更新、片段入队 |
| **Worker** | 按需 | ASR识别、翻译API调用、回溯修正 |
| **UI (Main)** | 事件驱动 | Qt 事件循环、字幕渲染、用户交互 |

采集线程永不阻塞——ASR 和网络翻译都在 Worker 线程中执行，通过 `queue.Queue` 解耦。

## 🛠️ 技术栈

| 层次 | 技术 | 说明 |
|------|------|------|
| **ASR 引擎** | `vinai/PhoWhisper-base` | 专为越南语优化的 Whisper 模型，本地推理 |
| **翻译引擎** | `Qwen-plus` (DashScope API) | 阿里通义千问大模型，越南语→中/英 |
| **VAD** | `silero-vad` (JIT) | 高精度语音活动检测，ONNX 推理 |
| **UI 框架** | `PyQt6` | 跨平台桌面界面，自定义波形/置信度控件 |
| **音频 I/O** | `PyAudio` / `pyaudiowpatch` | WASAPI 回环捕获 + 麦克风输入 |
| **深度学习** | `PyTorch 2.0+` + `transformers` | Whisper 模型加载与推理 |
| **音频处理** | `scipy`, `pyloudnorm`, `resampy` | 响度归一化、重采样、降噪 |

## 📦 安装

### 环境要求

- **Python**: 3.10+
- **CUDA**: 推荐（GPU 推理，ASR 延迟 ~200ms）；CPU 也可运行（~800ms）
- **系统**: Windows 10/11（回环采集需 WASAPI）；macOS/Linux（仅麦克风模式）
- **网络**: 需访问阿里云 DashScope API 进行翻译

### 1. 克隆仓库

```bash
git clone https://github.com/MaiMcdull/realtime-translation.git
cd realtime-translation
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 下载 ASR 模型

```bash
python download_model.py
```

模型将下载到 `models/phowhisper/` 目录（约 300MB）。

### 4. 配置 API Key

在项目根目录创建 `.env` 文件：

```env
QWEN_API_KEY=your-dashscope-api-key
QWEN_MODEL=qwen-plus
```

> 获取 API Key：[阿里云百炼平台](https://bailian.console.aliyun.com/) → 开通 DashScope → 创建 API Key

## 🚀 使用

### 启动应用

```bash
python main.py
```

### 操作指南

| 操作 | 说明 |
|------|------|
| **选择设备** | 顶部下拉框选择音频输入（回环设备用于捕获系统声音） |
| **选择目标语言** | 中文 / English |
| **Start** | 开始录音与实时翻译 |
| **Pause** | 暂停/恢复 |
| **Stop** | 停止并完成最后翻译 |
| **Clear** | 清空翻译历史 |
| **Dark/Light** | 切换暗色/亮色主题 |
| **A- A+** | 调整字幕字体大小 |
| **Export** | 导出翻译记录（CSV/TXT） |

### 回环模式（翻译系统音频）

适用于翻译 YouTube 直播、视频会议等系统播放的越南语音频：

1. 确认 `config.py` 中 `VAD_USE_LOOPBACK = True`
2. 在设备下拉框中选择 **Stereo Mix** 或 **立体声混音** 等回环设备
3. 点击 Start 即可捕捉系统音频并实时翻译

### 麦克风模式

直接对着麦克风说越南语进行翻译：

1. 在设备下拉框中选择麦克风设备
2. 将 `config.py` 中 `VAD_USE_LOOPBACK = False`

## ⚙️ 配置说明

`config.py` 中的关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `SAMPLE_RATE` | 16000 | 音频采样率 |
| `CHUNK_SIZE` | 5 | Whisper 块大小（秒） |
| `BEAM_SIZE` | 8 | Beam Search 宽度 |
| `VAD_SILENCE_THRESHOLD` | 0.3 | VAD 静音阈值 |
| `VAD_MIN_SPEECH_DURATION` | 0.15 | 最短语音时长（秒） |
| `STREAMING_CHUNK_DURATION` | 10 | 流式处理块时长（秒） |
| `QWEN_MODEL` | qwen-plus | Qwen 模型版本 |
| `DEFAULT_TARGET_LANGUAGE` | zh | 默认目标语言 |

## 📁 项目结构

```
realtime-translation/
├── main.py                          # 应用入口 + 线程调度
├── config.py                        # 全局配置
├── download_model.py                # ASR 模型下载脚本
├── requirements.txt                 # Python 依赖
├── data/
│   ├── domain_vocabulary.json       # 200+ 领域词汇（越→中→英）
│   ├── proper_nouns.json            # 专有名词翻译
│   └── asr_corrections.json         # ASR 错误修正字典（可扩展）
├── src/
│   ├── asr/
│   │   ├── pho_whisper.py           # PhoWhisper ASR 引擎（热词增强+噪声门控+置信度）
│   │   ├── asr_error_patterns.py    # ASR 错误修正（正则+字典+外部JSON合并）
│   │   ├── hotword_booster.py       # CTC 前缀树热词增强
│   │   └── text_postprocessor.py    # 识别文本后处理
│   ├── translation/
│   │   ├── qwen_translator.py       # Qwen API 翻译器（防幻觉参数+会话历史）
│   │   ├── context_aware_translator.py  # 上下文感知翻译（滑动窗口+回溯修正）
│   │   └── prompts.py              # 系统提示词（越→中/英 + 防幻觉规则）
│   ├── vad/
│   │   └── advanced_vad.py          # VAD（Silero 主引擎 + 能量回退）
│   ├── audio/
│   │   ├── audio_recorder.py        # 音频采集（WASAPI回环+重采样+回调队列）
│   │   ├── audio_preprocessor.py    # 降噪/归一化预处理
│   │   └── audio_enhancer.py        # 音频增强
│   ├── core/
│   │   ├── ring_buffer.py           # 无锁环形缓冲
│   │   └── translation_engine.py    # 管线编排+统计
│   └── ui/
│       └── main_window.py           # PyQt6 界面（波形图+置信度条+主题+导出）
├── models/
│   └── phowhisper/                  # ASR 模型文件（需下载）
└── .env                             # API Key（不入库）
```

## 🔬 技术要点

### ASR 置信度评分（多因子）

```
Confidence = 0.25 × AudioQuality + 0.35 × VietCharRatio + 0.25 × DurationFit + 0.15 × CorrectionRate
```

- **AudioQuality**: 自适应噪声门控 0-1
- **VietCharRatio**: 越南语特有字符占比（声调字符、đ/Đ 等）
- **DurationFit**: 语速合理性（2-8 字符/秒为正常）
- **CorrectionRate**: 后处理修正幅度（修正越少置信度越高）

### 翻译防幻觉机制

1. **极低温度**：`temperature=0.05`，近乎确定性输出
2. **严格系统指令**：5 条防编造规则（不添加、不核实、不评论、不编造、不猜测）
3. **限制输出长度**：`max_tokens=200`，防止发散
4. **关闭惩罚参数**：`frequency_penalty=0, presence_penalty=0`，移除创造性引导
5. **回溯修正同样低温**：`temperature=0.1, max_tokens=400`

### 热词增强 ASR

基于 CTC 前缀树的热词增强器，在推理时动态提升领域词汇的 logits 分数：
- 200+ 领域热词（教育、政治、体育、文化、城市、美食、宗教、科技等）
- 自适应上下文域检测 → 动态切换热词组
- 越南语字符 N-gram 概率校准

### 自适应噪声门控

```
噪声基底 RMS 动态追踪 → gate_factor = sigmoid((current_rms - noise_floor) / spread)
→ beam_size = max(4, min(8, beam_size × gate_factor + 3))
```

高噪声时自动降低 beam search 候选数，减少计算浪费；安静环境充分利用搜索空间。

## 🐛 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `ASR返回空结果` | Whisper pipeline 参数无效 | 已修复，确认 `transformers>=4.35.0` |
| `API Error 403` | 模型名过期或 API Key 无效 | `.env` 中设置 `QWEN_MODEL=qwen-plus`，检查 Key |
| 翻译内容编造/幻觉 | 温度过高 | 已内置防幻觉指令，temperature 降至 0.05 |
| 界面卡顿 | ASR 阻塞采集线程 | v2.0 双线程架构，采集与识别分离 |
| 音频设备报错 | WASAPI 配置不兼容 | 系统自动尝试多组 (ch, rate) 直到成功 |
| CUDA out of memory | GPU 显存不足 | 使用 `qwen-turbo` 或 CPU 模式 |

## 📄 License

MIT License

## 🙏 致谢

- [vinai/PhoWhisper](https://github.com/VinAIResearch/PhoWhisper) — 越南语 Whisper 模型
- [snakers4/silero-vad](https://github.com/snakers4/silero-vad) — 高质量 VAD
- [阿里云百炼 DashScope](https://bailian.console.aliyun.com/) — Qwen 大模型 API
- [pyaudiowpatch](https://github.com/s0d3s/PyAudioWPatch) — Windows WASAPI 回环支持

---

<p align="center">
  <b>Real-Time Vietnamese Speech Translation</b><br>
  Built with ❤️ by <a href="https://github.com/MaiMcdull">MaiMcdull</a>
</p>
