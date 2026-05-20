# 越南语ASR实时翻译系统优化指南

## 概述

本文档描述了针对半正式越南语新闻类音频的ASR优化策略,特别是针对嘈杂回传音频的场景。

## 优化内容

### 1. 配置优化 (config.py)

新增配置项:
- `LENGTH_PENALTY`: 1.2 - 长度惩罚,鼓励生成更长的句子
- `REPETITION_PENALTY`: 1.1 - 重复惩罚,减少重复输出
- `STREAMING_CHUNK_DURATION`: 10秒 - 流处理块大小
- `STREAMING_OVERLAP_DURATION`: 5秒 - 流处理块重叠
- `DOMAIN_VOCABULARY`: 教育/地理/科技等领域词汇
- `PROPER_NOUNS`: 专有名词(大学、地名等)
- `COMMON_ASR_ERRORS`: 常见ASR错误纠正字典

### 2. 音频预处理增强 (audio_preprocessor.py)

新增功能:
- `light_source_separation()`: 轻量级源分离,减少背景音乐
- `rnn_noise_reduction()`: 基于RNN的噪声消除
- `extract_f0_contour()`: F0基频提取(用于音调分析)
- `process_optimized()`: 优化的完整处理流水线
- `add_context_buffer()`: 上下文缓冲管理

### 3. 文本后处理模块 (text_postprocessor.py)

新创建的模块,提供:
- `correct_common_errors()`: 使用混淆矩阵纠正常见错误
- `restore_domain_vocabulary()`: 恢复领域专有词汇
- `normalize_numbers()`: 数字表达规范化
- `capitalize_proper_nouns()`: 专有名词大写
- `fix_sentence_boundaries()`: 句子边界修正
- `process_streaming()`: 流式处理文本合并

### 4. PhoWhisper ASR优化 (pho_whisper.py)

优化内容:
- 集成TextPostprocessor后处理
- 增强的流式处理,使用10秒块+5秒重叠
- 优化的波束搜索参数(beam_size=8, temperature=0.2)
- 增加max_new_tokens到512以支持更长句子
- transcribe_with_overlap支持智能结果合并

## 使用方法

### 基本使用

```python
from src.asr.pho_whisper import PhoWhisperASR

asr = PhoWhisperASR()
text = asr.transcribe(audio_data)
```

### 流式处理

```python
# 逐块处理
for chunk in audio_chunks:
    text = asr.transcribe_streaming(chunk)
    if text:
        # 处理识别结果

# 最终处理
final_text = asr.transcribe_streaming(final_chunk, is_final=True)
```

### 分块处理长音频

```python
text = asr.transcribe_with_overlap(long_audio)
```

## 常见错误纠正示例

已包含的常见错误:
- "chó" → "cho"
- "cam gỗ" → "cũng có"
- "toại trứng quốc" → "Trung Quốc"
- "mọc xinh" → "máy bay không người lái"
- 等等...

## 调优建议

1. **噪声环境**: 如果噪声很大,可以在config中调整:
   - 增加BEAM_SIZE到10-12
   - 稍微提高TEMPERATURE到0.25-0.3

2. **领域词汇**: 根据实际需求在config.py的DOMAIN_VOCABULARY中添加更多词汇

3. **延迟控制**: 调整STREAMING_CHUNK_DURATION和STREAMING_OVERLAP_DURATION来平衡延迟和精度

## 性能目标

在嘈杂回传音频上:
- 目标WER < 10%
- 音调识别准确率 > 85%
- 专有名词识别准确率 > 90%
