# 越南语ASR错误模式分析报告

## Part A: 错误模式摘要

### 错误类型分类

| 错误类型 | ASR输出 | 正确输出 | 原因分析 | 频率 |
|---------|---------|---------|---------|------|
| **音近字混淆** | kỳ thị tuyển sinh | kỳ thi tuyển sinh | thị/thi 音近，thi更常用 | 高 |
| **音近字混淆** | gửi giới nhập học | gửi giấy nhập học | giới/giấy 元音混淆 | 高 |
| **音近字混淆** | trưởng tại nước | trường tại nước | ư/ươ 韵母混淆 | 中 |
| **音近字混淆** | thiềm tây | Thiểm Tây | iề/iể 声调+韵母错误 | 中 |
| **音近字混淆** | nghiênm | nghiên | m/null 辅音误增 | 低 |
| **音近字混淆** | chín mươi | chín mười | mươi/mười 声调混淆 | 高 |
| **音近字混淆** | ron | drone | 外来词音节丢失 | 高 |
| **切词错误** | haiay một xin | chỉ một lần | 分词错误导致语义混乱 | 高 |
| **切词错误** | gióng | giống | ng/null 辅音丢失 | 低 |
| **借词拼写** | ron | drone | 英文外来词拼写错误 | 高 |
| **语法搭配** | gửi giới nhập học | gửi giấy nhập học | giới/giấy 名词误用 | 高 |
| **语法搭配** | chịu viết tay | việc viết tay | 动词→动名词结构 | 高 |
| **语法搭配** | sự Còn | sự còn | 词性+助词错误 | 中 |
| **语义断裂** | 句子末尾截断 | 完整句子 | VAD提前切分 | 中 |
| **大小写错误** | Trong vòng | trong vòng | 词首专有名词误大写 | 高 |
| **声调错误** | gòn mang tới | còn mang tới | 声调完全错误 | 中 |

---

## Part B: 推荐校正规则

### B.1 正则表达式规则 (Python代码)

```python
# Part B: 正则表达式校正规则

REGEX_CORRECTION_RULES = [
    # 规则1: 修复 "kỳ thị tuyển sinh" → "kỳ thi tuyển sinh"
    (r'\b(kỳ)\s+(thị)\s+(tuyển)\s+(sinh)\b', r'\1 thi \3 \4'),
    (r'\b(thị)\s+(tuyển)\b', r'thi \2'),

    # 规则2: 修复 "gửi giới nhập học" → "gửi giấy nhập học"
    (r'\b(gửi)\s+(giới)\s+(nhập\s+học)\b', r'\1 giấy \3'),
    (r'\b(gửi)\s+(giới)\b', r'\1 giấy'),
    (r'\b(giới)\s+(nhập)\b', r'giấy \2'),

    # 规则3: 修复 "thiềm tây" → "Thiểm Tây" (陕西)
    (r'\b(thiềm)\s+(tây)\b', r'Thiểm Tây'),
    (r'\b(thiềm)\s+(Tây)\b', r'Thiểm Tây'),
    (r'\b(sư\s+phạm)\s+(thiềm)\s+(tây)\b', r'\1 Thiểm \3'),

    # 规则4: 修复 "haiay" → "chỉ"
    (r'\b(haiay)\s+(một)\b', r'chỉ một'),
    (r'\b(haiay)\s+(một)\s+(xin|lần)\b', r'chỉ một \3'),
    (r'\b(haiay)\b', r'chỉ'),

    # 规则5: 修复 "ron" → "drone" (无人机)
    (r'\b(thiết\s+bị\s+bay\s+không\s+người\s+lái)\s+ron\b', r'\1 drone'),
    (r'\b(ron)\b', r'drone'),

    # 规则6: 修复 "chịu viết tay" → "việc viết tay"
    (r'\b(chịu)\s+(viết\s+tay)\b', r'việc \2'),

    # 规则7: 修复 "trong phòng" → "trong vòng"
    (r'\b(trang\s+phòng)\b', r'trong vòng'),
    (r'\b(trong)\s+(phòng)\s+', r'\1 vòng '),

    # 规则8: 修复 "gòn mang tới" → "còn mang tới"
    (r'\b(gòn)\s+(mang)\b', r'còn \2'),

    # 规则9: 修复 "sự Còn" → "sự còn"
    (r'\b(sự)\s+(Còn)\b', r'sự còn'),

    # 规则10: 修复 "mươi" → "mười"
    (r'\b(chín)\s+(mươi)\b', r'\1 mười'),
    (r'\b(mươi)\b', r'mười'),
    (r'\b(bốn|một|hai|ba|năm|sáu|bảy|tám|chín)\s+(mươi)\b',
     lambda m: f'{m.group(1)} mười'),

    # 规则11: 修复 "nghiênm" → "nghiên"
    (r'\b(nghiên)m\b', r'\1'),

    # 规则12: 修复 "trưởng" → "trường" (在特定上下文)
    (r'\b(trưởng)\s+(tại)\b', r'trường \2'),
    (r'\b(trưởng)\s+(đại)\b', r'trường \2'),
    (r'\b(trưởng)\s+(học)\b', r'trường \2'),

    # 规则13: 修复 "nhập hợp" → "nhập học"
    (r'\b(nhập)\s+(hợp)\b', r'\1 học'),
]
```

### B.2 声学特征规则 (基于FST)

```
# 有限状态转换器 (FST) 规则示例

# 规则R1: i → ê 在特定辅音后
Phoneme(i) + Context(C_v) → Phoneme(ê)

# 规则R2: giới → giấy 元音替换
giới → giấy [when following g + + ờ]

# 规则R3: thị → thi 声母替换
thị → thi [when before t + + uyển]

# 规则R4: trưởng → trường 韵母规范化
trưởng → trường [word_boundary]
```

---

## Part C: 实施步骤

### 工程师角色

#### 步骤一：数据收集与标注

```python
# 数据收集脚本示例
import json
from pathlib import Path

def collect_training_data():
    """
    收集ASR错误-正确对
    目标: 500-1000条类似风格的样本
    """
    error_correct_pairs = [
        {
            "error": "kỳ thị tuyển sinh",
            "correct": "kỳ thi tuyển sinh",
            "context": "高考",
            "type": "phonetic_confusion"
        },
        {
            "error": "gửi giới nhập học",
            "correct": "gửi giấy nhập học",
            "context": "录取通知书",
            "type": "vowel_confusion"
        },
        # ... 更多样本
    ]

    # 保存为JSON格式
    output_path = Path("data/asr_error_corrections.json")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(error_correct_pairs, f, ensure_ascii=False, indent=2)

    return len(error_correct_pairs)
```

#### 步骤二：模型微调

```python
# 使用BART/T5微调纠错模型
from transformers import BartForConditionalGeneration, BartTokenizer

def train_correction_model(train_data_path, output_dir):
    """
    训练ASR纠错模型
    """
    model = BartForConditionalGeneration.from_pretrained('facebook/bart-base')
    tokenizer = BartTokenizer.from_pretrained('facebook/bart-base')

    # 格式: 错误文本 → 正确文本
    train_dataset = load_dataset('json', data_files=train_data_path)

    # 微调参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=10,
        per_device_train_batch_size=16,
        learning_rate=3e-5,
        warmup_steps=500,
        logging_steps=100,
        save_steps=1000,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    trainer.train()
    model.save_pretrained(f"{output_dir}/final_model")
```

#### 步骤三：集成后处理模块

```python
# 在ASR流程中集成纠错模型
class HybridPostprocessor:
    def __init__(self, rule_based_processor, ml_correction_model):
        self.rule_processor = rule_based_processor
        self.ml_model = ml_correction_model

    def process(self, asr_output):
        # 第一步: 规则基础校正
        text = self.rule_processor.process(asr_output)

        # 第二步: ML模型校正 (可选，用于复杂错误)
        if self.ml_model:
            text = self.ml_model.correct(text)

        return text
```

### 数据标注角色

#### 标注规范

```
标注指南 v1.0

1. 错误分类标签:
   - phonetic_confusion: 音近字混淆
   - tone_error: 声调错误
   - segmentation_error: 切词错误
   - loan_word_error: 借词拼写错误
   - collocation_error: 语法搭配错误
   - truncation: 截断错误

2. 标注示例:

   原始: "kỳ thị tuyển sinh đại học"
   标注: "kỳ [thi tuyển sinh] đại học"
         ↑      ↑
         错误   正确

3. 质量要求:
   - 每条样本需2名标注员独立标注
   - Kappa系数 ≥ 0.8
   - 每日抽检比例 ≥ 5%
```

#### 标注工具配置

```json
{
  "label_config": {
    "error_types": [
      {"id": 1, "name": "phonetic_confusion", "color": "#FF6B6B"},
      {"id": 2, "name": "tone_error", "color": "#4ECDC4"},
      {"id": 3, "name": "segmentation_error", "color": "#45B7D1"},
      {"id": 4, "name": "loan_word_error", "color": "#96CEB4"},
      {"id": 5, "name": "collocation_error", "color": "#FFEAA7"},
      {"id": 6, "name": "truncation", "color": "#DDA0DD"}
    ],
    "minimum_samples": 500,
    "quality_threshold": 0.8
  }
}
```

---

## Part D: VAD优化建议

### 针对句子截断问题的优化

```python
# 建议在VAD配置中增加尾部静音等待时间

VAD_CONFIG = {
    # 当前配置 (可能导致截断)
    "min_silence_duration_ms": 300,
    "speech_pad_ms": 150,

    # 建议配置 (减少截断)
    "min_silence_duration_ms": 500,  # +200ms
    "speech_pad_ms": 250,            # +100ms
    "max_segment_duration_ms": 30000, # 30秒最大片段
}

# 或者在应用层增加等待逻辑
class SegmentValidator:
    def __init__(self):
        self.min_complete_words = 3
        self.tail_silence_threshold = 0.2  # 200ms

    def is_segment_complete(self, text, audio_duration):
        # 检查文本是否完整
        has_ending_punctuation = any(p in text for p in '.!?。！？')

        # 检查尾部是否有足够静音
        has_sufficient_silence = audio_duration >= self.tail_silence_threshold

        # 如果文本不完整且静音不够，延迟输出
        if not has_ending_punctuation and not has_sufficient_silence:
            return False

        return True
```

---

## 附录: 完整错误映射表

| 序号 | ASR错误 | 正确输出 | 类型 |
|-----|---------|---------|------|
| 1 | kỳ thị tuyển sinh | kỳ thi tuyển sinh | 音近 |
| 2 | gửi giới nhập học | gửi giấy nhập học | 音近 |
| 3 | thiềm tây | Thiểm Tây | 声调+韵母 |
| 4 | haiay một xin | chỉ một lần | 切词 |
| 5 | ron | drone | 借词 |
| 6 | chịu viết tay | việc viết tay | 语法 |
| 7 | trang phòng ba mươi phút | trong vòng ba mươi phút | 切词 |
| 8 | gòn mang tới | còn mang tới | 声调 |
| 9 | nghiênm | nghiên | 辅音 |
| 10 | trưởng tại | trường tại | 韵母 |
| 11 | nhập hợp | nhập học | 韵母 |
| 12 | sự Còn | sự còn | 大小写 |
| 13 | chín mươi | chín mười | 声调 |

---

**文档版本**: v1.0
**创建日期**: 2024
**维护者**: ASR优化团队
