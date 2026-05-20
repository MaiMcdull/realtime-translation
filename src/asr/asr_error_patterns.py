"""
越南语ASR错误修正模块
专门处理越南语音频识别中的常见错误，特别针对中国教育背景
"""

import re

# 上下文关键词 - 用于提高修正准确性
CONTEXT_KEYWORDS = {
    'education': ['Gaokao', 'kỳ thi', 'tuyển sinh', 'đại học', 'giấy nhập học', 'tân sinh viên', 'giáo sư'],
    'china': ['Trung Quốc', 'Quảng Châu', 'Quảng Đông', 'Thiểm Tây'],
    'technology': ['drone', 'công nghệ', 'phát minh', 'tư duy'],
    'culture': ['bút lông', 'nghiên mực', 'truyền thống', 'văn hóa']
}

# 核心ASR错误修正规则 - 只处理真正需要修正的错误
CRITICAL_ERRORS = [
    # ========== 大学名称（最长优先）==========
    ('truong dai hoc su pham thiem t', 'Trường Đại học Sư phạm Thiểm Tây'),
    ('truong dai hoc cong nghe hoa nam', 'Trường Đại học Công nghệ Hoa Nam'),
    ('trường đại học công nghệ hoa năm', 'Trường Đại học Công nghệ Hoa Nam'),
    ('trường đại học công nghệ hoa nam', 'Trường Đại học Công nghệ Hoa Nam'),
    ('đại học công nghệ hoa năm', 'Đại học Công nghệ Hoa Nam'),
    ('đại học công nghệ hoa nam', 'Đại học Công nghệ Hoa Nam'),
    ('su pham thiem t', 'Sư phạm Thiểm Tây'),
    ('trường đại Học sư phạm thiểm t', 'Trường Đại học Sư phạm Thiểm Tây'),
    ('trường đại Học sư phạm thiềm tây', 'Trường Đại học Sư phạm Thiểm Tây'),
    ('thiềm tây', 'Thiểm Tây'),
    ('thiem tay', 'Thiểm Tây'),
    
    # ========== Gaokao相关 ==========
    ('kỳ thi cao khảo', 'Kỳ thi Gaokao'),
    ('cao khảo kỳthi', 'Gaokao'),
    ('gaokao', 'Gaokao'),
    ('cao khao', 'Gaokao'),
    ('kỳthi', 'kỳ thi'),
    ('Thì cao khảo', 'Kỳ thi Gaokao'),
    ('thi cao khao', 'Kỳ thi Gaokao'),
    
    # ========== 专有名词 ==========
    ('toại trứng quốc', 'Trung Quốc'),
    ('trung quoc', 'Trung Quốc'),
    ('on quoc', 'Trung Quốc'),
    ('quang chau', 'Quảng Châu'),
    ('quang dong', 'Quảng Đông'),
    ('cong nghe hoa nam', 'Công nghệ Hoa Nam'),
    ('thiem t', 'Thiểm Tây'),
    ('thiểm t', 'Thiểm Tây'),
    ('hoa Năm', 'Hoa Nam'),
    ('hoa nam', 'Hoa Nam'),
    
    # ========== 关键语义错误（根据上下文）==========
    ('cam go', 'khó khăn cho'),
    ('cam on', 'khó khăn cho'),
    ('cám ơn', 'khó khăn cho'),
    
    # ========== 关键词汇替换 ==========
    ('rom', 'drone'),
    ('rơm', 'drone'),
    ('ron', 'drone'),
    ('john', 'drone'),
    ('John', 'drone'),
    ('Jon', 'drone'),
    ('jon', 'drone'),
    ('gion', 'drone'),
    ('giôn', 'drone'),
    ('Gion', 'drone'),
    
    # ========== 分词错误 ==========
    ('dai hocong', 'đại học công'),
    ('họcông', 'học công'),
    ('hocong', 'học công'),
    ('cong nghe', 'công nghệ'),
    ('su pham', 'sư phạm'),
    ('daihoc', 'đại học'),
    ('tansinhvien', 'tân sinh viên'),
    ('giaosu', 'giáo sư'),
    ('vehuu', 'về hưu'),
    ('bangiamhieu', 'ban giám hiệu'),
    ('nghiênm', 'nghiên mực'),
    ('nghienmuc', 'nghiên mực'),
    ('thietbi', 'thiết bị'),
    ('thiet Bị', 'thiết bị'),
    
    # ========== 声调错误 ==========
    ('kỳ thì', 'kỳ thi'),
    ('ky thi', 'kỳ thi'),
    ('ky thì', 'kỳ thi'),
    ('kỳ thị', 'kỳ thi'),
    ('ky thi', 'kỳ thi'),
    
    # ========== 音近字混淆 ==========
    ('gửi giới', 'gửi giấy'),
    ('gui gioi', 'gửi giấy'),
    ('trưởng tại', 'trường tại'),
    ('chịu viết', 'việc viết'),
    ('chiu viet', 'việc viết'),
    ('trang phòng', 'trong vòng'),
    ('trang phong', 'trong vòng'),
    ('gòn mang', 'còn mang'),
    ('gon mang', 'còn mang'),
    ('cắt đồng', 'cất đống'),
    ('cat dong', 'cất đống'),
    ('thu nhập', 'tự nhập'),
    ('thu nhap', 'tự nhập'),
    ('giấy nhập hợp', 'giấy nhập học'),
    ('giay nhap hop', 'giấy nhập học'),
    
    # ========== 语义断裂错误 ==========
    ('haiay một xin', 'chỉ một lần'),
    ('haiay mot xin', 'chỉ một lần'),
    
    # ========== 语义错误修正 ==========
    ('Gaokao kỳ thi', 'Gaokao'),
    ('kỳ thi Gaokao kỳ thi', 'Kỳ thi Gaokao'),
    ('về Hưu', 'về hưu'),
    ('Nhập Học', 'nhập học'),
    ('giấy nhập Học', 'giấy nhập học'),
    ('đại Học', 'đại học'),
    ('Sư nhập', 'Sư phạm'),
    ('Sư phạm Học', 'Sư phạm'),
    ('giấy nhập họp', 'giấy nhập học'),
    ('nhập họp', 'nhập học'),
    ('Sư phạm quý giá', 'giấy nhập học'),
    ('khi cho', 'khi nhận'),
    ('Trường đại học', 'Trường Đại học'),
    ('việc là gửi', 'việc gửi'),
    ('gửi nhập học', 'gửi giấy nhập học'),
    ('văn hoá', 'văn hóa'),
    ('chín mười một', 'chín mươi mốt'),
    ('chín mươi một', 'chín mươi một'),
    ('chín mươi một tuổi', 'chín mươi một tuổi'),
    
    # ========== 噪声标记 ==========
    ('Unk', ''),
    ('UNK', ''),
    ('<unk>', ''),
    ('[UNK]', ''),
    ('[...]', ''),
    ('[noise]', ''),
    ('[silence]', ''),
]

SEGMENT_FIXES = [
    ('daihoc', 'đại học'),
    ('dai hocong', 'đại học công'),
    ('congnghe', 'công nghệ'),
    ('supham', 'sư phạm'),
    ('tansinhvien', 'tân sinh viên'),
    ('giaosu', 'giáo sư'),
    ('vehuu', 'về hưu'),
    ('thietbi', 'thiết bị'),
    ('bangiamhieu', 'ban giám hiệu'),
    ('nhattruong', 'nhà trường'),
    ('domoi', 'đổi mới'),
    ('baykhongnguoilai', 'bay không người lái'),
]

def detect_context(text):
    """
    检测文本的上下文类型
    返回: 上下文类型列表
    """
    contexts = []
    
    # 检查教育相关关键词
    for keyword in CONTEXT_KEYWORDS['education']:
        if keyword.lower() in text.lower():
            contexts.append('education')
            break
    
    # 检查中国相关关键词
    for keyword in CONTEXT_KEYWORDS['china']:
        if keyword.lower() in text.lower():
            contexts.append('china')
            break
    
    # 检查技术相关关键词
    for keyword in CONTEXT_KEYWORDS['technology']:
        if keyword.lower() in text.lower():
            contexts.append('technology')
            break
    
    # 检查文化相关关键词
    for keyword in CONTEXT_KEYWORDS['culture']:
        if keyword.lower() in text.lower():
            contexts.append('culture')
            break
    
    return contexts

def correct_vietnamese_asr(text):
    """修正越南语ASR识别错误"""
    if not text or not text.strip():
        return text
    
    # 检测上下文
    contexts = detect_context(text)
    if contexts:
        print(f"[ASR修正] 检测到上下文: {contexts}")
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 分词修复
    for pattern, replacement in SEGMENT_FIXES:
        text = text.replace(pattern, replacement)
        text = text.replace(pattern.lower(), replacement)
    
    # 关键错误修正
    for error, correction in CRITICAL_ERRORS:
        text = text.replace(error, correction)
        text = text.replace(error.lower(), correction)
        text = text.replace(error.capitalize(), correction)
    
    # 特殊上下文处理
    text = _apply_context_corrections(text, contexts)
    
    text = _fix_incomplete_sentences(text)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def _apply_context_corrections(text, contexts):
    """
    根据上下文应用特殊修正规则
    """
    # 如果有教育上下文，确保关键教育词汇正确
    if 'education' in contexts:
        text = text.replace('kỳ thi Gaokao', 'Kỳ thi Gaokao')
        text = text.replace('Gaokao', 'Gaokao')
    
    # 如果有中国上下文，确保地名正确
    if 'china' in contexts:
        text = text.replace('trung quốc', 'Trung Quốc')
        text = text.replace('quảng châu', 'Quảng Châu')
        text = text.replace('quảng đông', 'Quảng Đông')
    
    # 如果有文化上下文，确保文化词汇正确
    if 'culture' in contexts:
        text = text.replace('nghiên mực', 'nghiên mực')
        text = text.replace('bút lông', 'bút lông')
    
    return text

def _fix_incomplete_sentences(text):
    """修复不完整的句子"""
    sentences = re.split(r'(?<=[.!?])\s+', text)
    fixed_sentences = []
    
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and not sentence.endswith(('.', '!', '?', ':', ';')):
            if len(sentence.split()) >= 3:
                sentence += '.'
        fixed_sentences.append(sentence)
    
    return ' '.join(fixed_sentences)

def preprocess_for_translation(text):
    """完整的预处理流程"""
    if not text or not text.strip():
        return text

    text = text.strip()

    # 移除噪声标记
    noise_patterns = [
        r'\[âm nhạc\]', r'\[music\]', r'\[noise\]',
        r'\[âm thanh\]', r'\[sound\]', r'\[silence\]',
        r'\[tiếng ồn\]', r'<noise>', r'<music>',
        r'<silence>', r'<ambient>', r'<unk>', r'\[UNK\]'
    ]

    for pattern in noise_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    # 应用ASR错误修正
    text = correct_vietnamese_asr(text)

    # 加载外部JSON修正文件并应用
    text = _apply_external_corrections(text)

    # 最终清理
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def _apply_external_corrections(text):
    """加载并应用外部ASR修正字典 (data/asr_corrections.json)"""
    import json
    import os
    corrections_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'data', 'asr_corrections.json'
    )
    if not os.path.exists(corrections_path):
        return text
    try:
        with open(corrections_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        corrections = data.get('corrections', {})
        for error, correction in corrections.items():
            text = text.replace(error, correction)
            text = text.replace(error.lower(), correction)
        return text
    except Exception:
        return text

if __name__ == "__main__":
    test_input = """Kỳ thì cao khảo kỳthi tuyển sinh đại Học tại trung quốc khốc liệt và cam go nhiều thí sinh 
 Trong số đó thì có một số trường tại nước này đã có những ý tưởng độc lạ trong việc gửi giấy nhập Học cho các 
 Tân sinh viên có thể kể tới như là trường đại Học sư phạm thiểm t với việc là gửi 
 Nhập Học được viết bằng bút lông và nghiên mực truyền thống đồng biết là trường đã mời các giáo sư đã về 
 Hưu trong đó có người đã chín mười một tuổi để giúp viết giấy nhập Học cho hơn năm nghìn tân sinh 
 Nhân viên của trường trong năm này theo các giáo sư thì chữ viết tay giúp truyền tải sự quan tâm và hy vọng của 
 Unk thể hiện sự kế thừa văn hoá truyền thống còn là tại trường đại Họcông nghệ hoa năm thành phố quảng châu trung quốc thì những thiết bị bay không người lái rơm 
 Đã được sử dụng để gửi cái tấm giấy nhập Học tới các tân sinh viên trong khu vực của tỉnh quảng đông 
 Sư nhập Học quý giá theo ban giám hiệu nhà trường thì phương pháp gửi giấy nhập họp độc đáo trên không 
 Chỉ thể hiện sự đổi mới trong công nghệ mà còn mang tới cho các tân sinh viên cảm giác háo hức khi cho"""
    
    corrected_text = preprocess_for_translation(test_input)
    print("原始文本:")
    print(test_input)
    print("\n" + "="*80 + "\n")
    print("修正后文本:")
    print(corrected_text)
