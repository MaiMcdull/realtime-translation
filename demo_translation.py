#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
演示多语言翻译功能 - 实际翻译示例
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.translation.qwen_translator import QwenTranslator

def demo_translation():
    """演示实际翻译效果"""
    print("=" * 80)
    print("多语言翻译演示")
    print("=" * 80)
    
    test_phrases = [
        "Xin chào, tôi là sinh viên đại học",
        "Cảm ơn bạn rất nhiều",
        "Trường đại học công nghệ ở thành phố Hồ Chí Minh",
        "Chính phủ Việt Nam phát triển kinh tế và văn hóa"
    ]
    
    print("\n测试文本（越南语）:")
    print("-" * 80)
    for i, phrase in enumerate(test_phrases, 1):
        print(f"{i}. {phrase}")
    print("-" * 80)
    
    print("\n" + "=" * 80)
    print("翻译为中文:")
    print("=" * 80)
    
    translator_zh = QwenTranslator(target_language="zh")
    
    for i, phrase in enumerate(test_phrases, 1):
        print(f"\n{i}. 原文: {phrase}")
        translation = translator_zh.translate(phrase)
        print(f"   翻译: {translation}")
    
    print("\n\n" + "=" * 80)
    print("Translation to English:")
    print("=" * 80)
    
    translator_en = QwenTranslator(target_language="en")
    
    for i, phrase in enumerate(test_phrases, 1):
        print(f"\n{i}. Original: {phrase}")
        translation = translator_en.translate(phrase)
        print(f"   Translation: {translation}")
    
    print("\n" + "=" * 80)
    print("演示完成！")
    print("=" * 80)

if __name__ == "__main__":
    try:
        demo_translation()
    except Exception as e:
        print(f"\n错误: {e}")
        print("\n提示: 确保网络连接正常，API密钥配置正确。")
        import traceback
        traceback.print_exc()
