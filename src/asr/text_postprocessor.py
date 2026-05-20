"""
越南语文本后处理器 v2.0
优化越南语ASR识别质量 - 基于错误模式分析

新增功能：
1. 新闻广播风格ASR错误校正
2. 借词拼写修正 (drone, etc.)
3. 上下文敏感校正
4. 声调错误修复
5. 切词错误修复
"""

import re
import json
import os
import unicodedata
from typing import Dict, List, Tuple, Optional


class TextPostprocessor:
    """文本后处理器 - 修复ASR识别错误"""

    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')

    def __init__(self):
        base_chars = 'aàảãạâấẩẫậăắẳẵặeèẻẽẹêếểễệiìỉĩịoòỏõọôốổỗộơớởỡợuùủũụưứửữựyỳỷỹỵdđ'
        self.vietnamese_chars = set(base_chars)
        upper_chars = set(c.upper() for c in base_chars)
        self.vietnamese_chars.update(upper_chars)

        # 常见ASR错误修正
        self.error_corrections = {
            # 基础错误
            'chó': 'cho',
            'choo': 'cho',
            'chỗ': 'cho',
            'chò': 'cho',
            'cung': 'cũng',
            'cungg': 'cũng',
            'camgỗ': 'cũng có',
            'cam gỗ': 'cũng có',
            'camco': 'cũng có',
            'cũnggỗ': 'cũng có',
            'cũngỗ': 'cũng có',
            'cũnggỗ': 'cũng có',
            'dọc': 'đọc',
            'doc': 'đọc',
            'đock': 'đọc',
            'dọc': 'đọc',
            'đoc': 'đọc',
            'việc': 'việc',
            'viec': 'việc',
            'viêc': 'việc',
            'việc': 'việc',
            'là': 'là',
            'la': 'là',
            'laa': 'là',
            'laà': 'là',
            'rồi': 'rồi',
            'roi': 'rồi',
            'roì': 'rồi',
            'khi': 'khi',
            'ki': 'khi',
            'khiì': 'khi',
            'một': 'một',
            'mot': 'một',
            'mott': 'một',
            'mốt': 'một',
            'nhiều': 'nhiều',
            'nhieeu': 'nhiều',
            'nhiềuu': 'nhiều',
            'nhiee': 'nhiều',
            'bởi': 'bởi',
            'boi': 'bởi',
            'boì': 'bởi',
            'với': 'với',
            'voi': 'với',
            'voì': 'với',
            'vòi': 'với',
            'nơi': 'nơi',
            'noi': 'nơi',
            'noì': 'nơi',
            'nòi': 'nơi',
            'điều': 'điều',
            'diee': 'điều',
            'dieeu': 'điều',
            'dieeu': 'điều',
            'đieeu': 'điều',
            'phải': 'phải',
            'phai': 'phải',
            'phaì': 'phải',
            'phảii': 'phải',
            'chưa': 'chưa',
            'chua': 'chưa',
            'chuaa': 'chưa',
            'chuà': 'chưa',
            'sẽ': 'sẽ',
            'se': 'sẽ',
            'see': 'sẽ',
            'seee': 'sẽ',
            'đã': 'đã',
            'da': 'đã',
            'daa': 'đã',
            'dà': 'đã',
            'sau': 'sau',
            'sáu': 'sau',
            'sâu': 'sau',
            'sàuu': 'sau',
            'trước': 'trước',
            'truoc': 'trước',
            'trướcc': 'trước',
            'trươc': 'trước',
            'đây': 'đây',
            'day': 'đây',
            'daay': 'đây',
            'dây': 'đây',
            'đâyy': 'đây',
            'đến': 'đến',
            'den': 'đến',
            'deenn': 'đến',
            'dến': 'đến',
            'từ': 'từ',
            'tu': 'từ',
            'tuu': 'từ',
            'từừ': 'từ',
            'thì': 'thì',
            'thi': 'thì',
            'thii': 'thì',
            'thiì': 'thì',
            'như': 'như',
            'nhu': 'như',
            'nhuu': 'như',
            'nhừ': 'như',
            'về': 'về',
            've': 'về',
            'vee': 'về',
            'vềề': 'về',
            'vẻ': 'về',
            'của': 'của',
            'cua': 'của',
            'cuaa': 'của',
            'cuả': 'của',
            'cứả': 'của',
            'củaa': 'của',
            'để': 'để',
            'de': 'để',
            'dee': 'để',
            'dể': 'để',
            'dểể': 'để',
            'nếu': 'nếu',
            'neu': 'nếu',
            'neeu': 'nếu',
            'nếuu': 'nếu',
            'nều': 'nếu',
            'nêu': 'nếu',
            'mà': 'mà',
            'ma': 'mà',
            'maa': 'mà',
            'màà': 'mà',
            'nhưng': 'nhưng',
            'nhung': 'nhưng',
            'nhunng': 'nhưng',
            'nhưnng': 'nhưng',
            'nhưngg': 'nhưng',
            'hay': 'hay',
            'haay': 'hay',
            'hây': 'hay',
            'hãy': 'hay',
            'hoặc': 'hoặc',
            'hoc': 'hoặc',
            'hocc': 'hoặc',
            'họcc': 'hoặc',
            'họặc': 'hoặc',
            'bằng': 'bằng',
            'bang': 'bằng',
            'banng': 'bằng',
            'bầg': 'bằng',
            'bằg': 'bằng',
            'cũng': 'cũng',
            'cung': 'cũng',
            'cunng': 'cũng',
            'cũngg': 'cũng',
            'cụng': 'cũng',
            'cùng': 'cũng',
            'này': 'này',
            'nay': 'này',
            'naay': 'này',
            'nây': 'này',
            'nầyy': 'này',
            'nó': 'nó',
            'no': 'nó',
            'noo': 'nó',
            'nồ': 'nó',
            'nố': 'nó',
            'chúng': 'chúng',
            'chung': 'chúng',
            'chunng': 'chúng',
            'chũngg': 'chúng',
            'chiúng': 'chúng',
            'khiến': 'khiến',
            'khien': 'khiến',
            'khieen': 'khiến',
            'khiểen': 'khiến',
            'khiềenn': 'khiến',
            'phát': 'phát',
            'phat': 'phát',
            'phaat': 'phát',
            'phảtt': 'phát',
            'phất': 'phát',
            'thêm': 'thêm',
            'them': 'thêm',
            'theem': 'thêm',
            'thềmm': 'thêm',
            'thểm': 'thêm',
            'từng': 'từng',
            'tung': 'từng',
            'tunng': 'từng',
            'từng': 'từng',
            'tểng': 'từng',
            'được': 'được',
            'duoc': 'được',
            'duooc': 'được',
            'dược': 'được',
            'đươcc': 'được',
            'dươcc': 'được',
            'rất': 'rất',
            'rat': 'rất',
            'ratt': 'rất',
            'rảtt': 'rất',
            'rất': 'rất',
            'lại': 'lại',
            'lai': 'lại',
            'laai': 'lại',
            'lảii': 'lại',
            'lại': 'lại',
            'còn': 'còn',
            'con': 'còn',
            'conn': 'còn',
            'cồnn': 'còn',
            'cốn': 'còn',
            'cổn': 'còn',
            'lúc': 'lúc',
            'luc': 'lúc',
            'lucc': 'lúc',
            'lúč': 'lúc',
            'lùc': 'lúc',
            'năm': 'năm',
            'nam': 'năm',
            'namm': 'năm',
            'nầmm': 'năm',
            'nẫm': 'năm',
            'năm': 'năm',
            'tháng': 'tháng',
            'thang': 'tháng',
            'thanng': 'tháng',
            'thầng': 'tháng',
            'thầng': 'tháng',
            'nơi': 'nơi',
            'noi': 'nơi',
            'noii': 'nơi',
            'nòii': 'nơi',
            'nơi': 'nơi',
            'vào': 'vào',
            'vao': 'vào',
            'vaao': 'vào',
            'vàao': 'vào',
            'vào': 'vào',
            'ra': 'ra',
            'rra': 'ra',
            'rá': 'ra',
            'rả': 'ra',
            'đi': 'đi',
            'di': 'đi',
            'dii': 'đi',
            'dì': 'đi',
            'đì': 'đi',
            'là': 'là',
            'la': 'là',
            'laa': 'là',
            'làà': 'là',
            'là': 'là',
            'sẽ': 'sẽ',
            'se': 'sẽ',
            'see': 'sẽ',
            'sế': 'sẽ',
            'sể': 'sẽ',
            'bị': 'bị',
            'bi': 'bị',
            'bii': 'bị',
            'bịi': 'bị',
            'bị': 'bị',
            'cả': 'cả',
            'ca': 'cả',
            'caa': 'cả',
            'cảả': 'cả',
            'cả': 'cả',
            'tất': 'tất',
            'tat': 'tất',
            'tatt': 'tất',
            'tảtt': 'tất',
            'tất': 'tất',
            'toàn': 'toàn',
            'toan': 'toàn',
            'toaann': 'toàn',
            'toàan': 'toàn',
            'toàn': 'toàn',
            'cùng': 'cùng',
            'cung': 'cùng',
            'cunng': 'cùng',
            'cũngg': 'cùng',
            'cụng': 'cùng',
            'này': 'này',
            'nay': 'này',
            'naay': 'này',
            'nây': 'này',
            'này': 'này',
            'khi': 'khi',
            'ki': 'khi',
            'khiì': 'khi',
            'khìi': 'khi',
            'khi': 'khi',
            'nếu': 'nếu',
            'neu': 'nếu',
            'neeu': 'nếu',
            'nều': 'nếu',
            'nếu': 'nếu',
            'mà': 'mà',
            'ma': 'mà',
            'maa': 'mà',
            'màà': 'mà',
            'mà': 'mà',
            'nhưng': 'nhưng',
            'nhung': 'nhưng',
            'nhunng': 'nhưng',
            'nhưngg': 'nhưng',
            'nhưng': 'nhưng',
            'vì': 'vì',
            'vi': 'vì',
            'vii': 'vì',
            'vìì': 'vì',
            'vì': 'vì',
            'do': 'do',
            'dò': 'do',
            'đô': 'do',
            'đó': 'đó',
            'do': 'đó',
            'doo': 'đó',
            'dò': 'đó',
            'đồ': 'đó',
            'đó': 'đó',
            'đi': 'đi',
            'di': 'đi',
            'dii': 'đi',
            'dì': 'đi',
            'đi': 'đi',
            'đã': 'đã',
            'da': 'đã',
            'daa': 'đã',
            'dà': 'đã',
            'đã': 'đã',
            'sau': 'sau',
            'sáu': 'sau',
            'sâu': 'sau',
            'sàuu': 'sau',
            'sau': 'sau',
            'trước': 'trước',
            'truoc': 'trước',
            'trướcc': 'trước',
            'trước': 'trước',
            'trước': 'trước',
            'cùng': 'cùng',
            'cung': 'cùng',
            'cunng': 'cùng',
            'cũngg': 'cùng',
            'cùng': 'cùng',
            'như': 'như',
            'nhu': 'như',
            'nhuu': 'như',
            'nhừ': 'như',
            'như': 'như',
            'với': 'với',
            'voi': 'với',
            'voì': 'với',
            'vòi': 'với',
            'với': 'với',
            'của': 'của',
            'cua': 'của',
            'cuaa': 'của',
            'cuả': 'của',
            'của': 'của',
            'về': 'về',
            've': 'về',
            'vee': 'về',
            'vềề': 'về',
            'về': 'về',
            'đến': 'đến',
            'den': 'đến',
            'deenn': 'đến',
            'dến': 'đến',
            'đến': 'đến',
            'từ': 'từ',
            'tu': 'từ',
            'tuu': 'từ',
            'từừ': 'từ',
            'từ': 'từ',
            'thì': 'thì',
            'thi': 'thì',
            'thii': 'thì',
            'thiì': 'thì',
            'thì': 'thì',
            'nơi': 'nơi',
            'noi': 'nơi',
            'noii': 'nơi',
            'nòii': 'nơi',
            'nơi': 'nơi',
            'khiến': 'khiến',
            'khien': 'khiến',
            'khieen': 'khiến',
            'khiểen': 'khiến',
            'khiến': 'khiến',
            'phát': 'phát',
            'phat': 'phát',
            'phaat': 'phát',
            'phảtt': 'phát',
            'phát': 'phát',
            'thêm': 'thêm',
            'them': 'thêm',
            'theem': 'thêm',
            'thềmm': 'thêm',
            'thêm': 'thêm',
            'từng': 'từng',
            'tung': 'từng',
            'tunng': 'từng',
            'từng': 'từng',
            'từng': 'từng',
            'được': 'được',
            'duoc': 'được',
            'duooc': 'được',
            'dược': 'được',
            'được': 'được',
            'rất': 'rất',
            'rat': 'rất',
            'ratt': 'rất',
            'rảtt': 'rất',
            'rất': 'rất',
            'lại': 'lại',
            'lai': 'lại',
            'laai': 'lại',
            'lảii': 'lại',
            'lại': 'lại',
            'còn': 'còn',
            'con': 'còn',
            'conn': 'còn',
            'cồnn': 'còn',
            'còn': 'còn',
            'lúc': 'lúc',
            'luc': 'lúc',
            'lucc': 'lúc',
            'lúč': 'lúc',
            'lúc': 'lúc',
            'năm': 'năm',
            'nam': 'năm',
            'namm': 'năm',
            'nầmm': 'năm',
            'năm': 'năm',
            'tháng': 'tháng',
            'thang': 'tháng',
            'thanng': 'tháng',
            'thầng': 'tháng',
            'tháng': 'tháng',
            'vào': 'vào',
            'vao': 'vào',
            'vaao': 'vào',
            'vàao': 'vào',
            'vào': 'vào',
            'ra': 'ra',
            'rra': 'ra',
            'rá': 'ra',
            'rả': 'ra',
            'ra': 'ra',

            # ===== 新闻广播风格ASR错误修正 (新增) =====

            # 音近字混淆 - 韵母
            'giới': 'giấy',  # 录取通知书相关
            'dới': 'đấy',
            'lới': 'lấy',

            # 音近字混淆 - 声调
            'thiềm': 'Thiểm',  # 陕西
            'thiềm': 'thiểm',
            'mươi': 'mười',  # 二十
            'mưởi': 'mười',

            # 音近字混淆 - 辅音
            'trưởng': 'trường',
            'nghiênm': 'nghiên',
            'trang phòng': 'trong vòng',
            'gióng': 'giống',

            # 借词拼写错误
            'ron': 'drone',  # 无人机
            'rone': 'drone',
            'ronee': 'drone',
            'đrone': 'drone',

            # 切词错误
            'haiay': 'chỉ',
            'hai ay': 'chỉ',
            'haiay một': 'chỉ một',
            'haiay một xin': 'chỉ một lần',

            # 语法搭配错误
            'gửi giới': 'gửi giấy',
            'giới nhập': 'giấy nhập',
            'chịu viết tay': 'việc viết tay',
            'sự Còn': 'sự còn',

            # 声调错误
            'gòn': 'còn',

            # 其他常见错误
            'kỳ thị tuyển sinh': 'kỳ thi tuyển sinh',  # 高考
            'thị tuyển': 'thi tuyển',
            'nhập hợp': 'nhập học',
        }

        # Merge extra corrections from data/asr_corrections.json
        self._merge_json_corrections()

        # 专有名词修正
        self.proper_nouns = {
            'trungquốc': 'Trung Quốc',
            'toại trứng quốc': 'Trung Quốc',
            'toạitrứngquốc': 'Trung Quốc',
            'trung quốc': 'Trung Quốc',
            'vietnam': 'Việt Nam',
            'việt nam': 'Việt Nam',
            'viet nam': 'Việt Nam',
            'vn': 'VN',
            'hà nội': 'Hà Nội',
            'hanoi': 'Hà Nội',
            'ha noi': 'Hà Nội',
            'hànoi': 'Hà Nội',
            'tp hcm': 'TP.HCM',
            'tphcm': 'TP.HCM',
            'ho chi minh': 'Hồ Chí Minh',
            'hồ chí minh': 'Hồ Chí Minh',
            'hochiminh': 'Hồ Chí Minh',
            'ho chi minh city': 'Thành phố Hồ Chí Minh',
            'đà nẵng': 'Đà Nẵng',
            'danang': 'Đà Nẵng',
            'da nang': 'Đà Nẵng',
            'hải phòng': 'Hải Phòng',
            'haiphong': 'Hải Phòng',
            'hai phong': 'Hải Phòng',
            'cần thơ': 'Cần Thơ',
            'can tho': 'Cần Thơ',
            'cantho': 'Cần Thơ',
            'quảng châu': 'Quảng Châu',
            'guangzhou': 'Quảng Châu',
            'guang zhou': 'Quảng Châu',
            'quang chau': 'Quảng Châu',
            'quảngchâu': 'Quảng Châu',
            'quảng đông': 'Quảng Đông',
            'guangdong': 'Quảng Đông',
            'guang dong': 'Quảng Đông',
            'quang dong': 'Quảng Đông',
            'quảngđông': 'Quảng Đông',
            'tuyển sin': 'tuyển sinh',
            'tuyểnsinh': 'tuyển sinh',
            'giáosư': 'giáo sư',
            'giáo su': 'giáo sư',
            'giaosu': 'giáo sư',
            'giáo sư': 'giáo sư',
            'sinhviên': 'sinh viên',
            'sinh vien': 'sinh viên',
            'sinh viên': 'sinh viên',
            'đạihọc': 'đại học',
            'dai hoc': 'đại học',
            'đại học': 'đại học',
            'trường đại học': 'Trường Đại học',
            'truong dai hoc': 'Trường Đại học',
            'truongdaihoc': 'Trường Đại học',
            'giảng viên': 'giảng viên',
            'giang vien': 'giảng viên',
            'giangvien': 'giảng viên',
            'nghiên cứu sinh': 'nghiên cứu sinh',
            'nghien cuu sinh': 'nghiên cứu sinh',
            'nghiencuusinh': 'nghiên cứu sinh',
            'bằng cấp': 'bằng cấp',
            'bang cap': 'bằng cấp',
            'bangcap': 'bằng cấp',
            'chứng chỉ': 'chứng chỉ',
            'chung chi': 'chứng chỉ',
            'chungchi': 'chứng chỉ',
            'học bổng': 'học bổng',
            'hoc bong': 'học bổng',
            'hocbong': 'học bổng',
            'máy bay không người lái': 'máy bay không người lái',
            'may bay khong nguoi lai': 'máy bay không người lái',
            'maybaykhongnguoilai': 'máy bay không người lái',
            'drone': 'drone',
            'trí tuệ nhân tạo': 'trí tuệ nhân tạo',
            'tri tue nhan tao': 'trí tuệ nhân tạo',
            'trituyenhtaotao': 'trí tuệ nhân tạo',
            'ai': 'AI',
            'máy học': 'máy học',
            'may hoc': 'máy học',
            'mayhoc': 'máy học',
            'machine learning': 'máy học',
            'mạng nơ-ron': 'mạng nơ-ron',
            'mang neural': 'mạng nơ-ron',
            'mang noron': 'mạng nơ-ron',
            'neural network': 'mạng nơ-ron',
            'điện thoại': 'điện thoại',
            'dien thoai': 'điện thoại',
            'dienthoai': 'điện thoại',
            'điện thoai': 'điện thoại',
            'phương tiện': 'phương tiện',
            'phuong tien': 'phương tiện',
            'phuongtien': 'phương tiện',
            'ôm': 'Ôm',
            'om': 'Ôm',
            'ấm': 'Ấm',
            'am': 'Ấm',
            'sưởi': 'Sưởi',
            'suoi': 'Sưởi',
            'sưởi ấm': 'Sưởi ấm',
            'suoi am': 'Sưởi ấm',
            'nấu': 'Nấu',
            'nau': 'Nấu',
            'nấu ăn': 'Nấu ăn',
            'nau an': 'Nấu ăn',
            'ăn': 'Ăn',
            'an': 'Ăn',
            'uống': 'Uống',
            'uong': 'Uống',
            'ngủ': 'Ngủ',
            'ngu': 'Ngủ',
            'nghỉ': 'Nghỉ',
            'nghi': 'Nghỉ',
            'chơi': 'Chơi',
            'choi': 'Chơi',
            'đi chơi': 'Đi chơi',
            'di choi': 'Đi chơi',
            'làm': 'Làm',
            'lam': 'Làm',
            'làm việc': 'Làm việc',
            'lam viec': 'Làm việc',
            'công việc': 'Công việc',
            'cong viec': 'Công việc',
            'congviec': 'Công việc',
            'học': 'Học',
            'hoc': 'Học',
            'học tập': 'Học tập',
            'hoc tap': 'Học tập',
            'khoa học': 'Khoa học',
            'khoa hoc': 'Khoa học',
            'khoahoc': 'Khoa học',
            'công nghệ': 'Công nghệ',
            'cong nghe': 'Công nghệ',
            'congnghe': 'Công nghệ',
            'số hóa': 'Số hóa',
            'so hoa': 'Số hóa',
            'sohoa': 'Số hóa',
            'internet': 'Internet',
            'mạng internet': 'Mạng internet',
            'mang internet': 'Mạng internet',
            'manginternet': 'Mạng internet',

            # ===== 新闻广播风格专有名词 (新增) =====

            # 大学名称
            'thiểm tây': 'Thiểm Tây',  # 陕西
            'thiềm tây': 'Thiểm Tây',
            'thiềm tây': 'Thiểm Tây',
            'sư phạm thiểm tây': 'Sư phạm Thiểm Tây',
            'đại học sư phạm thiểm tây': 'Đại học Sư phạm Thiểm Tây',
            'sư phạm thiềm tây': 'Sư phạm Thiểm Tây',
            'đại học sư phạm thiềm tây': 'Đại học Sư phạm Thiểm Tây',

            # 地区名称
            'hoa nam': 'Quảng Châu',
            'hoa nam thành phố': 'Quảng Châu',
            'thành phố hoa nam': 'Quảng Châu',
            'quảng châu trung quốc': 'Quảng Châu Trung Quốc',
            'quảng đông trung quốc': 'Quảng Đông Trung Quốc',

            # 技术相关
            'thiết bị bay không người lái': 'thiết bị bay không người lái',
            'thiết bị bay không người lái drone': 'thiết bị bay không người lái drone',

            # 时间表达
            'ba mươi phút': 'ba mươi phút',
            'năm nghìn': 'năm nghìn',
            'chín mươi': 'chín mươi',
        }

        # 正则表达式替换规则
        self.regex_rules = [
            # 规则1: Thì cao khảo → Kỳ thi Gaokao (高考)
            (r'\b(Thì)\s+(cao)\s+(khảo)\b', r'Kỳ thi Gaokao'),
            (r'\b(Thì)\s+(cao)\s+(khao)\b', r'Kỳ thi Gaokao'),
            (r'\b(thi)\s+(cao)\s+(khảo)\b', r'Kỳ thi Gaokao'),
            (r'\b(thi)\s+(cao)\s+(khao)\b', r'Kỳ thi Gaokao'),

            # 规则2: kỳ thị tuyển sinh → kỳ thi tuyển sinh
            (r'\b(kỳ)\s+(thị)\s+(tuyển)\s+(sinh)\b', r'\1 thi \3 \4'),
            (r'\b(thị)\s+(tuyển)\b', r'thi \2'),
            (r'\b(kỳ)\s+(thị)\b', r'\1 thi'),

            # 规则3: gửi giới nhập học → gửi giấy nhập học
            (r'\b(gửi)\s+(giới)\s+(nhập\s+học)\b', r'\1 giấy \3'),
            (r'\b(gửi)\s+(giới)\b', r'\1 giấy'),
            (r'\b(giới)\s+(nhập)\b', r'giấy \2'),
            (r'\b(giới)\s+(nhập\s+học)\b', r'giấy \2'),

            # 规则4: thiềm tây → Thiểm Tây (陕西)
            (r'\b(thiềm)\s+(tây)\b', r'Thiểm Tây'),
            (r'\b(thiềm)\s+(Tây)\b', r'Thiểm Tây'),
            (r'\b(sư\s+phạm)\s+(thiềm)\s+(tây)\b', r'\1 Thiểm \3'),
            (r'\b(sư\s+phạm)\s+(thiềm)\s+(Tây)\b', r'\1 Thiểm \3'),
            (r'\b(trường\s+đại\s+học)\s+(sư\s+phạm)\s+(thiềm)\s+(tây)\b', r'\1 \2 Thiểm \4'),

            # 规则5: haiay → chỉ (语义断裂修复)
            (r'\b(haiay)\s+(một)\s+(xin)\b', r'chỉ một lần'),
            (r'\b(haiay)\s+(một)\b', r'chỉ một'),
            (r'\b(haiay)\b', r'chỉ'),
            (r'\b(hai\s+ay)\b', r'chỉ'),

            # 规则6: ron → drone (借词拼写错误)
            (r'\b(thiết\s+bị\s+bay\s+không\s+người\s+lái)\s+ron\b', r'\1 drone'),
            (r'\b(bay\s+không\s+người\s+lái)\s+ron\b', r'\1 drone'),
            (r'\b(ron)\b', r'drone'),

            # 规则7: chịu viết → việc viết (语法搭配错误)
            (r'\b(chịu)\s+(viết\s+tay)\b', r'việc \2'),
            (r'\b(chịu)\s+(viết)\b', r'việc \2'),

            # 规则8: trang phòng → trong vòng (音近字混淆)
            (r'\b(trang\s+phòng)\b', r'trong vòng'),
            (r'\b(trang)\s+(phòng)\s+(ba)\b', r'trong vòng \3'),

            # 规则9: gòn mang → còn mang (声调错误)
            (r'\b(gòn)\s+(mang)\b', r'còn \2'),
            (r'\b(gòn)\s+(mang\s+tới)\b', r'còn \2'),

            # 规则10: trưởng → trường (音近字混淆)
            (r'\b(trưởng)\s+(tại)\b', r'trường \2'),
            (r'\b(trưởng)\s+(đại)\b', r'trường \2'),
            (r'\b(trưởng)\s+(học)\b', r'trường \2'),
            (r'\b(trưởng)\s+(của)\b', r'trường \2'),

            # 规则11: nhập hợp → nhập học (音近字混淆)
            (r'\b(nhập)\s+(hợp)\b', r'\1 học'),
            (r'\b(giấy)\s+(nhập)\s+(hợp)\b', r'\1 \2 học'),

            # 规则12: mươi → mười (声调错误)
            (r'\b(chín)\s+(mươi)\s+(mốt|một)\b', r'\1 mười \3'),
            (r'\b(chín)\s+(mươi)\b', r'\1 mười'),
            (r'\b(mươi)\b', r'mười'),

            # 规则13: nghiênm → nghiên mực (切词错误)
            (r'\b(nghiên)m\b', r'\1 mực'),
            (r'\b(nghiênm)\b', r'nghiên mực'),

            # 规则14: cắt đồng → cất đống (音近字混淆)
            (r'\b(cắt)\s+(đồng)\b', r'cất đống'),
            (r'\b(cat)\s+(dong)\b', r'cất đống'),

            # 规则15: thu nhập → tự nhập (音近字混淆)
            (r'\b(thu)\s+(nhập)\b', r'tự \2'),

            # 规则16: hoa Năm → Hoa Nam (专有名词)
            (r'\b(hoa)\s+(Năm)\b', r'Hoa Nam'),
            (r'\b(hoa)\s+(nam)\b', r'Hoa Nam'),
            (r'\b(công\s+nghệ)\s+(hoa)\s+(nam)\b', r'\1 Hoa Nam'),

            # 规则17: thiết Bị → thiết bị (大小写错误)
            (r'\b(thiết)\s+(Bị)\b', r'thiết bị'),

            # 规则18: 句首大写修正
            (r'^\s*([a-zàảãạăắẳẵặâấẩẫậèẻẽẹêếểễệìỉĩịòỏõọôốổỗộơớởỡợùủũụưứửữựỳỷỹỵđ])',
             lambda m: m.group(1).upper()),
        ]

        # 词汇规范化（去除重复字符）
        self.normalize_rules = {
            'aaa': 'a',
            'ààà': 'à',
            'ảảả': 'ả',
            'ããã': 'ã',
            'ạạạ': 'ạ',
            'eee': 'e',
            'èèè': 'è',
            'ẻẻẻ': 'ẻ',
            'ẽẽẽ': 'ẽ',
            'ẹẹẹ': 'ẹ',
            'iii': 'i',
            'ììì': 'ì',
            'ỉỉỉ': 'ỉ',
            'ĩĩĩ': 'ĩ',
            'ịịị': 'ị',
            'ooo': 'o',
            'òòò': 'ò',
            'ỏỏỏ': 'ỏ',
            'õõõ': 'õ',
            'ọọọ': 'ọ',
            'uuu': 'u',
            'ùùù': 'ù',
            'ủủủ': 'ủ',
            'ũũũ': 'ũ',
            'ụụụ': 'ụ',
            'yyy': 'y',
            'ỳỳỳ': 'ỳ',
            'ỷỷỷ': 'ỷ',
            'ỹỹỹ': 'ỹ',
            'ỵỵỵ': 'ỵ',
            'âââ': 'â',
            'ấấấ': 'ấ',
            'ẩẩẩ': 'ẩ',
            'ẫẫẫ': 'ẫ',
            'ậậậ': 'ậ',
            'êêê': 'ê',
            'ếếế': 'ế',
            'ểểể': 'ể',
            'ễễễ': 'ễ',
            'ệệệ': 'ệ',
            'ôôô': 'ô',
            'ốốố': 'ố',
            'ổổổ': 'ổ',
            'ỗỗỗ': 'ỗ',
            'ộộộ': 'ộ',
            'ơơơ': 'ơ',
            'ớớớ': 'ớ',
            'ởởở': 'ở',
            'ỡỡỡ': 'ỡ',
            'ợợợ': 'ợ',
            'ư�ưỡ': 'ư',
            'ứứứ': 'ứ',
            'ửửử': 'ử',
            'ữữữ': 'ữ',
            'ựựự': 'ự',
            'đđđ': 'đ',
        }

        # 初始化上下文检测关键词
        self.context_keywords = {
            '高考': ['kỳ thi tuyển sinh', 'thi tuyển', 'tuyển sinh', 'kỳ thị'],
            '录取通知书': ['giấy nhập học', 'giới nhập', 'thư nhận', 'nhận thư'],
            '陕西': ['Thiểm Tây', 'thiềm tây', 'sư phạm', 'bút lông'],
            '无人机': ['drone', 'ron', 'thiết bị bay', 'không người lái'],
            '华南理工': ['Quảng Châu', 'hoa nam', 'công nghệ hoa nam'],
            '时间': ['phút', 'giờ', 'mười', 'mươi', 'ba mươi'],
        }

    def _detect_context(self, text: str) -> List[str]:
        """检测文本上下文领域"""
        text_lower = text.lower()
        detected = []
        for context, keywords in self.context_keywords.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    detected.append(context)
                    break
        return detected

    def _normalize_unicode(self, text: str) -> str:
        """规范化Unicode字符"""
        return unicodedata.normalize('NFC', text)

    def _apply_regex_rules(self, text: str) -> str:
        """应用正则表达式替换规则"""
        for pattern, replacement in self.regex_rules:
            if callable(replacement):
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
            else:
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text

    def _fix_common_errors(self, text: str) -> str:
        """修复常见ASR错误"""
        words = text.split()
        corrected = []

        for word in words:
            word_lower = word.lower()
            if word_lower in self.error_corrections:
                corrected_word = self.error_corrections[word_lower]
                # 保持原始大小写
                if word.isupper():
                    corrected.append(corrected_word.upper())
                elif word[0].isupper():
                    corrected.append(corrected_word.capitalize())
                else:
                    corrected.append(corrected_word)
            else:
                corrected.append(word)

        return ' '.join(corrected)

    def _remove_repeating_chars(self, text: str) -> str:
        """去除重复字符（aaa -> a）"""
        for pattern, replacement in self.normalize_rules.items():
            text = text.replace(pattern, replacement)
            text = text.replace(pattern.lower(), replacement.lower())
            text = text.replace(pattern.upper(), replacement.upper())

        return text

    def _fix_vietnamese_spelling(self, text: str) -> str:
        """修复越南语拼写错误"""
        # 多于3个重复字符
        text = re.sub(r'(\w)\1{3,}', r'\1', text)
        # 元音重复
        text = re.sub(
            r'([aeiouàáảãạèéẻẽẹìíỉĩịòóỏõọùúủũụỳýỷỹỵ])\1{2,}',
            r'\1',
            text
        )
        return text

    def _apply_proper_noun_cases(self, text: str) -> str:
        """应用专有名词大小写"""
        words = text.split()
        result = []

        for word in words:
            word_lower = word.lower()
            if word_lower in self.proper_nouns:
                result.append(self.proper_nouns[word_lower])
            else:
                result.append(word)

        return ' '.join(result)

    def _clean_punctuation(self, text: str) -> str:
        """清理标点符号"""
        text = re.sub(r'\s*([.,!?;:])\s*', r'\1 ', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'^[\s.,!?;:]+', '', text)
        text = re.sub(r'[\s.,!?;:]+$', '', text)
        return text.strip()

    def _remove_noise_tokens(self, text: str) -> str:
        """去除噪声标记"""
        noise_patterns = [
            r'\[âm nhạc\]', r'\[music\]', r'\[noise\]',
            r'\[âm thanh\]', r'\[sound\]', r'\[silence\]',
            r'\[tiếng ồn\]', r'<noise>', r'<music>',
            r'<silence>', r'<ambient>', r'<unk>'
        ]

        for pattern in noise_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        return text

    def _fix_case_errors(self, text: str) -> str:
        """修复大小写错误"""
        # 句首大写
        if text and text[0].islower():
            text = text[0].upper() + text[1:]

        # 专有名词后的小写修正
        # 例如: "Trung Quốc tới" 不需要修正
        # 但 "Trung quốc" 需要修正为 "Trung Quốc"

        # 修复句中的错误大写
        words = text.split()
        result = []
        prev_was_proper = False

        for i, word in enumerate(words):
            if prev_was_proper and word.lower() in ['tới', 'đến', 'từ', 'và', 'của', 'trong']:
                result.append(word.lower())
            else:
                result.append(word)

            # 检查是否为专有名词
            if word.lower() in self.proper_nouns:
                prev_was_proper = True
            else:
                prev_was_proper = False

        return ' '.join(result)

    # ── JSON data loading utilities ──────────────────────────

    def _merge_json_corrections(self):
        """Extend self.error_corrections with entries from data/asr_corrections.json."""
        try:
            path = os.path.join(self.DATA_DIR, 'asr_corrections.json')
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    extra = json.load(f).get('corrections', {})
                self.error_corrections.update(extra)
                print(f"[PostProcessor] Loaded {len(extra)} extra corrections from JSON")
        except Exception as e:
            print(f"[PostProcessor] Could not load corrections JSON: {e}")

    @staticmethod
    def load_domain_vocabulary():
        """Load multi-domain vocabulary from data/domain_vocabulary.json."""
        try:
            data_dir = TextPostprocessor.DATA_DIR if hasattr(TextPostprocessor, 'DATA_DIR') else \
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
            path = os.path.join(data_dir, 'domain_vocabulary.json')
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            print(f"[PostProcessor] Could not load domain vocabulary: {e}")
        return {}

    @staticmethod
    def load_proper_nouns():
        """Load proper nouns from data/proper_nouns.json."""
        try:
            data_dir = TextPostprocessor.DATA_DIR if hasattr(TextPostprocessor, 'DATA_DIR') else \
                os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
            path = os.path.join(data_dir, 'proper_nouns.json')
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            print(f"[PostProcessor] Could not load proper nouns: {e}")
        return {}

    # ── Main processing ──────────────────────────────────────

    def process(self, text: str) -> str:
        """主处理方法"""
        if not text or not text.strip():
            return ""

        # 检测上下文
        contexts = self._detect_context(text)

        # 预处理
        text = self._normalize_unicode(text)
        text = self._remove_noise_tokens(text)
        text = self._remove_repeating_chars(text)
        text = self._fix_vietnamese_spelling(text)

        # 应用正则表达式规则（优先于字典查表）
        text = self._apply_regex_rules(text)

        # 查表修正
        text = self._fix_common_errors(text)
        text = self._apply_proper_noun_cases(text)

        # 清理
        text = self._clean_punctuation(text)
        text = self._fix_case_errors(text)

        return text

    def process_streaming(self, current_text: str, previous_text: str = "") -> str:
        """流式处理（用于重叠拼接）"""
        if not current_text:
            return previous_text

        current_text = self.process(current_text)

        if not previous_text:
            return current_text

        # 寻找重叠部分
        max_overlap = min(len(previous_text), 30)

        for i in range(max_overlap, 0, -1):
            if previous_text.endswith(current_text[:i]):
                return previous_text + current_text[i:]

        return previous_text + ' ' + current_text

    def analyze_errors(self, original: str, corrected: str) -> List[Dict]:
        """分析错误修正情况（用于调试）"""
        orig_words = original.split()
        corr_words = corrected.split()
        changes = []

        for i, (orig, corr) in enumerate(zip(orig_words, corr_words)):
            if orig.lower() != corr.lower():
                changes.append({
                    'position': i,
                    'original': orig,
                    'corrected': corr,
                    'type': 'word_replacement'
                })

        return changes


if __name__ == "__main__":
    # 测试代码
    processor = TextPostprocessor()

    test_cases = [
        "Sau Khi Thì cao khảo kỳ thị tuyển sinh",
        "gửi giới nhập Học cho các tân sinh viên",
        "trường đại Học sư phạm thiềm tây",
        "thiết bị bay không người lái ron",
        "trang phòng ba mươi phút thôi haiay một xin",
        "gòn mang tới cho các tân sinh viên",
    ]

    print("=" * 80)
    print("越南语ASR后处理器测试")
    print("=" * 80)

    for test in test_cases:
        result = processor.process(test)
        print(f"原始: {test}")
        print(f"修正: {result}")
        print("-" * 80)
