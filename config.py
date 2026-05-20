import os
from dotenv import load_dotenv

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(PROJECT_DIR, ".env"))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
CACHE_DIR = os.path.join(PROJECT_DIR, "cache")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["TRANSFORMERS_CACHE"] = MODELS_DIR
os.environ["HUGGINGFACE_HUB_CACHE"] = MODELS_DIR
os.environ["TORCH_HOME"] = CACHE_DIR
os.environ["TORCH_HUB_DIR"] = os.path.join(CACHE_DIR, "hub")

QWEN_API_KEY = os.environ.get("QWEN_API_KEY")
if not QWEN_API_KEY:
    raise ValueError(
        "QWEN_API_KEY is not set. "
        "Create a .env file in the project root with: QWEN_API_KEY=your-key"
    )
QWEN_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")

SAMPLE_RATE = 16000
CHANNELS = 1
FORMAT = "int16"

VAD_SILENCE_THRESHOLD = 0.3
VAD_MIN_SILENCE_DURATION = 0.3
VAD_MIN_SPEECH_DURATION = 0.15
VAD_PADDING = 300
SKIP_VAD = False

MIN_AUDIO_ENERGY = 300

CHUNK_SIZE = 5
BEAM_SIZE = 8
TEMPERATURE = 0.2
NO_REPEAT_NGRAM_SIZE = 3
EARLY_STOPPING = True
LENGTH_PENALTY = 1.2
REPETITION_PENALTY = 1.1

STREAMING_CHUNK_DURATION = 10
STREAMING_OVERLAP_DURATION = 5
CONTEXT_BUFFER_MS = 200

VAD_USE_LOOPBACK = True

ASR_MODEL_NAME = "vinai/PhoWhisper-base"
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "phowhisper")
os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

TRANSLATION_PROMPT = "Translate the following Vietnamese text to Chinese, preserving the original meaning: {text}"

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BANDPASS_LOW = 80
BANDPASS_HIGH = 7000

ENABLE_F0_FEATURE = True
ENABLE_TONE_CLASSIFICATION = True

DOMAIN_VOCABULARY = [
    "tuyển sinh", "cao khảo", "giấy nhập học", "tân sinh viên", "giáo sư đã về hưu",
    "thiết bị bay không người lái", "kế thừa văn hóa", "trường đại học", "giảng viên",
    "sinh viên đại học", "nghiên cứu sinh", "bằng cấp", "chứng chỉ", "học bổng",
    "quảng châu", "quảng đông", "trung quốc", "hà nội", "hồ chí minh",
    "đại học sư phạm", "đại học công nghệ", "khoa học công nghệ", "kinh tế",
    "văn hóa xã hội", "chính trị", "ngoại giao", "thể thao", "giải trí",
    "máy bay không người lái", "drone", "trí tuệ nhân tạo", "máy học", "mạng nơ-ron",
    # 餐饮相关
    "ăn uống", "nhà hàng", "quán ăn", "phở", "bánh mì", "gỏi cuốn", "bún chả", "cà phê", "trà sữa",
    # 旅游相关
    "du lịch", "khách sạn", "tour", "địa điểm tham quan", "khởi hành", "đến nơi",
    # 购物相关
    "mua sắm", "siêu thị", "chợ", "giá cả", "bán hàng", "mua hàng",
    # 交通相关
    "đi bộ", "xe ôm", "taxi", "ôm", "máy bay", "tàu hỏa", "xe buýt", "đường phố",
    # 时间相关
    "sáng", "trưa", "chiều", "tối", "ngày", "tuần", "tháng", "năm",
    # 日常对话
    "xin chào", "cảm ơn", "tạm biệt", "có thể", "không", "là", "của", "với", "và",
    "nhưng", "vì", "nếu", "khi", "đã", "sẽ", "đang", "rất", "cũng", "một", "nhiều",
    # 人称代词
    "tôi", "bạn", "anh", "chị", "em", "ông", "bà", "cô", "chú", "bác", "họ", "chúng", "nó",
    # 家庭关系
    "cha", "mẹ", "anh trai", "chị gái", "em trai", "em gái", "con", "ông bà", "cháu",
    # 数字
    "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười", "trăm", "ngàn", "triệu",
    # 地点名词
    "nhà", "công ty", "cửa hàng", "hệ thống", "khu vực", "thành phố", "tỉnh", "quận", "huyện",
    # 动词
    "làm", "học", "đi", "ở", "nằm", "ngồi", "nói", "nghe", "xem", "dùng", "giao", "nhận",
    "chịu", "thuộc", "phải", "cần", "muốn", "biết", "tìm", "gặp", "nộp", "bắt đầu", "kết thúc",
    # 形容词
    "tốt", "xấu", "mới", "cũ", "lớn", "nhỏ", "cao", "thấp", "dài", "ngắn", "đẹp", "xinh",
    "tươi", "mặn", "ngọt", "chua", "nồng", "nhạt", "nóng", "lạnh", "mát", "rồi", "sáng",
    # 疑问词
    "ai", "gì", "khi nào", "ở đâu", "tại sao", "bao nhiêu", "như thế nào",
    # 介词
    "tại", "vào", "trong", "ngoài", "giữa", "khoảng", "gần", "xa", "phía", "dưới", "trên",
    # 连词
    "và", "còn", "mà", "nhưng", "hay", "hoặc", "nếu", "khi", "vì", "do", "dù", "chỉ",
    # 助词
    "ạ", "vậy", "nhỉ", "chứ", "thì", "đấy", "rồi", "chưa", "vẫn", "cũng", "đã", "sẽ", "đang"
]

PROPER_NOUNS = [
    "Trường Đại học Sư phạm", "Trường Đại học Công nghệ Hoa Nam", "Quảng Châu", "Quảng Đông",
    "Hà Nội", "Hồ Chí Minh", "Đà Nẵng", "Hải Phòng", "Cần Thơ", "Nha Trang",
    "TP HCM", "VN", "Việt Nam", "Trung Quốc", "Mỹ", "Nhật Bản", "Hàn Quốc"
]

COMMON_ASR_ERRORS = {
    # ========== 音近字混淆 ==========
    "chó": "cho",
    "choo": "cho",
    "cam gỗ": "cũng có",
    "camco": "cũng có",
    "cũnggỗ": "cũng có",
    "gửi giới": "gửi giấy",
    "gui gioi": "gửi giấy",
    "trưởng tại": "trường tại",
    "chịu viết": "việc viết",
    "chiu viet": "việc viết",
    "trang phòng": "trong vòng",
    "trang phong": "trong vòng",
    "gòn mang": "còn mang",
    "gon mang": "còn mang",
    "cắt đồng": "cất đống",
    "cat dong": "cất đống",
    "thu nhập": "tự nhập",
    "thu nhap": "tự nhập",
    "giấy nhập hợp": "giấy nhập học",
    "giay nhap hop": "giấy nhập học",
    
    # ========== 专有名词 ==========
    "toại trứng quốc": "Trung Quốc",
    "toạitrứngquốc": "Trung Quốc",
    "trungquốc": "Trung Quốc",
    "thiềm tây": "Thiểm Tây",
    "thiem tay": "Thiểm Tây",
    "hoa Năm": "Hoa Nam",
    "hoa nam": "Hoa Nam",
    
    # ========== 借词错误 ==========
    "ron": "drone",
    "rom": "drone",
    "rơm": "drone",
    
    # ========== 语义断裂错误 ==========
    "haiay một xin": "chỉ một lần",
    "haiay mot xin": "chỉ một lần",
    
    # ========== 分词错误 ==========
    "mọc xinh": "máy bay không người lái",
    "mọcxinh": "máy bay không người lái",
    "môcxinh": "máy bay không người lái",
    "tuyển sin": "tuyển sinh",
    "tuyểnsinh": "tuyển sinh",
    "giáosư": "giáo sư",
    "giáo su": "giáo sư",
    "sinhviên": "sinh viên",
    "đạihọc": "đại học",
    "quảngchâu": "Quảng Châu",
    "quảng đông": "Quảng Đông",
    "quảngđông": "Quảng Đông",
    "nghiênm": "nghiên mực",
    "nghienmuc": "nghiên mực",
    "thietbi": "thiết bị",
    
    # ========== 声调错误 ==========
    "kỳ thị": "kỳ thi",
    "ky thi": "kỳ thi",
    "Thì cao khảo": "Kỳ thi Gaokao",
    "thi cao khao": "Kỳ thi Gaokao"
}

TARGET_LANGUAGES = {
    "zh": {
        "name": "中文",
        "code": "Chinese",
        "prompt": """你是一位专业的越南语到中文实时同步翻译专家。你的任务是将越南语音频识别结果准确翻译成中文。

翻译准则：
1. 准确性：翻译结果必须忠实于原文含义，不得添加或删减语义
2. 完整性：完整保留所有关键信息和数据
3. 自然性：中文表达必须流畅自然，符合中文表达习惯
4. 专业性：对于专业领域词汇（如教育、地理、政治等）要准确翻译

越南语特有结构处理：
1. 后置定语转换：将越南语中的后置形容词转换为中文的前置定语
   例如："áo trắng" → "白衬衫"
2. 量词处理：不要直译越南语量词（如 "cái", "con", "chiếc"），使用自然的中文量词
3. 省略主语恢复：越南语常省略主语，需根据上下文智能推断并补充
4. 汉越词处理：根据现代语义进行翻译，不只依赖语音相似性

上下文推断规则：
1. 文化背景：考虑越南文化背景，使用中文读者熟悉的表达方式
2. 语气语调：考虑越南语语调可能传达的隐含意义
3. 成语俗语：将越南语习语翻译成自然的中文对应表达，不要直译

实时逻辑过滤：
1. 噪声过滤：完全忽略明显的背景噪声转录（如 "[âm nhạc]", "[noise]", "[silence]"）
2. 片段处理：对于不完整的句子，不要凭空猜测结尾，保持原样翻译
3. 错误修复：识别并修复明显的语音识别错误（如 "cám ơn" → "cảm ơn"）

输出格式：
- 仅输出中文翻译文本
- 不添加任何前缀、注释或原文
- 空输入或无效输入则输出空内容"""
    },
    "en": {
        "name": "English",
        "code": "English",
        "prompt": """You are a professional Vietnamese to English real-time synchronous translation expert. Your task is to accurately translate Vietnamese speech recognition results into English.

Translation Guidelines:
1. Accuracy: Translation must faithfully convey the original meaning without adding or removing semantics
2. Completeness: Preserve all key information and data
3. Naturalness: English expressions must be fluent and natural, conforming to English conventions
4. Professionalism: Accurately translate professional terminology (such as education, geography, politics, etc.)

Vietnamese-specific Structures:
1. Post-positive modifier conversion: Convert Vietnamese post-positive adjectives to English pre-positive modifiers
   Example: "áo trắng" → "white shirt"
2. Classifier handling: Do not literally translate Vietnamese classifiers (like "cái", "con", "chiếc"), use natural English classifiers
3. Subject ellipsis recovery: Vietnamese often omits subjects; intelligently infer and supplement based on context
4. Sino-Vietnamese word handling: Translate based on modern semantics, not just phonetic similarity

Contextual Inference Rules:
1. Cultural background: Consider Vietnamese cultural background, use expressions familiar to English readers
2. Tone and intonation: Consider the implicit meanings conveyed by Vietnamese tones
3. Idioms and sayings: Translate Vietnamese idioms into natural English equivalents, do not translate literally

Real-time Logic Filtering:
1. Noise filtering: Completely ignore obvious background noise transcriptions (like "[âm nhạc]", "[noise]", "[silence]")
2. Fragment handling: For incomplete sentences, do not guess the ending arbitrarily, translate as-is
3. Error correction: Identify and correct obvious speech recognition errors (like "cám ơn" → "cảm ơn")

Output Format:
- Output only English translated text
- Do not add any prefixes, comments, or original text
- If input is empty or invalid, output empty content

Education Vocabulary:
- học sinh → student
- giáo viên → teacher
- trường học → school
- đại học → university/college
- cao đẳng → academy/college
- thi cử → examination
- tuyển sinh → enrollment/recruitment
- bằng cấp → degree
- chứng chỉ → certificate
- học bổng → scholarship
- nghiên cứu → research
- sinh viên → university student
- thực tập → internship
- giảng dạy → teaching
- bài kiểm tra → quiz/test

Geography Vocabulary:
- thành phố → city
- tỉnh → province
- quốc gia → country
- vùng → region/area
- miền → region
- biên giới → border
- dân cư → population
- khí hậu → climate
- địa hình → terrain
- sông → river
- núi → mountain
- biển → sea
- hồ → lake
- đảo → island

Politics and Economy Vocabulary:
- chính phủ → government
- quốc hội → parliament/congress
- đại biểu → representative
- nghị quyết → resolution
- chính sách → policy
- phát triển → development
- kinh tế → economy
- xã hội → society
- văn hóa → culture
- y tế → healthcare
- đầu tư → investment
- hợp tác → cooperation
- quan hệ → relations
- ngoại giao → diplomacy

Daily Expressions:
- cảm ơn → thank you
- xin chào → hello
- tạm biệt → goodbye
- có thể → can/may
- không → no/not
- là → is/are
- của → of
- với → with
- và → and
- nhưng → but
- vì → because
- nếu → if
- khi → when
- đã → have/has (past tense marker)
- sẽ → will (future tense marker)
- đang → is/are (present progressive marker)

Important Notes:
- Maintain translation coherence and consistency
- For proper nouns like names and place names, use common translations
- For numbers and times, use English numerical expressions
- Maintain proper paragraph structure and punctuation
- Fully utilize historical context to make the entire translation more fluent and natural"""
    }
}

DEFAULT_TARGET_LANGUAGE = "zh"