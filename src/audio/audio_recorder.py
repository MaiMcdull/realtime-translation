import numpy as np
import threading
import queue
import time

try:
    import pyaudiowpatch as pyaudio
    print("[DEBUG Audio] 使用 pyaudiowpatch 库")
    HAS_PYAUDIOWPATCH = True
except ImportError:
    import pyaudio
    print("[DEBUG Audio] 使用标准 pyaudio 库")
    HAS_PYAUDIOWPATCH = False

try:
    from scipy.signal import resample_poly
    print("[DEBUG Audio] 使用 scipy.signal.resample_poly 进行采样率转换")
    HAS_SCIPY = True
except ImportError:
    try:
        import resampy
        print("[DEBUG Audio] 使用 resampy 进行采样率转换")
        HAS_RESAMPY = True
    except ImportError:
        print("[DEBUG Audio] 采样率转换库不可用")
        HAS_SCIPY = False
        HAS_RESAMPY = False


class AudioRecorder:
    TARGET_SAMPLE_RATE = 16000
    TARGET_CHANNELS = 1
    TARGET_DTYPE = np.float32

    def __init__(self):
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.is_recording = False
        self.is_paused = False
        self.audio_queue = queue.Queue(maxsize=100)
        self.lock = threading.Lock()
        self.selected_device_index = None
        self.actual_device_name = ""
        self.using_loopback = False

        self.native_sample_rate = 48000
        self.native_channels = 2
        self.native_format = pyaudio.paInt16
        
        self._resample_buffer = np.array([], dtype=np.float32)
        self._resample_lock = threading.Lock()

    def get_audio_format(self, format_name):
        if format_name == "float32":
            return pyaudio.paFloat32
        elif format_name == "int24":
            return pyaudio.paInt24
        elif format_name == "int32":
            return pyaudio.paInt32
        return pyaudio.paInt16

    def is_loopback_device(self, device_name):
        loopback_keywords = [
            "Stereo Mix",
            "立体声混音",
            "Loopback",
            "回环",
            "内录",
            "混音器",
            "Virtual Audio",
            "Cable Input",
            "Voicemeeter",
            "Soundflower",
            "BlackHole"
        ]
        name_lower = device_name.lower()
        for keyword in loopback_keywords:
            if keyword.lower() in name_lower:
                return True
        return False

    def get_default_loopback_device(self):
        try:
            wasapi_info = self.audio.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = self.audio.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            print(f"[DEBUG Audio] 默认扬声器: {default_speakers['name']}")
            
            for loopback in self.audio.get_loopback_device_info_generator():
                if default_speakers["name"] in loopback["name"]:
                    print(f"[DEBUG Audio] 通过 pyaudiowpatch 找到回环设备: {loopback['name']} (index: {loopback['index']})")
                    print(f"[DEBUG Audio] 回环设备原生参数: rate={loopback['defaultSampleRate']}, channels={loopback['maxInputChannels']}")
                    return loopback["index"], loopback["defaultSampleRate"], loopback["maxInputChannels"]
        except (AttributeError, KeyError) as e:
            print(f"[DEBUG Audio] pyaudiowpatch 回环检测失败: {e}")

        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0 and self.is_loopback_device(info["name"]):
                print(f"[DEBUG Audio] 通过名称匹配找到回环设备: {info['name']} (index: {i})")
                return i, info["defaultSampleRate"], info["maxInputChannels"]
        
        return None, None, None

    def _resample_audio(self, audio_data, in_rate, in_channels):
        if in_rate == self.TARGET_SAMPLE_RATE and in_channels == self.TARGET_CHANNELS:
            return audio_data.astype(self.TARGET_DTYPE) / 32768.0

        audio_float = audio_data.astype(np.float32) / 32768.0

        if in_channels > 1:
            audio_float = audio_float.reshape(-1, in_channels).mean(axis=1)

        if in_rate != self.TARGET_SAMPLE_RATE:
            if HAS_SCIPY:
                gcd_val = np.gcd(int(in_rate), self.TARGET_SAMPLE_RATE)
                up = self.TARGET_SAMPLE_RATE // gcd_val
                down = int(in_rate) // gcd_val
                audio_float = resample_poly(audio_float, up, down)
            elif HAS_RESAMPY:
                audio_float = resampy.resample(audio_float, in_rate, self.TARGET_SAMPLE_RATE)
            else:
                ratio = self.TARGET_SAMPLE_RATE / in_rate
                audio_float = np.interp(
                    np.linspace(0, len(audio_float)-1, int(len(audio_float)*ratio)),
                    np.arange(len(audio_float)),
                    audio_float
                )

        return audio_float.astype(self.TARGET_DTYPE)

    def callback(self, in_data, frame_count, time_info, status):
        if status != pyaudio.paNoError:
            print(f"[DEBUG Audio] 回调状态错误: {status}")
        
        if self.is_recording and not self.is_paused:
            try:
                audio_data = np.frombuffer(in_data, dtype=np.int16)
                
                resampled_data = self._resample_audio(
                    audio_data,
                    self.native_sample_rate,
                    self.native_channels
                )

                with self._resample_lock:
                    self._resample_buffer = np.append(self._resample_buffer, resampled_data)
                    
                    while len(self._resample_buffer) >= 512:
                        chunk = self._resample_buffer[:512]
                        self._resample_buffer = self._resample_buffer[512:]
                        
                        if not self.audio_queue.full():
                            self.audio_queue.put(chunk, block=False)
                        else:
                            try:
                                self.audio_queue.get_nowait()
                                self.audio_queue.put(chunk, block=False)
                            except queue.Empty:
                                pass

            except Exception as e:
                print(f"[DEBUG Audio] 回调处理失败: {e}")
        
        return (None, pyaudio.paContinue)

    def validate_device(self, device_index):
        try:
            if device_index is None:
                return False, "设备索引为空"
            
            if device_index < 0 or device_index >= self.audio.get_device_count():
                return False, f"设备索引 {device_index} 超出范围"
            
            info = self.audio.get_device_info_by_index(device_index)
            if info["maxInputChannels"] == 0:
                return False, f"设备 {info['name']} 没有输入通道"
            
            return True, info["name"]
        except Exception as e:
            return False, f"设备验证失败: {e}"

    def start_recording(self, use_loopback=False):
        with self.lock:
            if not self.is_recording:
                device_index = self.selected_device_index
                self.using_loopback = use_loopback

                if use_loopback:
                    loopback_idx, native_rate, native_channels = self.get_default_loopback_device()
                    
                    if loopback_idx is not None:
                        device_index = loopback_idx
                        self.native_sample_rate = int(native_rate) if native_rate else 48000
                        self.native_channels = int(native_channels) if native_channels else 2
                        print(f"[DEBUG Audio] 使用回环设备: index={device_index}, rate={self.native_sample_rate}, channels={self.native_channels}")
                    else:
                        print("[DEBUG Audio] 未找到回环设备，将使用麦克风")
                        use_loopback = False

                if device_index is None:
                    print("[DEBUG Audio] 未指定设备，使用默认输入设备")
                    device_index = self.audio.get_default_input_device_info()["index"]

                valid, msg = self.validate_device(device_index)
                if not valid:
                    raise Exception(f"设备无效: {msg}")

                device_info = self.audio.get_device_info_by_index(device_index)
                self.actual_device_name = device_info["name"]
                print(f"[DEBUG Audio] 使用设备: {self.actual_device_name} (index: {device_index})")

                self.native_sample_rate = int(device_info.get("defaultSampleRate", 48000))
                self.native_channels = int(device_info.get("maxInputChannels", 2))

                configs_to_try = [
                    (self.native_channels, self.native_sample_rate),
                    (2, 48000),
                    (2, 44100),
                    (1, 48000),
                    (1, 44100),
                    (1, 16000),
                ]

                success = False
                for ch, rate in configs_to_try:
                    try:
                        print(f"[DEBUG Audio] 尝试配置: channels={ch}, rate={rate}")
                        self.stream = self.audio.open(
                            format=pyaudio.paInt16,
                            channels=ch,
                            rate=rate,
                            input=True,
                            input_device_index=device_index,
                            frames_per_buffer=512,
                            stream_callback=self.callback
                        )
                        self.native_sample_rate = rate
                        self.native_channels = ch
                        print(f"[DEBUG Audio] 配置成功: channels={ch}, rate={rate}")
                        success = True
                        break
                    except Exception as e:
                        print(f"[DEBUG Audio] 配置失败: {e}")
                        continue

                if not success:
                    raise Exception(f"无法打开音频设备 '{self.actual_device_name}'，所有配置都失败")

                self.is_recording = True
                self.is_paused = False
                self.stream.start_stream()
                print(f"[DEBUG Audio] 录音成功启动")

    def pause_recording(self):
        with self.lock:
            self.is_paused = True

    def resume_recording(self):
        with self.lock:
            self.is_paused = False

    def stop_recording(self):
        with self.lock:
            self.is_recording = False
            self.is_paused = False
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
                self.stream = None

    def read_audio(self):
        audio_chunks = []
        max_chunks = 10
        
        for _ in range(max_chunks):
            try:
                chunk = self.audio_queue.get(block=False)
                audio_chunks.append(chunk)
            except queue.Empty:
                break

        if audio_chunks:
            return np.concatenate(audio_chunks)
        return None

    def close(self):
        self.stop_recording()
        self.audio.terminate()

    def get_devices(self):
        devices = []
        default_loopback, _, _ = self.get_default_loopback_device()

        try:
            wasapi_info = self.audio.get_host_api_info_by_type(pyaudio.paWASAPI)
            for loopback in self.audio.get_loopback_device_info_generator():
                devices.append({
                    "index": loopback["index"],
                    "name": loopback["name"],
                    "maxInputChannels": loopback["maxInputChannels"],
                    "isLoopback": True,
                    "isDefaultLoopback": (loopback["index"] == default_loopback),
                    "defaultSampleRate": loopback["defaultSampleRate"]
                })
        except (AttributeError, KeyError):
            pass

        for i in range(self.audio.get_device_count()):
            info = self.audio.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                exists = any(d["index"] == i for d in devices)
                if not exists:
                    is_loopback = self.is_loopback_device(info["name"])
                    devices.append({
                        "index": i,
                        "name": info["name"],
                        "maxInputChannels": info["maxInputChannels"],
                        "isLoopback": is_loopback,
                        "isDefaultLoopback": (i == default_loopback),
                        "defaultSampleRate": info["defaultSampleRate"]
                    })

        return devices

    def set_device(self, device_index):
        self.selected_device_index = device_index

    def is_paused_status(self):
        return self.is_paused