import threading
import numpy as np
from collections import deque


class RingBuffer:
    """Lock-free single-producer single-consumer ring buffer for real-time audio."""

    def __init__(self, capacity_samples: int, dtype=np.float32):
        self._buf = np.zeros(capacity_samples, dtype=dtype)
        self._capacity = capacity_samples
        self._write_idx = 0
        self._read_idx = 0
        self._available = 0
        self._lock = threading.Lock()

    def write(self, data: np.ndarray) -> int:
        n = len(data)
        if n > self._capacity:
            data = data[-self._capacity:]
            n = self._capacity

        with self._lock:
            remaining = self._capacity - self._available
            if n > remaining:
                self._read_idx = (self._read_idx + n - remaining) % self._capacity
                self._available = self._capacity
            end = self._write_idx + n
            if end <= self._capacity:
                self._buf[self._write_idx:end] = data
            else:
                first = self._capacity - self._write_idx
                self._buf[self._write_idx:] = data[:first]
                self._buf[:end - self._capacity] = data[first:]
            self._write_idx = end % self._capacity
            self._available = min(self._capacity, self._available + n)
        return n

    def read(self, n: int) -> np.ndarray:
        with self._lock:
            n = min(n, self._available)
            if n == 0:
                return np.zeros(0, dtype=self._buf.dtype)
            end = self._read_idx + n
            if end <= self._capacity:
                out = self._buf[self._read_idx:end].copy()
            else:
                out = np.concatenate([
                    self._buf[self._read_idx:],
                    self._buf[:end - self._capacity]
                ])
            self._read_idx = end % self._capacity
            self._available -= n
        return out

    def peek(self, n: int) -> np.ndarray:
        with self._lock:
            n = min(n, self._available)
            if n == 0:
                return np.zeros(0, dtype=self._buf.dtype)
            end = self._read_idx + n
            if end <= self._capacity:
                return self._buf[self._read_idx:end].copy()
            return np.concatenate([
                self._buf[self._read_idx:],
                self._buf[:end - self._capacity]
            ])

    @property
    def available(self) -> int:
        return self._available

    @property
    def capacity(self) -> int:
        return self._capacity

    def clear(self):
        with self._lock:
            self._write_idx = 0
            self._read_idx = 0
            self._available = 0


class AudioRingBuffer:
    """Pre-sized ring buffer for int16 audio with sample-rate-aware sizing."""

    def __init__(self, max_duration_sec: float = 30.0, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.max_duration = max_duration_sec
        capacity = int(sample_rate * max_duration_sec)
        self._ring = RingBuffer(capacity, dtype=np.float32)
        self._int16_buf = deque(maxlen=capacity)

    def write_int16(self, data: np.ndarray):
        float_data = data.astype(np.float32) / 32768.0
        self._ring.write(float_data)
        self._int16_buf.extend(data)

    def read_float(self, n: int) -> np.ndarray:
        return self._ring.read(n)

    def read_int16(self, n: int) -> np.ndarray:
        items = []
        remaining = n
        while remaining > 0 and self._int16_buf:
            items.append(self._int16_buf.popleft())
            remaining -= 1
        return np.array(items, dtype=np.int16) if items else np.zeros(0, dtype=np.int16)

    @property
    def available_samples(self) -> int:
        return self._ring.available

    @property
    def available_duration(self) -> float:
        return self._ring.available / self.sample_rate

    def clear(self):
        self._ring.clear()
        self._int16_buf.clear()
