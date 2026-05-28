"""Tiny stderr progress logger used by main.py.

Each line is prefixed with [<basename>] and an elapsed-time stamp so output from multiple
concurrent inputs stays readable.
"""

import sys
import threading
import time


class ProgressLogger:
    """Thread/coroutine-safe stderr logger with per-input prefix and elapsed timestamps."""

    _t0 = time.perf_counter()
    _lock = threading.Lock()

    def __init__(self, label: str):
        self.label = label

    def log(self, message: str) -> None:
        elapsed = time.perf_counter() - self._t0
        line = f"[{elapsed:6.2f}s][{self.label}] {message}\n"
        # Lock so interleaved writes from concurrent coroutines don't garble lines.
        with self._lock:
            sys.stderr.write(line)
            sys.stderr.flush()
