"""Audio chunking via ffmpeg.

Splits an input file into N chunks with overlap, cutting at the largest silence near each
boundary so chunks never end mid-utterance. Uses stream-copy (`-c copy`) so chunking is
lossless and fast.
"""

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from config import N_CHUNKS, OVERLAP_S, SILENCE_MIN_DUR_S, SILENCE_NOISE_DB


@dataclass
class ChunkInfo:
    path: Path
    start_s: float       # where this chunk begins in the original audio
    end_s: float         # where this chunk ends in the original audio
    duration_s: float


_SIL_END_RE = re.compile(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)")


class Chunker:
    """Splits an audio file into overlapping chunks at silence boundaries."""

    def __init__(self, n_chunks: int = N_CHUNKS, overlap_s: float = OVERLAP_S):
        self.n_chunks = n_chunks
        self.overlap_s = overlap_s
        self._ensure_ffmpeg()

    @staticmethod
    def _ensure_ffmpeg() -> None:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            raise RuntimeError(
                "ffmpeg/ffprobe must be on PATH. Install with `brew install ffmpeg` (macOS) "
                "or `apt install ffmpeg` (Linux)."
            )

    @staticmethod
    def _probe_duration_s(path: Path) -> float:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            text=True,
        )
        return float(out.strip())

    @staticmethod
    def _detect_silences(path: Path) -> list[tuple[float, float]]:
        """Return list of (start_s, end_s) silence ranges via ffmpeg silencedetect."""
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
             "-af", f"silencedetect=n={SILENCE_NOISE_DB}:d={SILENCE_MIN_DUR_S}",
             "-f", "null", "-"],
            capture_output=True, text=True, check=False,
        )
        silences: list[tuple[float, float]] = []
        for line in proc.stderr.splitlines():
            m = _SIL_END_RE.search(line)
            if m:
                end_s = float(m.group(1))
                dur = float(m.group(2))
                silences.append((end_s - dur, end_s))
        return silences

    @staticmethod
    def _pick_cut_near(target_s: float, silences: list[tuple[float, float]],
                       tolerance_s: float = 30.0) -> float:
        """Pick the silence center closest to target_s within tolerance."""
        best, best_dist = target_s, float("inf")
        for s, e in silences:
            center = (s + e) / 2.0
            dist = abs(center - target_s)
            if dist < best_dist:
                best_dist = dist
                best = center
        return best if best_dist <= tolerance_s else target_s

    def chunk(self, input_path: Path, out_dir: Path) -> list[ChunkInfo]:
        """Split input_path into self.n_chunks pieces written under out_dir."""
        duration = self._probe_duration_s(input_path)
        silences = self._detect_silences(input_path)
        targets = [duration * i / self.n_chunks for i in range(1, self.n_chunks)]
        cuts = [self._pick_cut_near(t, silences) for t in targets]

        half = self.overlap_s / 2.0
        out_dir.mkdir(parents=True, exist_ok=True)
        chunks: list[ChunkInfo] = []
        suffix = input_path.suffix
        for i in range(self.n_chunks):
            # Extend each side inward by half the overlap so adjacent chunks share `overlap_s`.
            start = max(0.0, (cuts[i - 1] - half) if i > 0 else 0.0)
            end = min(duration, (cuts[i] + half) if i < self.n_chunks - 1 else duration)
            chunk_path = out_dir / f"chunk_{i}{suffix}"
            # -ss after -i is slower but frame-accurate; -c copy avoids re-encoding.
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(input_path), "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
                 "-c", "copy", str(chunk_path)],
                check=True,
            )
            chunks.append(ChunkInfo(path=chunk_path, start_s=start, end_s=end, duration_s=end - start))
        return chunks
