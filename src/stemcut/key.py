"""numpy-only musical key detection (Krumhansl-Kessler profiles) + Camelot notation.

Ported from StemKit's key.py. Good enough to tag a track for harmonic mixing;
modulating or atonal material will get *a* key, so treat it as a hint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_SECONDS = 240
FRAME = 8192
HOP = 4096
MIN_HZ = 55.0
MAX_HZ = 2000.0

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class, C = 0
    mode: str  # "major" | "minor"
    score: float  # correlation with the winning profile (-1..1)

    @property
    def name(self) -> str:
        names = MAJOR_NAMES if self.mode == "major" else MINOR_NAMES
        return f"{names[self.tonic]} {self.mode}"

    @property
    def short(self) -> str:
        if self.mode == "major":
            return MAJOR_NAMES[self.tonic]
        return f"{MINOR_NAMES[self.tonic]}m"

    @property
    def camelot(self) -> str:
        return camelot(self.tonic, self.mode)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "short": self.short,
            "camelot": self.camelot,
            "tonic": self.tonic,
            "mode": self.mode,
            "score": round(self.score, 3),
        }


def camelot(tonic: int, mode: str) -> str:
    """Camelot wheel code: C major = 8B, A minor = 8A; one step = a fifth."""
    if mode == "minor":
        tonic = (tonic + 3) % 12  # relative major shares the number
    number = ((tonic * 7) % 12 + 7) % 12 + 1
    return f"{number}{'A' if mode == 'minor' else 'B'}"


def chroma(mono: np.ndarray, sr: int) -> np.ndarray:
    mono = np.asarray(mono, dtype=np.float32)[: int(MAX_SECONDS * sr)]
    if mono.size < FRAME:
        mono = np.pad(mono, (0, FRAME - mono.size))
    window = np.hanning(FRAME).astype(np.float32)
    freqs = np.fft.rfftfreq(FRAME, 1.0 / sr)
    bins = np.nonzero((freqs >= MIN_HZ) & (freqs <= MAX_HZ))[0]
    pcs = (np.round(12 * np.log2(freqs[bins] / 440.0)).astype(int) + 9) % 12  # A = 9
    starts = range(0, mono.size - FRAME + 1, HOP)
    vec = np.zeros(12)
    # batches of frames keep memory flat while still vectorizing the FFTs
    batch = 64
    starts = list(starts)
    for i in range(0, len(starts), batch):
        frames = np.stack([mono[s : s + FRAME] for s in starts[i : i + batch]]) * window
        mag = np.abs(np.fft.rfft(frames, axis=1))[:, bins]
        vec += np.bincount(pcs, weights=np.log1p(mag).sum(axis=0), minlength=12)
    return vec


def detect_key(audio: np.ndarray, sr: int) -> Key | None:
    """`audio` is (channels, n) or (n,). Returns None for silence / no tonal content."""
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    vec = chroma(mono, sr)
    if float(vec.sum()) < 1e-6:
        return None
    best: Key | None = None
    for mode, profile in (("major", MAJOR), ("minor", MINOR)):
        for tonic in range(12):
            r = np.corrcoef(vec, np.roll(profile, tonic))[0, 1]
            r = 0.0 if np.isnan(r) else float(r)
            if best is None or r > best.score:
                best = Key(tonic, mode, r)
    return best
