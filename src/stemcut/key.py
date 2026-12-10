"""numpy-only musical key detection + Camelot notation.

1. Log-frequency spectrogram: mean FFT magnitude per 1/3-semitone band, E1 to G7.
   Linear amplitude: a log here lifts harmonics and noise to the level of the notes.
2. Tuning: the offset of the spectral peaks from A440 (a record 40 cents sharp still
   reads in its key), then one value per semitone.
3. Whitening: what stands above the local average over an octave, divided by the
   square root of its spread, so broadband drums and noise drop out.
4. Note salience by NNLS: each frame is explained as a sum of notes with decaying
   harmonics (0.9^(h-1)). The 3rd harmonic of a C is a G; read as a note it pulls the
   key a fifth up, as the plain chroma this replaces did on 18% of GTZAN.
5. Key: correlation of the summed chroma with the average of the Krumhansl-Kessler and
   Temperley profiles (each alone leans a fifth up or a fifth down, respectively).

On GTZAN (837 clips with a key annotation) this names the exact key 56% of the time,
MIREX score 0.64 (scripts/key_benchmark.py). Modulating or atonal music still gets
*a* key, so treat it as a hint.

A relative major and minor (E minor, G major) share their notes, and only the
weight of each note tells them apart. Each result carries its relative key, the
correlation with it and the margin between the two: under CLOSE_MARGIN (11% of
GTZAN) the reading is right 38% of the time and the relative 23%, against 59% and
3% above it (GiantSteps: 10% of the tracks, 35% and 15%, against 55% and 6%).
The bass's tonic (the lowest notes of the mix) did not help: settling close calls
by it lost 1.2 points on GiantSteps, and a bonus for it (+1.2 on half of GTZAN and
+1.0 on GiantSteps, -0.7 on the other half of GTZAN) left the relative mix-ups
where they were.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

VERSION = 3  # recorded in stemcut.json: a key from an older detector is read again
MAX_SECONDS = 240
WINDOW_S = 0.37  # FFT window: 16384 samples at 44.1 kHz, semitones apart down to ~A1
MIDI_LO, MIDI_HI = 28, 103  # E1 .. G7
N_NOTES = MIDI_HI - MIDI_LO + 1
BINS_PER_SEMITONE = 3
WHITEN_OCTAVE = 18  # bins each side: an octave of 1/3-semitone bins in total
WHITEN_POWER = 0.5
HARMONICS = 20
HARMONIC_DECAY = 0.9
NNLS_ITERATIONS = 60
CLOSE_MARGIN = 0.1  # a correlation this close to the relative key's: either may be right


def _z(p: np.ndarray) -> np.ndarray:
    return (p - p.mean()) / p.std()


KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
TEMPERLEY_MAJOR = np.array(
    [0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400]
)
TEMPERLEY_MINOR = np.array(
    [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]
)
MAJOR = _z(KK_MAJOR) + _z(TEMPERLEY_MAJOR)
MINOR = _z(KK_MINOR) + _z(TEMPERLEY_MINOR)

MAJOR_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class, C = 0
    mode: str  # "major" | "minor"
    score: float  # correlation with the winning profile (-1..1)
    relative_score: float | None = None  # correlation with the relative key's profile

    @property
    def relative(self) -> Key:
        """The relative minor of a major key (C -> A minor), or major of a minor one."""
        if self.mode == "major":
            return Key((self.tonic + 9) % 12, "minor", self.relative_score or 0.0)
        return Key((self.tonic + 3) % 12, "major", self.relative_score or 0.0)

    @property
    def margin(self) -> float | None:
        return None if self.relative_score is None else self.score - self.relative_score

    @property
    def close(self) -> bool:
        """The relative key scored almost as high: a coin flip between the two."""
        return self.margin is not None and self.margin < CLOSE_MARGIN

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
            **(
                {}
                if self.margin is None
                else {
                    "relative": {
                        "name": self.relative.name,
                        "short": self.relative.short,
                        "camelot": self.relative.camelot,
                        "score": round(self.relative.score, 3),
                    },
                    "margin": round(self.margin, 3),
                    "close": self.close,
                }
            ),
        }


def camelot(tonic: int, mode: str) -> str:
    """Camelot wheel code: C major = 8B, A minor = 8A; one step = a fifth."""
    if mode == "minor":
        tonic = (tonic + 3) % 12  # relative major shares the number
    number = ((tonic * 7) % 12 + 7) % 12 + 1
    return f"{number}{'A' if mode == 'minor' else 'B'}"


# --------------------------------------------------------------------------- spectrum


@lru_cache(maxsize=4)
def _bands(sr: int, n_fft: int) -> tuple[np.ndarray, int, int]:
    """Weights that average the FFT magnitudes around each 1/3-semitone band center."""
    df = sr / n_fft
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    midi = MIDI_LO + (np.arange(N_NOTES * BINS_PER_SEMITONE) - 1) / BINS_PER_SEMITONE
    centers = 440.0 * 2 ** ((midi - 69) / 12)
    half = np.maximum(centers * (2 ** (1 / (12 * BINS_PER_SEMITONE)) - 1), 1.5 * df)
    w = np.maximum(0.0, 1.0 - np.abs(freqs[None, :] - centers[:, None]) / half[:, None])
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    used = np.nonzero(w.any(axis=0))[0]
    lo, hi = int(used[0]), int(used[-1]) + 1
    return np.ascontiguousarray(w[:, lo:hi].T, dtype=np.float32), lo, hi


def spectrogram(mono: np.ndarray, sr: int) -> np.ndarray:
    """(bands, frames): mean magnitude per 1/3-semitone band; band k sits at
    MIDI_LO + (k - 1) / 3."""
    n_fft = int(2 ** np.round(np.log2(WINDOW_S * sr)))
    hop = n_fft // 4
    mono = np.asarray(mono, dtype=np.float32)[: int(MAX_SECONDS * sr)]
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    window = np.hanning(n_fft).astype(np.float32)
    weights, lo, hi = _bands(sr, n_fft)
    out = np.empty((len(frames), weights.shape[1]), dtype=np.float32)
    batch = 64  # keeps memory flat while still vectorizing the FFTs
    for i in range(0, len(frames), batch):
        mag = np.abs(np.fft.rfft(frames[i : i + batch] * window, axis=1))[:, lo:hi]
        out[i : i + batch] = mag @ weights
    return out.T.astype(np.float64)


def tuning(spec: np.ndarray) -> float:
    """Offset of the spectrum's peaks from equal temperament at A440, in semitones
    (-0.5..0.5): the phase of its 1-semitone periodicity."""
    profile = spec.mean(axis=1)
    k = np.arange(profile.size)
    z = np.sum(profile * np.exp(-2j * np.pi * (k - 1) / BINS_PER_SEMITONE))
    return float(-np.angle(z) / (2 * np.pi)) if abs(z) > 0 else 0.0


def whiten(spec: np.ndarray) -> np.ndarray:
    half = WHITEN_OCTAVE

    def box(a: np.ndarray) -> np.ndarray:  # sum over bins k-half..k+half, edges included
        c = np.cumsum(np.pad(a, ((half + 1, half), (0, 0))), axis=0)
        return c[2 * half + 1 :] - c[: -2 * half - 1]

    n = box(np.ones((spec.shape[0], 1)))
    mean = box(spec) / n
    std = np.sqrt(np.maximum(box(spec * spec) / n - mean * mean, 0.0))
    return np.maximum(spec - mean, 0.0) / np.maximum(std, 1e-9) ** WHITEN_POWER


def semitones(spec: np.ndarray, offset: float) -> np.ndarray:
    """One row per note, sampled at the tuned semitone centers."""
    pos = 1 + BINS_PER_SEMITONE * (np.arange(N_NOTES) + offset)
    pos = np.clip(pos, 0, spec.shape[0] - 1.000001)
    i = np.floor(pos).astype(int)
    f = (pos - i)[:, None]
    return spec[i] * (1 - f) + spec[i + 1] * f


# --------------------------------------------------------------------------- notes


@lru_cache(maxsize=1)
def note_dictionary() -> np.ndarray:
    """(semitone, note): the spectrum of each note, harmonics 0.9^(h-1) at their
    (fractional) semitone positions."""
    d = np.zeros((N_NOTES, N_NOTES))
    for note in range(N_NOTES):
        for h in range(1, HARMONICS + 1):
            pos = note + 12 * np.log2(h)
            i = int(pos)
            f = pos - i
            amp = HARMONIC_DECAY ** (h - 1)
            if i < N_NOTES:
                d[i, note] += amp * (1 - f)
            if f > 0 and i + 1 < N_NOTES:
                d[i + 1, note] += amp * f
    return d


def note_salience(spec: np.ndarray) -> np.ndarray:
    """Non-negative least squares spec ~ D @ x per frame (multiplicative updates)."""
    d = note_dictionary()
    dtd, dty = d.T @ d, d.T @ spec
    x = np.maximum(dty, 1e-12)
    for _ in range(NNLS_ITERATIONS):
        x *= dty / np.maximum(dtd @ x, 1e-12)
    return x


def chroma(mono: np.ndarray, sr: int) -> np.ndarray:
    """12 pitch-class weights (C = 0) of the whole track."""
    spec = spectrogram(mono, sr)
    if float(spec.max(initial=0.0)) <= 1e-9:
        return np.zeros(12)
    offset = tuning(spec)
    notes = note_salience(semitones(whiten(spec), offset))
    pcs = (MIDI_LO + np.arange(N_NOTES)) % 12
    return np.bincount(pcs, weights=notes.sum(axis=1), minlength=12)


def detect_key(audio: np.ndarray, sr: int) -> Key | None:
    """`audio` is (channels, n) or (n,). Returns None for silence / no tonal content."""
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    vec = chroma(mono, sr)
    if float(vec.sum()) <= 1e-9:
        return None
    scores: dict[tuple[str, int], float] = {}
    for mode, profile in (("major", MAJOR), ("minor", MINOR)):
        for tonic in range(12):
            r = np.corrcoef(vec, np.roll(profile, tonic))[0, 1]
            scores[mode, tonic] = 0.0 if np.isnan(r) else float(r)
    (mode, tonic), score = max(scores.items(), key=lambda item: item[1])  # first wins a tie
    relative = Key(tonic, mode, score).relative
    return Key(tonic, mode, score, scores[relative.mode, relative.tonic])
