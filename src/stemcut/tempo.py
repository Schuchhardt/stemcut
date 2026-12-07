"""numpy-only tempo (BPM) estimation.

1. Onset strength: positive spectral flux of log mel-band energies, 100 frames/s.
2. Salience: autocorrelation of that envelope in overlapping windows, each one
   normalized (a loud chorus does not outvote the verse), averaged, then read as
   a comb over 1, 2 and 4 beats, with the beat divided in two and not in three
   (so a dotted kick is not the beat). A log-normal prior around 120 BPM settles
   what is left of the half/double-time ambiguity.
3. Refinement: the beat period is fitted on the whole-track autocorrelation over
   many beats, so a quantized (electronic) track lands within ~0.1 BPM; one lag
   alone at 100 frames/s only tells 125.0 from 127.7 from 130.4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VERSION = 2  # recorded in stemcut.json: a BPM from an older detector is read again
FPS = 100.0  # onset envelope frame rate
MAX_SECONDS = 600
N_BANDS = 40
FMIN, FMAX = 30.0, 16000.0
TOP_DB = 80.0
FLUX_LAG = 2  # frames (20 ms)

MIN_BPM, MAX_BPM = 40.0, 240.0  # default search range
RANGE_LIMITS = (20.0, 400.0)  # what --bpm-range accepts
PRIOR_BPM = 120.0
PRIOR_OCTAVES = 1.0  # std of the log2-normal tempo prior
HALF_BEAT_WEIGHT = 0.25  # see subdivision(): chosen on half of GiantSteps and on GTZAN
THIRD_BEAT_WEIGHT = 0.3

WINDOW_S = 8.0  # salience window
WINDOW_HOP_S = 1.0
REFINE_SPAN = 0.03  # +-3% around the coarse estimate
REFINE_MAX_LAG_S = 20.0


@dataclass(frozen=True)
class Tempo:
    bpm: float
    confidence: float  # 0..1, how clearly the track pulses at this tempo

    def to_dict(self) -> dict:
        return {"bpm": round(self.bpm, 1), "confidence": round(self.confidence, 2)}


# --------------------------------------------------------------------------- onset envelope


def _mel_filterbank(sr: int, n_fft: int) -> np.ndarray:
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

    edges = mel_to_hz(np.linspace(hz_to_mel(FMIN), hz_to_mel(min(FMAX, sr / 2)), N_BANDS + 2))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((N_BANDS, freqs.size), dtype=np.float32)
    for i in range(N_BANDS):
        lo, mid, hi = edges[i : i + 3]
        rising = (freqs - lo) / max(mid - lo, 1e-9)
        falling = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


def onset_envelope(mono: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Onset strength per frame and the actual frame rate."""
    mono = np.asarray(mono, dtype=np.float32)[: int(MAX_SECONDS * sr)]
    hop = max(1, int(round(sr / FPS)))
    n_fft = int(2 ** np.ceil(np.log2(0.046 * sr)))  # 2048 at 44.1 kHz
    mono = np.pad(mono, (n_fft // 2, n_fft // 2))
    if mono.size < n_fft:
        return np.zeros(0, dtype=np.float32), sr / hop
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    window = np.hanning(n_fft).astype(np.float32)
    fb = _mel_filterbank(sr, n_fft).T
    bands = np.empty((len(frames), N_BANDS), dtype=np.float32)
    batch = 256
    for i in range(0, len(frames), batch):
        spec = np.fft.rfft(frames[i : i + batch] * window, axis=1)
        bands[i : i + batch] = (spec.real**2 + spec.imag**2) @ fb
    db = 10.0 * np.log10(np.maximum(bands, 1e-10))
    db = np.maximum(db, db.max() - TOP_DB)
    flux = np.maximum(0.0, db[FLUX_LAG:] - db[:-FLUX_LAG]).mean(axis=1)
    env = np.concatenate([np.zeros(FLUX_LAG, dtype=np.float32), flux.astype(np.float32)])
    return env, sr / hop


# --------------------------------------------------------------------------- salience


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Autocorrelation of each row, lags 0..max_lag."""
    n = x.shape[-1]
    size = int(2 ** np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, size, axis=-1)
    return np.fft.irfft(spec.real**2 + spec.imag**2, size, axis=-1)[..., : max_lag + 1]


def windowed_acf(env: np.ndarray, fps: float, max_lag: int) -> np.ndarray:
    win = int(WINDOW_S * fps)
    hop = int(WINDOW_HOP_S * fps)
    if env.size <= win:
        segs = env[None, :]
    else:
        segs = np.lib.stride_tricks.sliding_window_view(env, win)[::hop]
    segs = segs - segs.mean(axis=1, keepdims=True)
    segs = segs * np.hanning(segs.shape[1])
    acf = _acf(segs, max_lag)
    energy = acf[:, 0]
    keep = energy > 1e-9 * max(float(energy.max()), 1e-30)
    if not keep.any():
        return np.zeros(max_lag + 1)
    return (acf[keep] / energy[keep, None]).mean(axis=0)


def _at(acf: np.ndarray, lags: np.ndarray) -> np.ndarray:
    return np.interp(lags, np.arange(acf.size), acf, right=0.0)


def metrical_comb(acf: np.ndarray, fps: float, bpms: np.ndarray) -> np.ndarray:
    """Periodicity at one beat, plus a half-weighted two beats and a quarter-weighted
    four: a beat that also lines up with the half-bar and the bar is a better beat."""
    period = 60.0 * fps / bpms
    return sum(w * _at(acf, k * period) for k, w in ((1, 1.0), (2, 0.5), (4, 0.25)))


def subdivision(acf: np.ndarray, fps: float, bpms: np.ndarray) -> np.ndarray:
    """A beat divides in two, not three: periodicity at half a beat (the eighth notes)
    counts for it, and at a third of a beat against it. Without that, a dotted rhythm
    wins: drum & bass at 174 has its kick every beat and a half, and read as 116 (2/3
    of the tempo) on 40% of the GiantSteps drum & bass tracks."""
    period = 60.0 * fps / bpms
    halves = np.maximum(_at(acf, period / 2), 0.0)
    thirds = np.maximum(_at(acf, period / 3), 0.0)
    return HALF_BEAT_WEIGHT * halves - THIRD_BEAT_WEIGHT * thirds


def prior(bpms: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (np.log2(bpms / PRIOR_BPM) / PRIOR_OCTAVES) ** 2)


def refine(env: np.ndarray, fps: float, bpm: float) -> float:
    """Fit the beat period on the whole-track ACF across as many beats as fit."""
    period = 60.0 * fps / bpm
    max_lag = int(min(REFINE_MAX_LAG_S * fps, env.size * 0.5))
    beats = int(max_lag / (period * (1 + REFINE_SPAN)))
    if beats < 2:
        return bpm
    x = env - env.mean()
    acf = _acf(x[None, :], max_lag)[0]
    acf = acf / max(acf[0], 1e-12)
    # unbiased: each lag averages over fewer frames
    acf = acf * env.size / (env.size - np.arange(acf.size))
    periods = period * np.linspace(1 - REFINE_SPAN, 1 + REFINE_SPAN, 601)
    ks = np.arange(1, beats + 1)
    score = _at(acf, periods[:, None] * ks[None, :]).sum(axis=1)
    return 60.0 * fps / periods[int(np.argmax(score))]


# --------------------------------------------------------------------------- public


def parse_bpm_range(text: str) -> tuple[float, float]:
    """'160-190' -> (160.0, 190.0)."""
    lo_text, _, hi_text = text.partition("-")
    try:
        lo, hi = float(lo_text), float(hi_text)
    except ValueError:
        raise ValueError(f"BPM range must look like 70-140, got {text!r}") from None
    check_bpm_range((lo, hi))
    return lo, hi


def check_bpm_range(bpm_range: tuple[float, float]) -> None:
    lo, hi = bpm_range
    if not RANGE_LIMITS[0] <= lo < hi <= RANGE_LIMITS[1]:
        raise ValueError(
            f"BPM range must go low-high within {RANGE_LIMITS[0]:g}-{RANGE_LIMITS[1]:g}, got {lo:g}-{hi:g}"
        )


def detect_tempo(audio: np.ndarray, sr: int, bpm_range: tuple[float, float] | None = None) -> Tempo | None:
    """`audio` is (channels, n) or (n,). Returns None when nothing pulses.

    `bpm_range` limits the search, for when the genre settles what the beat is
    (drum & bass at 174, not the 87 its half-time snare suggests)."""
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    env, fps = onset_envelope(mono, sr)
    return tempo_from_envelope(env, fps, bpm_range)


def tempo_from_envelope(
    env: np.ndarray, fps: float, bpm_range: tuple[float, float] | None = None
) -> Tempo | None:
    lo, hi = bpm_range or (MIN_BPM, MAX_BPM)
    if env.size < 4 * fps or float(env.max(initial=0.0)) <= 0.0:
        return None
    max_lag = 4 * int(np.ceil(60.0 * fps / lo)) + 2
    acf = windowed_acf(env, fps, max_lag)
    bpms = np.geomspace(lo, hi, 2000)
    comb = metrical_comb(acf, fps, bpms)
    if float(comb.max()) <= 0.0:
        return None  # nothing pulses (in the range asked for)
    sal = comb + subdivision(acf, fps, bpms)
    if float(sal.max()) <= 0.0:
        sal = comb  # a narrow --bpm-range where no candidate divides in two
    best = float(bpms[int(np.argmax(sal * prior(bpms)))])
    bpm = refine(env, fps, best)
    confidence = float(np.clip(_at(acf, np.array([60.0 * fps / bpm]))[0], 0.0, 1.0))
    return Tempo(float(bpm), confidence)
