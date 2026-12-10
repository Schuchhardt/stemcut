"""Mixture consistency: make the stems add up to the mix.

A separator's stems never sum exactly to the mix: each model leaves something out,
and with --roformer the vocals come from one model and the rest from another, so
whatever Demucs had put in *its* vocals that is not voice (reverb tails, synth leads,
guitar harmonics) is in no stem at all, and voice that RoFormer caught but Demucs left
in `other` is counted twice. The residual, mix minus the sum of the stems, is put back
into the instrument stems; the vocals are never touched (on 50 MUSDB18-HQ test
excerpts, sharing it with them cost htdemucs_6s 0.3 dB of vocal SDR, and gained
htdemucs and htdemucs_ft nothing on tracks with vocals), so mix - vocals is the same
whatever the mode:

- "wiener": shared among the instrument stems bin by bin of a short-time spectrum,
  in proportion to each stem's energy there, so each stem takes back what most
  likely belongs to it (voice counted twice comes out of `other`, where it was bleed).
- "other": all of it into `other`, the catch-all stem.
- "auto" (default): "other" with htdemucs_6s, whose residual is mostly the guitar and
  piano parts it misses (shared by energy, it cost bass 0.17 dB SDR), else "wiener"
  (with htdemucs and htdemucs_ft, "other" cost `other` about 0.25 dB).
- "off": the stems as the models wrote them.

Either way the stems then sum to the mix to float precision.
"""

from __future__ import annotations

import math

import numpy as np

MODES = ("auto", "wiener", "other", "off")
DEFAULT = "auto"
CATCH_ALL = "other"
LOCKED = frozenset({"vocals"})  # never given any of the residual
N_FFT = 4096  # 93 ms at 44.1 kHz
HOP = N_FFT // 4
BLOCK = 256  # frames per block: keeps memory flat on long tracks
EPS = 1e-10  # energy given to the catch-all stem, so a bin where every stem is silent goes there


def resolve(mode: str, model: str) -> str:
    """The mode "auto" stands for with this Demucs model."""
    if mode != "auto":
        return mode
    return "other" if model == "htdemucs_6s" else "wiener"


def residual_db(mix: np.ndarray, total: np.ndarray) -> float:
    """Energy of mix - total relative to the mix, in dB (-inf: they are equal)."""
    num = float(np.sum((mix.astype(np.float64) - total) ** 2))
    den = float(np.sum(mix.astype(np.float64) ** 2))
    if den <= 0.0:
        return -math.inf if num <= 0.0 else math.inf
    return 10 * math.log10(num / den) if num > 0.0 else -math.inf


def apply(
    mix: np.ndarray, stems: dict[str, np.ndarray], mode: str, locked: frozenset[str] = frozenset()
) -> tuple[dict[str, np.ndarray], float]:
    """Return the stems with the residual put back, and the residual before (dB vs the mix).

    `stems` must partition the mix (every stem of a model) and include `other`;
    stems in `locked` are returned as they are. The input arrays are not modified.
    """
    if mode not in MODES:
        raise ValueError(f"unknown consistency mode {mode!r}; choose from {', '.join(MODES)}")
    total = np.zeros(mix.shape, dtype=np.float64)
    for a in stems.values():
        total += a
    before = residual_db(mix, total)
    if mode == "off":
        return dict(stems), before
    if CATCH_ALL not in stems or CATCH_ALL in locked:
        raise ValueError(f"mixture consistency needs a free {CATCH_ALL!r} stem")
    residual = (mix - total).astype(np.float32)
    out = dict(stems)
    if mode == "wiener":
        free = [name for name in stems if name not in locked]
        shares = wiener_shares(residual, [stems[n] for n in free], free.index(CATCH_ALL))
        for name, share in zip(free, shares, strict=True):
            out[name] = stems[name] + share
        # the spectral split is exact up to rounding: the last crumbs go to the catch-all
        total = np.zeros(mix.shape, dtype=np.float64)
        for a in out.values():
            total += a
        out[CATCH_ALL] = out[CATCH_ALL] + (mix - total).astype(np.float32)
    else:
        out[CATCH_ALL] = stems[CATCH_ALL] + residual
    return out, before


def wiener_shares(residual: np.ndarray, stems: list[np.ndarray], fallback: int) -> list[np.ndarray]:
    """Split `residual` (channels, n) into one part per stem, each bin in proportion to
    the stems' energy in it; a bin where they are all silent goes to stems[fallback].
    The parts sum to the residual (up to rounding)."""
    import torch

    channels, n = residual.shape
    frames = -(-(n + N_FFT) // HOP) + 1  # every sample under a full set of frames
    length = (frames - 1) * HOP + N_FFT

    def padded(x: np.ndarray) -> torch.Tensor:
        x = np.pad(x.astype(np.float32, copy=False), ((0, 0), (N_FFT, length - n - N_FFT)))
        return torch.from_numpy(x)

    res = padded(residual)
    src = [padded(s) for s in stems]
    shares = [torch.zeros((channels, length)) for _ in stems]
    # sqrt of a periodic Hann: analysis x synthesis is a Hann, which sums to 2 at hop N/4
    win = torch.hann_window(N_FFT, periodic=True).sqrt()
    synth = win / 2.0
    with torch.inference_mode():
        for f0 in range(0, frames, BLOCK):
            f1 = min(frames, f0 + BLOCK)
            count = f1 - f0
            start, stop = f0 * HOP, (f1 - 1) * HOP + N_FFT

            def stft(x: torch.Tensor, start=start, stop=stop) -> torch.Tensor:
                return torch.fft.rfft(x[:, start:stop].unfold(-1, N_FFT, HOP) * win)

            spec = stft(res)
            power = [stft(s).abs().square() for s in src]
            power[fallback] += EPS
            norm = torch.stack(power).sum(0)
            for j, p in enumerate(power):
                part = torch.fft.irfft(spec * (p / norm), n=N_FFT) * synth  # (channels, count, N_FFT)
                # overlap-add: frame f covers hops f..f+3
                out = shares[j][:, start:stop].view(channels, count + 3, HOP)
                part = part.view(channels, count, 4, HOP)
                for k in range(4):
                    out[:, k : k + count] += part[:, :, k]
    return [s[:, N_FFT : N_FFT + n].numpy() for s in shares]
