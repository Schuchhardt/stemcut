"""Decoding any input to stereo float32 (44.1 kHz for the models), and writing stems.

Decoding prefers ffmpeg (reads mp3, wav, flac, m4a/aac, ogg/opus, aiff and the
audio track of video files). Without ffmpeg on PATH it falls back to
libsndfile via `soundfile` (wav, flac, ogg, aiff and mp3) plus `julius` for
resampling, so a plain `pip install` works for the common cases.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .errors import StemcutError

SAMPLE_RATE = 44100

AUDIO_EXTENSIONS = {
    ".wav",
    ".wave",
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".alac",
    ".ogg",
    ".oga",
    ".opus",
    ".aif",
    ".aiff",
    ".wma",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
}

FORMATS = ("wav", "flac", "mp3")
MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
MIN_RATE, MAX_RATE = 8000, 384000
WAV_SUBTYPES = {"16": "PCM_16", "24": "PCM_24", "32f": "FLOAT"}
FLAC_SUBTYPES = {"16": "PCM_16", "24": "PCM_24"}


# --------------------------------------------------------------------------- decode


def ffmpeg_path() -> str | None:
    override = os.environ.get("STEMCUT_FFMPEG")
    if override:
        return override if Path(override).exists() else None
    return shutil.which("ffmpeg")


@functools.lru_cache(maxsize=4)
def ffmpeg_has_soxr(path: str) -> bool:
    """Builds without libsoxr reject `resampler=soxr` with a bare EINVAL."""
    try:
        out = subprocess.run([path, "-hide_banner", "-version"], capture_output=True, text=True)
    except OSError:
        return False
    return "--enable-libsoxr" in out.stdout


def decode(path: Path, sr: int = SAMPLE_RATE, max_seconds: float | None = None) -> np.ndarray:
    """Return a (2, n) float32 array at `sr` Hz: the whole file, or its first `max_seconds`."""
    ff = ffmpeg_path()
    data = _decode_ffmpeg(ff, path, sr, max_seconds) if ff else _decode_soundfile(path, sr, max_seconds)
    if data.shape[-1] == 0:
        raise StemcutError(f"{path.name}: no audio samples")
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
    return data


def _decode_ffmpeg(ff: str, path: Path, sr: int, max_seconds: float | None = None) -> np.ndarray:
    resampler = f"aresample={sr}" + (":resampler=soxr" if ffmpeg_has_soxr(ff) else "")
    cmd = [
        ff,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        resampler,
        "-ac",
        "2",
        "-ar",
        str(sr),
        *(["-t", f"{max_seconds:g}"] if max_seconds else []),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["unknown error"]
        raise StemcutError(f"ffmpeg could not decode {path.name}: {tail[0]}")
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    frames = raw.size // 2
    return raw[: frames * 2].reshape(frames, 2).T.astype(np.float32, copy=True)


def _decode_soundfile(path: Path, sr: int, max_seconds: float | None = None) -> np.ndarray:
    import soundfile as sf

    try:
        with sf.SoundFile(str(path)) as f:
            file_sr = f.samplerate
            frames = int(max_seconds * file_sr) if max_seconds else -1
            data = f.read(frames, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - libsndfile raises a zoo of errors
        raise StemcutError(
            f"cannot read {path.name} ({e}). Install ffmpeg for m4a/aac/opus/video inputs"
        ) from None
    data = data.T
    if data.shape[0] == 1:
        data = np.repeat(data, 2, axis=0)
    elif data.shape[0] > 2:
        data = data[:2]  # front left/right of a multichannel file
    if file_sr != sr:
        data = resample(data, file_sr, sr)
    return np.ascontiguousarray(data, dtype=np.float32)


def probe_rate(path: Path) -> int | None:
    """The sample rate of the file's first audio stream, or None when it cannot tell."""
    try:
        import soundfile as sf

        return int(sf.info(str(path)).samplerate)
    except Exception:  # noqa: BLE001 - not a libsndfile format (m4a, video, ...)
        pass
    ff = ffmpeg_path()
    if not ff:
        return None
    try:
        proc = subprocess.run([ff, "-hide_banner", "-nostdin", "-i", str(path)], capture_output=True)
    except OSError:
        return None
    # "Stream #0:1(und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp"
    found = re.search(rb"Stream #\S+.*?: Audio: .*?(\d+) Hz", proc.stderr)
    return int(found.group(1)) if found else None


def mp3_rate(sr: int) -> int:
    """The closest rate an mp3 can hold: 96 kHz -> 48 kHz, 88.2 kHz -> 44.1 kHz."""
    if sr in MP3_RATES:
        return sr
    family = [r for r in MP3_RATES if (r % 11025 == 0) == (sr % 11025 == 0)]
    return min(family, key=lambda r: abs(r - sr))


def resample(data: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    """(channels, n) float -> the same at `to_sr` (windowed sinc, `julius`)."""
    if from_sr == to_sr:
        return data
    import julius
    import torch

    return julius.resample_frac(torch.from_numpy(np.ascontiguousarray(data)), from_sr, to_sr).numpy()


def fit(data: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad (channels, m) to (channels, n)."""
    if data.shape[-1] == n:
        return data
    out = np.zeros((data.shape[0], n), dtype=data.dtype)
    m = min(n, data.shape[-1])
    out[:, :m] = data[:, :m]
    return out


# --------------------------------------------------------------------------- write


def default_bit_depth(fmt: str) -> str:
    # float wav never clips (stems can legitimately peak above 0 dBFS); flac has no float
    return "32f" if fmt == "wav" else "24"


def is_lossless_float(fmt: str, bit_depth: str) -> bool:
    return fmt == "wav" and bit_depth == "32f"


def write(path: Path, data: np.ndarray, sr: int, fmt: str, bit_depth: str, bitrate: int) -> None:
    """Write a (2, n) float array. The file appears atomically (tmp + rename), so an
    interrupted run never leaves a half-written stem that looks finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    try:
        if fmt == "wav":
            _write_soundfile(tmp, data, sr, "WAV", WAV_SUBTYPES[bit_depth])
        elif fmt == "flac":
            _write_soundfile(tmp, data, sr, "FLAC", FLAC_SUBTYPES.get(bit_depth, "PCM_24"))
        elif fmt == "mp3":
            _write_mp3(tmp, data, sr, bitrate)
        else:
            raise StemcutError(f"unknown format {fmt}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_soundfile(path: Path, data: np.ndarray, sr: int, fmt: str, subtype: str) -> None:
    import soundfile as sf

    sf.write(str(path), np.ascontiguousarray(data.T), sr, subtype=subtype, format=fmt)


def _to_pcm16_interleaved(data: np.ndarray) -> bytes:
    pcm = np.clip(data, -1.0, 1.0) * 32767.0
    return np.ascontiguousarray(pcm.T).astype("<i2").tobytes()


def _write_mp3(path: Path, data: np.ndarray, sr: int, bitrate: int) -> None:
    try:
        import lameenc
    except ImportError:
        lameenc = None
    if lameenc is not None:
        enc = lameenc.Encoder()
        enc.set_bit_rate(bitrate)
        enc.set_in_sample_rate(sr)
        enc.set_channels(2)
        enc.set_quality(2)  # 2 = high quality, 7 = fastest
        path.write_bytes(enc.encode(_to_pcm16_interleaved(data)) + enc.flush())
        return
    ff = ffmpeg_path()
    if not ff:
        raise StemcutError("mp3 output needs the `lameenc` package or ffmpeg on PATH")
    cmd = [
        ff,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(sr),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-c:a",
        "libmp3lame",
        "-b:a",
        f"{bitrate}k",
        "-f",
        "mp3",
        str(path),
    ]
    proc = subprocess.run(cmd, input=_to_pcm16_interleaved(data), capture_output=True)
    if proc.returncode != 0:
        raise StemcutError(f"ffmpeg mp3 encode failed: {proc.stderr.decode(errors='replace')[-200:]}")


def peak(data: np.ndarray) -> float:
    return float(np.max(np.abs(data))) if data.size else 0.0
