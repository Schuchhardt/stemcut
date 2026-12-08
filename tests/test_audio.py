import shutil

import numpy as np
import pytest
import soundfile as sf

from stemcut import audio
from stemcut.errors import StemcutError

from .conftest import SR, make_mix

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_float_wav_keeps_overs(tmp_path):
    data = make_mix(1.0) * 4  # peaks well above 0 dBFS
    path = tmp_path / "a.wav"
    audio.write(path, data, SR, "wav", "32f", 320)
    back, sr = sf.read(path, dtype="float32")
    assert sr == SR and audio.peak(back) > 1.0
    np.testing.assert_allclose(back.T, data, atol=1e-7)
    assert not list(tmp_path.glob(".*part*"))  # atomic write left nothing behind


@pytest.mark.parametrize("fmt,depth", [("wav", "16"), ("wav", "24"), ("flac", "16"), ("flac", "24")])
def test_pcm_roundtrip(tmp_path, fmt, depth):
    data = make_mix(1.0)
    path = tmp_path / f"a.{fmt}"
    audio.write(path, data, SR, fmt, depth, 320)
    info = sf.info(path)
    assert info.samplerate == SR and info.channels == 2 and info.frames == data.shape[1]
    assert info.subtype == f"PCM_{depth}"
    back, _ = sf.read(path, dtype="float32")
    np.testing.assert_allclose(back.T, data, atol=2.0 / 2 ** int(depth) * 2)


def test_mp3_roughly_same_length(tmp_path):
    data = make_mix(2.0)
    path = tmp_path / "a.mp3"
    audio.write(path, data, SR, "mp3", "24", 192)
    assert path.stat().st_size > 10_000
    if shutil.which("ffmpeg"):
        decoded = audio.decode(path)
        assert abs(decoded.shape[1] - data.shape[1]) < SR * 0.1  # encoder padding only


def test_decode_soundfile_fallback_resamples_mono(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMCUT_FFMPEG", str(tmp_path / "no-ffmpeg-here"))
    mono = make_mix(1.0, sr=22050)[0]
    path = tmp_path / "mono.wav"
    sf.write(path, mono, 22050, subtype="PCM_16")
    out = audio.decode(path)
    assert out.shape[0] == 2 and out.dtype == np.float32
    assert abs(out.shape[1] - SR) <= 2
    np.testing.assert_array_equal(out[0], out[1])


@needs_ffmpeg
def test_decode_ffmpeg_resamples_48k(tmp_path):
    src = tmp_path / "x.wav"
    sf.write(src, make_mix(1.5, sr=48000).T, 48000, subtype="FLOAT")
    out = audio.decode(src)
    assert out.shape[0] == 2 and abs(out.shape[1] - int(1.5 * SR)) <= 2


def test_decode_garbage_is_a_clean_error(tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all" * 100)
    with pytest.raises(StemcutError, match="bad.mp3"):
        audio.decode(bad)


@pytest.mark.parametrize("src,dst", [(44100, 48000), (48000, 44100), (44100, 96000), (22050, 44100)])
def test_resample_keeps_tones_and_length(src, dst):
    n = int(1.3 * src) + 7
    t = np.arange(n) / src
    x = np.stack([np.sin(2 * np.pi * 1000 * t), 0.5 * np.sin(2 * np.pi * 5000 * t)]).astype(np.float32)
    y = audio.resample(x, src, dst)
    assert y.dtype == np.float32 and y.shape[0] == 2 and abs(y.shape[1] - n * dst / src) <= 1
    t2 = np.arange(y.shape[1]) / dst
    ref = np.stack([np.sin(2 * np.pi * 1000 * t2), 0.5 * np.sin(2 * np.pi * 5000 * t2)])
    mid = slice(dst // 10, -dst // 10)  # away from the edges, where the tones start abruptly
    err = np.sum((y[:, mid] - ref[:, mid]) ** 2) / np.sum(ref[:, mid] ** 2)
    assert 10 * np.log10(err) < -80


def test_probe_rate(tmp_path, monkeypatch):
    path = tmp_path / "x.wav"
    sf.write(path, make_mix(0.2, sr=48000).T, 48000)
    assert audio.probe_rate(path) == 48000
    monkeypatch.setenv("STEMCUT_FFMPEG", str(tmp_path / "no-ffmpeg-here"))
    assert audio.probe_rate(tmp_path / "missing.m4a") is None


@needs_ffmpeg
def test_probe_rate_through_ffmpeg(tmp_path):
    import subprocess

    path = tmp_path / "x.m4a"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:r=48000:d=0.3", "-c:a", "aac", str(path)],
        check=True,
    )
    assert audio.probe_rate(path) == 48000


def test_mp3_rate():
    assert [audio.mp3_rate(r) for r in (44100, 48000, 96000, 88200, 192000, 32000)] == [
        44100,
        48000,
        48000,
        44100,
        48000,
        32000,
    ]
