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
