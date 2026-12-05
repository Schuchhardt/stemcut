import numpy as np
import pytest

from stemcut.key import Key, camelot, detect_key

SR = 44100


def tone(midi, dur):
    # fundamental + octave only: a 3rd partial (a fifth up) smears extra pitch classes
    t = np.arange(int(SR * dur)) / SR
    f = 440.0 * 2 ** ((midi - 69) / 12)
    return np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * 2 * f * t)


def chord(midis, dur):
    return sum(tone(m, dur) for m in midis)


def a_minor():
    am, dm, em = chord([57, 60, 64], 1), chord([62, 65, 69], 1), chord([64, 67, 71], 1)
    scale = np.concatenate([tone(m, 0.25) for m in [57, 59, 60, 62, 64, 65, 67, 69]])
    return np.concatenate([am, dm, am, em, am, dm, am, am, scale]).astype(np.float32)


def g_major():
    g, c, d = chord([43, 55, 59, 62], 3), chord([48, 55, 60, 64], 1), chord([50, 57, 62, 66], 1)
    scale = np.concatenate([tone(m, 0.25) for m in [55, 57, 59, 60, 62, 64, 66, 67]])
    return np.concatenate([g, scale, c, d, g]).astype(np.float32)


def test_a_minor():
    key = detect_key(a_minor(), SR)
    assert (key.tonic, key.mode) == (9, "minor")
    assert key.name == "A minor" and key.short == "Am" and key.camelot == "8A"


def test_g_major_stereo_input():
    sig = g_major()
    key = detect_key(np.stack([sig, sig]), SR)
    assert (key.tonic, key.mode) == (7, "major")
    assert key.camelot == "9B"


def test_silence_has_no_key():
    assert detect_key(np.zeros((2, SR * 2), dtype=np.float32), SR) is None


@pytest.mark.parametrize(
    "tonic,mode,code",
    [
        (0, "major", "8B"),
        (7, "major", "9B"),
        (5, "major", "7B"),
        (11, "major", "1B"),
        (1, "major", "3B"),
        (9, "minor", "8A"),
        (4, "minor", "9A"),
        (6, "minor", "11A"),
        (0, "minor", "5A"),
        (8, "minor", "1A"),
    ],
)
def test_camelot_wheel(tonic, mode, code):
    assert camelot(tonic, mode) == code


def test_key_dict():
    d = Key(3, "minor", 0.81234).to_dict()
    assert d == {
        "name": "D# minor",
        "short": "D#m",
        "camelot": "2A",
        "tonic": 3,
        "mode": "minor",
        "score": 0.812,
    }
