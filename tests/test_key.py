import numpy as np
import pytest

from stemcut.key import CLOSE_MARGIN, Key, camelot, detect_key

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
    # its relative, C major, shares every note: scored lower, but reported
    assert key.relative.name == "C major" and key.relative.camelot == "8B"
    assert key.relative_score < key.score and key.margin == pytest.approx(key.score - key.relative_score)


def test_g_major_stereo_input():
    sig = g_major()
    key = detect_key(np.stack([sig, sig]), SR)
    assert (key.tonic, key.mode) == (7, "major")
    assert key.camelot == "9B"


def bright(midi, dur, cents=0.0, harmonics=30, falloff=0.0):
    """A pulse-like timbre: many harmonics at near-equal level, where a chroma that
    reads harmonics as notes drifts a fifth up (the 3rd harmonic of C is a G)."""
    t = np.arange(int(SR * dur)) / SR
    f = 440.0 * 2 ** ((midi - 69 + cents / 100) / 12)
    env = np.minimum(1, t / 0.01) * np.exp(-t * 0.8)
    return env * sum(
        np.sin(2 * np.pi * h * f * t) / h**falloff for h in range(1, harmonics + 1) if h * f < SR / 2
    )


def song(progression, melody, drums=0.0, cents=0.0, falloff=0.0, harmonics=30):
    x = np.concatenate(
        [sum(bright(m, 2.0, cents, harmonics, falloff) for m in c) for c in progression]
        + [bright(m, 0.4, cents, harmonics, falloff) for m in melody]
    )
    x = x / np.abs(x).max()
    hits = np.zeros_like(x)
    rng = np.random.default_rng(0)
    for i in range(0, x.size - 2000, SR // 4):  # a noise hit on every 16th at 60 BPM
        hits[i : i + 2000] += rng.standard_normal(2000) * np.exp(-np.arange(2000) / 300)
    x = x + drums * hits
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


C_MAJOR = (
    [[36, 48, 55, 60, 64], [41, 53, 60, 65, 69], [43, 55, 62, 67, 71], [36, 48, 55, 60, 64]],
    [72, 74, 76, 77, 79, 76, 72],
)
G_MAJOR = (
    [[43, 55, 62, 67, 71], [48, 55, 64, 67, 72], [50, 57, 62, 66, 69], [43, 55, 62, 67, 71]],
    [79, 81, 83, 84, 86, 83, 79],
)
A_MINOR_OPEN = (
    [[45, 57, 64, 69, 72], [50, 57, 62, 65, 69], [52, 56, 59, 64, 68], [45, 57, 64, 69, 72]],
    [81, 83, 84, 86, 88, 84, 81],
)
A_MINOR = (
    [[45, 57, 60, 64], [50, 57, 62, 65], [52, 56, 59, 64], [45, 57, 60, 64]],
    [69, 71, 72, 74, 76, 77, 80, 81],
)


@pytest.mark.parametrize(
    "piece,drums,expected",
    [(C_MAJOR, 0.5, (0, "major")), (G_MAJOR, 1.0, (7, "major")), (A_MINOR_OPEN, 0.0, (9, "minor"))],
)
def test_bright_timbres_and_drums_keep_their_key(piece, drums, expected):
    # the chroma before NNLS read these as G major, D major (a fifth up) and A major
    key = detect_key(song(*piece, drums=drums), SR)
    assert (key.tonic, key.mode) == expected


@pytest.mark.parametrize("cents", [45.0, -45.0])
def test_off_tune_recording_keeps_its_key(cents):
    # without the tuning step these read D minor and A major
    key = detect_key(song(*A_MINOR, cents=cents, falloff=1.0, harmonics=12), SR)
    assert (key.tonic, key.mode) == (9, "minor")


def test_other_sample_rates():
    for sr in (22050, 48000):
        t = np.arange(sr * 6) / sr
        notes = [261.63, 329.63, 392.0, 349.23, 440.0, 293.66, 392.0, 493.88]  # C major scale tones
        x = sum(np.sin(2 * np.pi * f * t) * (np.sin(np.pi * (t / 0.75 - i)) > 0) for i, f in enumerate(notes))
        x = x + 0.5 * np.sin(2 * np.pi * 130.81 * t)  # over a C bass
        key = detect_key(x.astype(np.float32), sr)
        assert (key.tonic, key.mode) == (0, "major"), sr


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


def test_key_dict_with_its_relative():
    d = Key(4, "minor", 0.7, 0.65).to_dict()
    assert d["name"] == "E minor" and d["margin"] == 0.05 and d["close"] is True
    assert d["relative"] == {"name": "G major", "short": "G", "camelot": "9B", "score": 0.65}
    far = Key(7, "major", 0.8, 0.8 - CLOSE_MARGIN - 0.01).to_dict()
    assert far["relative"]["name"] == "E minor" and far["close"] is False


@pytest.mark.parametrize(
    "tonic,mode,relative", [(0, "major", "A minor"), (9, "minor", "C major"), (2, "minor", "F major")]
)
def test_relative_keys(tonic, mode, relative):
    key = Key(tonic, mode, 0.5, 0.4)
    assert key.relative.name == relative and key.relative.relative.name == key.name
    assert key.relative.camelot[:-1] == key.camelot[:-1]  # same number on the wheel
