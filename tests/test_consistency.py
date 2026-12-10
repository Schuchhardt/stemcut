import math

import numpy as np
import pytest

from stemcut import consistency

from .conftest import make_mix


def tone(freq, seconds=2.0, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    x = np.sin(2 * np.pi * freq * t).astype(np.float32)
    return np.stack([x, 0.5 * x])


def test_off_measures_and_changes_nothing():
    mix = make_mix()
    stems = {"vocals": mix * 0.5, "other": mix * 0.4}
    out, before = consistency.apply(mix, stems, "off")
    assert out["vocals"] is stems["vocals"] and out["other"] is stems["other"]
    assert before == pytest.approx(-20.0, abs=1e-3)  # 10% of the mix is missing


@pytest.mark.parametrize("mode", ["wiener", "other"])
def test_stems_sum_to_the_mix_and_locked_stems_stay(mode):
    rng = np.random.default_rng(1)
    mix = make_mix(5.0)
    stems = {
        "vocals": mix * 0.3 + 0.01 * rng.standard_normal(mix.shape).astype(np.float32),
        "drums": mix * 0.2,
        "bass": mix * 0.1,
        "other": mix * 0.2,
    }
    out, before = consistency.apply(mix, stems, mode, frozenset({"vocals"}))
    assert math.isfinite(before)
    total = sum(a.astype(np.float64) for a in out.values())
    assert consistency.residual_db(mix, total) < -120
    np.testing.assert_array_equal(out["vocals"], stems["vocals"])


def test_wiener_gives_each_stem_what_sounds_like_it():
    # three tones, one per stem; the residual is more of each: it goes back to its own
    low, mid, high = tone(110.0), tone(880.0), tone(3520.0)
    stems = {"bass": low * 0.5, "vocals": mid * 0.5, "other": high * 0.5}
    mix = low + mid + high
    out, _ = consistency.apply(mix, stems, "wiener")
    for name, ref in (("bass", low), ("vocals", mid), ("other", high)):
        err = consistency.residual_db(ref, out[name])
        assert err < -40, (name, err)


def test_silence_in_every_stem_goes_to_other():
    n = 44100
    noise = np.random.default_rng(2).standard_normal((2, n)).astype(np.float32)
    zero = np.zeros((2, n), dtype=np.float32)
    out, before = consistency.apply(noise, {"drums": zero, "bass": zero, "other": zero}, "wiener")
    assert before == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(out["other"], noise, atol=1e-5)
    assert np.abs(out["drums"]).max() < 1e-4


def test_short_and_silent_inputs():
    zero = np.zeros((2, 10), dtype=np.float32)
    out, before = consistency.apply(zero, {"drums": zero, "other": zero}, "wiener")
    assert before == -math.inf and out["other"].shape == (2, 10)


def test_needs_a_free_other_stem():
    mix = make_mix(1.0)
    with pytest.raises(ValueError, match="other"):
        consistency.apply(mix, {"vocals": mix, "drums": mix}, "wiener")
    with pytest.raises(ValueError, match="other"):
        consistency.apply(mix, {"vocals": mix, "other": mix}, "other", frozenset({"other"}))
    with pytest.raises(ValueError, match="unknown"):
        consistency.apply(mix, {"other": mix}, "maybe")


def test_auto_resolves_by_model():
    assert consistency.resolve("auto", "htdemucs") == "wiener"
    assert consistency.resolve("auto", "htdemucs_ft") == "wiener"
    assert consistency.resolve("auto", "htdemucs_6s") == "other"
    assert consistency.resolve("off", "htdemucs_6s") == "off"
    assert consistency.resolve("wiener", "htdemucs_6s") == "wiener"
