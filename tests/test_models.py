"""Real models end to end. Downloads weights, so opt in:

STEMCUT_TEST_MODELS=1 pytest tests/test_models.py
"""

import os

import numpy as np
import pytest
import soundfile as sf

from stemcut import cli

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(os.environ.get("STEMCUT_TEST_MODELS") != "1", reason="set STEMCUT_TEST_MODELS=1"),
]


def test_htdemucs_stems_sum_back_to_the_mix(tmp_path, song, mix):
    assert cli.main([str(song), "-o", str(tmp_path), "-d", "cpu", "-q"]) == cli.EXIT_OK
    folder = tmp_path / "My Song"
    total = sum(
        sf.read(folder / f"{s}.wav", dtype="float32")[0].T for s in ("drums", "bass", "other", "vocals")
    )
    residual = np.sum((total - mix) ** 2) / np.sum(mix**2)
    assert residual < 0.05  # demucs stems are (almost) a partition of the mix


def test_roformer_karaoke(tmp_path, song, mix):
    code = cli.main([str(song), "-o", str(tmp_path), "-d", "cpu", "-r", "-p", "two-stems", "-q"])
    assert code == cli.EXIT_OK
    vocals = sf.read(tmp_path / "My Song" / "vocals.wav", dtype="float32")[0].T
    inst = sf.read(tmp_path / "My Song" / "instrumental.wav", dtype="float32")[0].T
    np.testing.assert_allclose(vocals + inst, mix, atol=1e-5)
    # a test signal with no voice: the vocal estimate should be much quieter than the mix
    assert np.sqrt(np.mean(vocals**2)) < 0.3 * np.sqrt(np.mean(mix**2))
