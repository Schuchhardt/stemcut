from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SR = 44100


def make_mix(seconds: float = 3.0, sr: int = SR, amp: float = 0.4) -> np.ndarray:
    """Deterministic stereo test signal: a bass tone + a chord + noise hits."""
    t = np.arange(int(seconds * sr)) / sr
    bass = np.sin(2 * np.pi * 55 * t)
    chord = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 261.63, 329.63)) / 3
    rng = np.random.default_rng(0)
    hits = rng.standard_normal(t.size) * (np.sin(2 * np.pi * 2 * t) > 0.95)
    left = amp * (0.5 * bass + 0.4 * chord + 0.1 * hits)
    right = amp * (0.5 * bass + 0.3 * chord + 0.2 * hits)
    return np.stack([left, right]).astype(np.float32)


@pytest.fixture
def mix() -> np.ndarray:
    return make_mix()


@pytest.fixture
def song(tmp_path: Path, mix: np.ndarray) -> Path:
    path = tmp_path / "in" / "My Song.wav"
    path.parent.mkdir()
    sf.write(path, mix.T, SR, subtype="FLOAT")
    return path


class FakeDemucs:
    """Splits the mix into fixed fractions, so outputs are predictable."""

    fractions = {"drums": 0.1, "bass": 0.2, "other": 0.3, "vocals": 0.4, "guitar": 0.0, "piano": 0.0}

    def __init__(self, name="htdemucs", device="cpu"):
        self.name, self.device = name, device
        self.calls = 0
        self.fallback_note = None

    def separate(self, mix, want, progress, shifts=1, overlap=0.25):
        self.calls += 1
        progress(0.5)
        progress(1.0)
        return {s: (mix * self.fractions[s]).astype(np.float32) for s in want}


class FakeRoformer:
    def __init__(self, device="cpu"):
        self.device = device
        self.calls = 0
        self.fallback_note = None

    def separate(self, mix, progress):
        self.calls += 1
        progress(1.0)
        return (mix * 0.45).astype(np.float32)


@pytest.fixture
def fake_engines(monkeypatch):
    """Patch the Separator to use fake engines and the CPU."""
    from stemcut import pipeline

    engines = {"demucs": FakeDemucs(), "roformer": FakeRoformer()}
    monkeypatch.setattr(pipeline, "resolve_device", lambda requested="auto": "cpu")
    monkeypatch.setattr(pipeline, "device_label", lambda device: device)
    monkeypatch.setattr(pipeline.Separator, "_demucs_engine", lambda self: engines["demucs"])
    monkeypatch.setattr(pipeline.Separator, "_roformer_engine", lambda self: engines["roformer"])
    return engines
