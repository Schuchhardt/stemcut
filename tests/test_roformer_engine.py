"""The chunking around the RoFormer model, with a stand-in for the network."""

import numpy as np
import pytest
import torch

from stemcut.engines import roformer_engine as R
from stemcut.engines.roformer_engine import CHUNK_SIZE, RoformerEngine


class Model:
    """Stands in for the network: a gain, so the overlap-add must give it back exactly."""

    def __init__(self, fail_above: int | None = None):
        self.batches: list[int] = []
        self.fail_above = fail_above

    def __call__(self, batch):
        if self.fail_above is not None and batch.shape[0] > self.fail_above:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        self.batches.append(batch.shape[0])
        return batch * 0.5


def engine(batch_size, model) -> RoformerEngine:
    e = RoformerEngine("cpu", batch_size)
    e.model = model
    return e


@pytest.fixture
def mix():
    rng = np.random.default_rng(0)
    return (rng.standard_normal((2, int(2.6 * CHUNK_SIZE))) * 0.1).astype(np.float32)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 8])
def test_any_batch_size_gives_the_same_vocals(mix, batch_size):
    model = Model()
    vocals = engine(batch_size, model)._run(mix, lambda f: None)
    np.testing.assert_allclose(vocals, 0.5 * mix, atol=1e-6)
    assert max(model.batches) == min(batch_size, sum(model.batches))
    assert sum(model.batches) == 8  # a chunk every half chunk over 3.6 chunks (mix + reflected borders)


def test_short_mix_in_one_chunk():
    mix = np.full((2, 1000), 0.25, dtype=np.float32)
    vocals = engine(4, Model())._run(mix, lambda f: None)
    np.testing.assert_allclose(vocals, 0.125, atol=1e-6)


def test_out_of_memory_halves_the_batch_and_keeps_it(mix):
    model = Model(fail_above=1)
    e = engine(4, model)
    vocals = e._run(mix, lambda f: None)
    np.testing.assert_allclose(vocals, 0.5 * mix, atol=1e-6)
    assert e.batch_size == 1 and set(model.batches) == {1}


def test_other_errors_are_not_retried(mix):
    class Broken(Model):
        def __call__(self, batch):
            raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        engine(4, Broken())._run(mix, lambda f: None)


def test_progress_ends_at_one(mix):
    seen = []
    engine(2, Model())._run(mix, seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0 and all(f < 1.0 for f in seen[:-1])


def test_auto_batch_size(monkeypatch):
    assert R.auto_batch_size("cpu") == 1
    gb = 1 << 30
    for free, expected in ((None, 1), (2 * gb, 1), (7 * gb, 2), (80 * gb, R.MAX_AUTO_BATCH)):
        monkeypatch.setattr(R, "_free_memory", lambda device, free=free: free)
        assert R.auto_batch_size("cuda") == expected, free


def test_auto_batch_size_chosen_once(mix, monkeypatch):
    monkeypatch.setattr(R, "auto_batch_size", lambda device: 3)
    e = engine(None, Model())
    e._run(mix, lambda f: None)
    assert e.batch_size == 3


def test_half_precision_batches_are_cast_back(mix):
    e = engine(2, lambda batch: (batch.float() * 0.5).half())
    e.use_half = True
    out = e._infer([torch.from_numpy(mix[:, :CHUNK_SIZE])] * 2)
    assert out.dtype == torch.float32 and out.shape == (2, 2, CHUNK_SIZE)
