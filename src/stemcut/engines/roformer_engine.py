"""Mel-Band RoFormer vocals (KimberleyJensen checkpoint, SDR 10.98 vocals on Multisong).

Inference loop adapted from StemKit's roformer.py (chunked overlap-add with
linear fades), itself based on ZFTurbo's Music-Source-Separation-Training.

Differences vs StemKit:
- the checkpoint comes from the Hugging Face cache at a pinned revision and is
  checked against its SHA-256 the first time it is downloaded
- it is loaded with torch.load(weights_only=True): a plain tensor state dict,
  so no pickled code from the network is ever executed
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

from ..device import release_memory
from ..errors import StemcutError
from . import ProgressFn

REPO_ID = "KimberleyJSN/melbandroformer"
REVISION = "ac9b0614ab3cd7f77219e18ba494dfd93956c348"
FILENAME = "MelBandRoformer.ckpt"
SHA256 = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"
SIZE = 913_106_900

PARAMS = dict(
    dim=384,
    depth=6,
    stereo=True,
    num_stems=1,
    time_transformer_depth=1,
    freq_transformer_depth=1,
    num_bands=60,
    dim_head=64,
    heads=8,
    attn_dropout=0,
    ff_dropout=0,
    flash_attn=True,
    dim_freqs_in=1025,
    sample_rate=44100,
    stft_n_fft=2048,
    stft_hop_length=441,
    stft_win_length=2048,
    stft_normalized=False,
    mask_estimator_depth=2,
    multi_stft_resolution_loss_weight=1.0,
    multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256),
    multi_stft_hop_size=147,
    multi_stft_normalized=False,
)
CHUNK_SIZE = 352_800  # 8 s at 44.1 kHz
NUM_OVERLAP = 2
SAMPLE_RATE = 44100


def cached_checkpoint() -> str | None:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(REPO_ID, FILENAME, revision=REVISION)
    return path if isinstance(path, str) else None


def is_cached() -> bool:
    try:
        return cached_checkpoint() is not None
    except ImportError:
        return False


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def ensure_checkpoint() -> str:
    """Return the local checkpoint path, downloading and verifying it on first use."""
    path = cached_checkpoint()
    if path:
        return path
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(REPO_ID, FILENAME, revision=REVISION)
    except Exception as e:  # noqa: BLE001
        raise StemcutError(f"could not download the RoFormer vocals model: {e}") from e
    if os.path.getsize(path) != SIZE or _sha256(path) != SHA256:
        os.remove(path)
        raise StemcutError("RoFormer checkpoint failed its integrity check; run the command again")
    return path


class RoformerEngine:
    stems = ("vocals",)

    def __init__(self, device: str):
        self.device = device
        self.use_half = device in ("cuda", "mps")
        self.model = None
        self.fallback_note: str | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        ckpt_path = ensure_checkpoint()
        self.model = self._build(ckpt_path, self.device, self.use_half)

    @staticmethod
    def _build(ckpt_path: str, device: str, use_half: bool):
        import torch

        from ..vendor.bs_roformer import MelBandRoformer

        model = MelBandRoformer(**PARAMS)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        del state  # a second full copy of the weights otherwise sits in RAM all run
        model.to(device)
        if use_half:
            model.half()
            model.band_split.to(torch.float32)  # stft magnitudes overflow fp16
        model.eval()
        return model

    def separate(self, mix: np.ndarray, progress: ProgressFn) -> np.ndarray:
        """mix: (2, n) float32 at 44.1 kHz -> vocals (2, n)."""
        self.load()
        try:
            vocals = self._run(mix, progress)
        except Exception as e:  # noqa: BLE001
            if self.device != "mps":
                raise
            self.model = None
            release_memory("mps")
            self.device, self.use_half = "cpu", False
            self.fallback_note = f"MPS failed ({str(e)[:120]}); continuing on CPU"
            progress(0.0)
            self.model = self._build(ensure_checkpoint(), "cpu", False)
            vocals = self._run(mix, progress)
        if not np.isfinite(vocals).all():
            raise StemcutError("RoFormer produced invalid audio (NaN); try --device cpu")
        return vocals

    def _run(self, mix: np.ndarray, progress: ProgressFn) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        device, model = self.device, self.model
        x = torch.from_numpy(mix).to(device)
        step = CHUNK_SIZE // NUM_OVERLAP
        border = CHUNK_SIZE - step
        fade = CHUNK_SIZE // 10
        length = x.shape[-1]
        padded = length > 2 * border
        if padded:
            x = F.pad(x[None], (border, border), mode="reflect")[0]

        window = torch.ones(CHUNK_SIZE, device=device)
        window[:fade] = torch.linspace(0, 1, fade, device=device)
        window[-fade:] = torch.linspace(1, 0, fade, device=device)
        result = torch.zeros(x.shape, device=device)
        counter = torch.zeros(x.shape, device=device)

        total = x.shape[-1]
        with torch.inference_mode():
            i = 0
            while i < total:
                part = x[:, i : i + CHUNK_SIZE]
                seg = part.shape[-1]
                mode = "reflect" if seg > CHUNK_SIZE // 2 else "constant"
                part = F.pad(part[None], (0, CHUNK_SIZE - seg), mode=mode)
                if self.use_half:
                    part = part.half()
                est = model(part)[0, :, :seg].float()
                win = window[:seg].clone()
                last = i + step >= total
                if i == 0:
                    win[:fade] = 1
                if last:
                    win[-fade:] = 1
                result[:, i : i + seg] += est * win
                counter[:, i : i + seg] += win
                i += step
                progress(min(i / total, 0.999))

        vocals = result / counter.clamp(min=1e-8)
        if padded:
            vocals = vocals[:, border:-border]
        out = vocals.cpu().numpy().astype(np.float32, copy=False)
        del x, result, counter, vocals
        release_memory(device)
        progress(1.0)
        return out
