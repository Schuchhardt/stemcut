"""Demucs (htdemucs family) separation.

demucs >= 4.1 loads weights from the Hugging Face hub as safetensors (no
pickles) and exposes a per-chunk progress callback, so unlike StemKit there is
no need to monkeypatch its tqdm bars.
"""

from __future__ import annotations

import numpy as np

from ..device import release_memory
from ..errors import StemcutError
from . import DEMUCS_MODELS, ProgressFn


def is_cached(name: str) -> bool:
    """True when the model's files are already in the local Hugging Face cache."""
    try:
        import yaml
        from demucs.hf import DEFAULT_NAMESPACE, hf_repo_name
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    repo_id = f"{DEFAULT_NAMESPACE}/{hf_repo_name(name)}"
    bag_file = try_to_load_from_cache(repo_id, f"{name}.yaml")
    if not isinstance(bag_file, str):
        return False
    with open(bag_file) as f:
        sigs = yaml.safe_load(f).get("models", [])
    return all(isinstance(try_to_load_from_cache(repo_id, f"{s}.safetensors"), str) for s in sigs)


class DemucsEngine:
    def __init__(self, name: str, device: str):
        if name not in DEMUCS_MODELS:
            raise StemcutError(f"unknown model {name!r}; choose from {', '.join(DEMUCS_MODELS)}")
        self.name = name
        self.device = device
        self.model = None
        self.fallback_note: str | None = None  # set when MPS failed and CPU took over

    @property
    def stems(self) -> tuple[str, ...]:
        return DEMUCS_MODELS[self.name].stems

    def load(self) -> None:
        if self.model is not None:
            return
        from demucs.pretrained import get_model

        try:
            model = get_model(self.name)
        except Exception as e:  # noqa: BLE001
            raise StemcutError(f"could not load demucs model {self.name}: {e}") from e
        model.eval()
        # bags move each sub-model to the compute device and back to where it
        # was before; keeping them resident avoids that copy on every song
        model.to(self.device)
        self.model = model

    def separate(
        self,
        mix: np.ndarray,
        want: set[str],
        progress: ProgressFn,
        shifts: int = 1,
        overlap: float = 0.25,
    ) -> dict[str, np.ndarray]:
        self.load()
        try:
            return self._run(mix, want, progress, shifts, overlap)
        except Exception as e:  # noqa: BLE001
            if self.device != "mps":
                raise
            # some ops still miss MPS kernels; finish this one on the CPU
            progress(0.0)
            self.model.to("cpu")
            release_memory("mps")
            self.device = "cpu"
            self.fallback_note = f"MPS failed ({str(e)[:120]}); continuing on CPU"
            return self._run(mix, want, progress, shifts, overlap)

    def _run(self, mix, want, progress, shifts, overlap):
        import torch
        from demucs.apply import apply_model

        model = self.model
        n = mix.shape[-1]
        subs = getattr(model, "models", [model])
        seg_len = float(min(float(m.segment) for m in subs)) * model.samplerate
        stride = max(1.0, (1 - overlap) * seg_len)
        total = n + 0.5 * model.samplerate  # random shifts pad up to 0.5 s
        legs = max(1, shifts)
        best = [0.0]

        def on_chunk(info: dict) -> None:
            if info.get("state") != "end":
                return
            seg = min(1.0, (info.get("segment_offset", 0) + stride) / total)
            frac = (info.get("model_idx_in_bag", 0) + (info.get("shift_idx", 0) + seg) / legs) / max(
                1, info.get("models", 1)
            )
            if frac > best[0]:
                best[0] = frac
                progress(min(frac, 0.999))

        wav = torch.from_numpy(mix)
        # same standardization as demucs' own Separator: the model was trained
        # on unit-variance mixes
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        with torch.inference_mode():
            out = apply_model(
                model,
                ((wav - mean) / std)[None],
                device=self.device,  # the full track stays on the CPU; chunks run on device
                shifts=shifts,
                split=True,
                overlap=overlap,
                progress=False,
                callback=on_chunk,
                callback_arg={"audio_length": n},
            )
        out = (out[0] * std + mean).cpu().numpy()
        progress(1.0)
        result = {name: out[i] for i, name in enumerate(model.sources) if name in want}
        del out
        release_memory(self.device)
        return result
