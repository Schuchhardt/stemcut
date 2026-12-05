from __future__ import annotations

from .errors import StemcutError

DEVICES = ("auto", "cpu", "cuda", "mps")


def mps_available() -> bool:
    import torch

    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(requested: str = "auto") -> str:
    """auto prefers CUDA (NVIDIA, or AMD via ROCm builds), then Apple MPS, then CPU."""
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if mps_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise StemcutError(
            "CUDA is not available: no supported GPU, or this PyTorch build has no GPU support"
        )
    if requested == "mps" and not mps_available():
        raise StemcutError("MPS (Apple GPU) is not available on this machine")
    return requested


def device_label(device: str) -> str:
    import torch

    if device == "cuda":
        try:
            return f"cuda ({torch.cuda.get_device_name(0)})"
        except Exception:  # noqa: BLE001
            return "cuda"
    return device


def release_memory(device: str) -> None:
    """Torch's caching allocators keep blocks after tensors die; a CPU fallback
    after a GPU failure would otherwise be charged for the same memory twice."""
    import gc

    import torch

    gc.collect()
    try:
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device == "mps" and mps_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass
