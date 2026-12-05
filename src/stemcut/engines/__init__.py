"""Separation engines and the models they run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# frac in 0..1; called often, the reporter throttles
ProgressFn = Callable[[float], None]


@dataclass(frozen=True)
class ModelInfo:
    name: str
    stems: tuple[str, ...]
    size: str
    description: str


FOUR_STEMS = ("drums", "bass", "other", "vocals")

DEMUCS_MODELS: dict[str, ModelInfo] = {
    "htdemucs": ModelInfo(
        "htdemucs",
        FOUR_STEMS,
        "81 MB",
        "Hybrid Transformer Demucs v4. Fast, solid quality (default)",
    ),
    "htdemucs_ft": ModelInfo(
        "htdemucs_ft",
        FOUR_STEMS,
        "321 MB",
        "Fine-tuned bag of 4 htdemucs models. Cleaner stems, ~4x slower",
    ),
    "htdemucs_6s": ModelInfo(
        "htdemucs_6s",
        FOUR_STEMS + ("guitar", "piano"),
        "53 MB",
        "6 stems: adds guitar and piano (piano is the weakest stem)",
    ),
}

ROFORMER = ModelInfo(
    "roformer",
    ("vocals",),
    "913 MB",
    "Mel-Band RoFormer (Kim) vocals: the cleanest vocal/instrumental split. "
    "Used with --roformer; the other stems still come from the demucs model",
)

DEFAULT_MODEL = "htdemucs"
