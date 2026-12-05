"""What to write: turn --stems / --preset into a list of outputs.

An output is one of:
  vocals              a stem straight from the model
  no_drums            the original mix minus one stem ("drumless", "bassless" ...)
  instrumental        alias of no_vocals (karaoke / backing track)
  rhythm=drums+bass   a custom sum of stems, written as rhythm.<ext>

"mix minus stem" outputs null perfectly against the stem: vocals + instrumental
reproduce the original mix sample for sample, which is what you want for
remixes and mashups. They also need a single model pass (e.g. --roformer
karaoke never runs demucs at all).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PRESETS: dict[str, tuple[str, ...] | None] = {
    "all": None,  # every stem the model produces
    "karaoke": ("instrumental",),
    "acapella": ("vocals",),
    "two-stems": ("vocals", "instrumental"),
    "drumless": ("no_drums",),
    "drums-bass": ("drums_bass=drums+bass",),
}

PRESET_HELP = {
    "all": "every stem the model produces (default)",
    "karaoke": "instrumental = mix minus vocals",
    "acapella": "vocals only",
    "two-stems": "vocals + instrumental (they sum back to the original)",
    "drumless": "mix minus drums, for drummers to play along",
    "drums-bass": "drums and bass summed into one rhythm track",
}

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class Output:
    name: str  # file name without extension
    op: str  # "stem" | "minus" | "sum"
    parts: tuple[str, ...]


class PlanError(ValueError):
    pass


def parse_output(spec: str, available: tuple[str, ...]) -> Output:
    spec = spec.strip()
    if "=" in spec:
        name, _, rhs = spec.partition("=")
        name = name.strip()
        parts = tuple(p.strip() for p in rhs.split("+") if p.strip())
        if not _NAME.match(name):
            raise PlanError(f"invalid output name {name!r} in {spec!r}")
        if not parts:
            raise PlanError(f"{spec!r}: list the stems to sum, e.g. rhythm=drums+bass")
        for p in parts:
            _check_stem(p, available, spec)
        return Output(name, "sum", parts)
    if spec == "instrumental":
        _check_stem("vocals", available, spec)
        return Output("instrumental", "minus", ("vocals",))
    if spec.startswith("no_"):
        stem = spec[3:]
        _check_stem(stem, available, spec)
        return Output(spec, "minus", (stem,))
    _check_stem(spec, available, spec)
    return Output(spec, "stem", (spec,))


def _check_stem(stem: str, available: tuple[str, ...], spec: str) -> None:
    if stem not in available:
        extra = ""
        if stem in ("guitar", "piano"):
            extra = " (guitar and piano need --model htdemucs_6s)"
        raise PlanError(
            f"unknown stem {stem!r} in {spec!r}{extra}. "
            f"Available: {', '.join(available)}, instrumental, no_<stem>, name=a+b"
        )


def build_outputs(
    available: tuple[str, ...], stems: str | None = None, preset: str | None = None
) -> list[Output]:
    if stems:
        specs = [s for s in stems.split(",") if s.strip()]
    else:
        chosen = PRESETS.get(preset or "all", "missing")
        if chosen == "missing":
            raise PlanError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
        specs = list(chosen or available)
    if not specs:
        raise PlanError("no outputs requested")
    outputs = [parse_output(s, available) for s in specs]
    seen: set[str] = set()
    for o in outputs:
        if o.name in seen:
            raise PlanError(f"output {o.name!r} requested twice")
        seen.add(o.name)
    return outputs


def required_stems(outputs: list[Output]) -> set[str]:
    need: set[str] = set()
    for o in outputs:
        need.update(o.parts)
    return need
