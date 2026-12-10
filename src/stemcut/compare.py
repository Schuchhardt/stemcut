"""stemcut compare MIX DIR [DIR ...]: how sets of stems of the same song measure up.

There is no reference to score against (the real multitrack is not available for a
commercial song), so the report compares what can be compared:

- alignment: the lag of each set against the mix (FFT cross-correlation; an MP3 export
  is often a few ms late) is measured and taken out before anything else
- gain: the single gain that best matches the sum of the stems to the mix (least
  squares), so a set exported quieter or louder is not penalised for it
- reconstruction: 10*log10(|mix|^2 / |mix - gain*sum|^2), how well the stems add back
  up to the mix (above ~100 dB: to float precision)
- floor: per group, the 10th percentile of the 100 ms frame energy relative to the
  95th, in dB. How quiet the stem is where it should be silent: bleed shows up here
- level: the group's energy relative to the mix, in dB
- agreement with the first set, per group: 10*log10(|a|^2 / |a - b|^2), the same
  formula as SDR with the first set standing in for the truth
- envelope correlation with the first set: of the 100 ms RMS envelopes, per group

Stems are grouped as vocals, drums, bass and rest (everything else: other, guitar,
piano, keys, ...). A folder with a stemcut.json counts the stems it lists (not the
instrumental, no_<stem> or sums); any other folder is read by file name, leaving out
mixes, instrumentals, "no ..." stems, clicks and count-ins.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio
from .errors import StemcutError

GROUPS = ("vocals", "drums", "bass", "rest")
SR = audio.SAMPLE_RATE
FRAME = SR // 10  # 100 ms
MAX_LAG = SR  # alignment searched within +-1 s
ALIGN_SECONDS = 60  # of audio used to find the lag
FLOOR_LIMIT = -120.0  # dB: below it, digital silence
RECON_LIMIT = 150.0  # dB: equal to float precision

# not a stem of the song: a sum of stems, the mix itself, or a click
SKIP = re.compile(
    r"instrumental|accompaniment|karaoke|backing.?track|minus.?one|drumless|bassless|"
    r"\bno[ _-]?(vocals?|drums?|bass|other)\b|\bwithout\b|metronome|count.?in|\bclick\b|"
    r"^(mix|mixture|original|master|full|song)$"
)
GROUP_NAMES = (
    ("vocals", re.compile(r"vocal|voice|\bvox\b|acapella|a.?cappella|\blead\b|choir|singer")),
    ("drums", re.compile(r"drum|percussion|\bperc\b|kick|snare|hi.?hats?|cymbal")),
    ("bass", re.compile(r"bass")),
)


@dataclass
class StemSet:
    label: str
    folder: Path
    files: dict[str, list[str]] = field(default_factory=dict)  # group -> file names
    groups: dict[str, np.ndarray] = field(default_factory=dict)  # group -> (2, n) audio


def group_of(label: str) -> str | None:
    """The group a stem's name puts it in, or None when it is not a stem of the song."""
    name = label.lower().strip()
    if SKIP.search(name):
        return None
    for group, pattern in GROUP_NAMES:
        if pattern.search(name):
            return group
    return "rest"


def stem_label(path: Path, song: str) -> str:
    """The part of a file name that names the stem: "Song - Vocals.wav" -> "Vocals"."""
    name = path.stem
    if song and name.lower().startswith(song.lower()) and len(name) > len(song):
        name = name[len(song) :]
    if " - " in name:
        name = name.rsplit(" - ", 1)[1]
    return name.strip(" _-.") or path.stem


def find_stems(folder: Path, song: str) -> dict[str, list[Path]]:
    """group -> the files of that group in `folder`."""
    if not folder.is_dir():
        raise StemcutError(f"{folder}: not a folder")
    manifest = folder / "stemcut.json"
    found: dict[str, list[Path]] = {}
    if manifest.exists():
        data = json.loads(manifest.read_text())
        ops = {o["name"]: o["op"] for o in data.get("settings", {}).get("outputs", [])}
        for name, file in data.get("files", {}).items():
            if ops.get(name, "stem") == "stem" and (folder / file).exists():
                group = group_of(name) or "rest"
                found.setdefault(group, []).append(folder / file)
    else:
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in audio.AUDIO_EXTENSIONS or path.name.startswith("."):
                continue
            group = group_of(stem_label(path, song))
            if group:
                found.setdefault(group, []).append(path)
    if not found:
        raise StemcutError(f"{folder}: no stems found (vocals, drums, bass, other, ...)")
    return found


def find_lag(mix: np.ndarray, est: np.ndarray, max_lag: int = MAX_LAG) -> int:
    """k such that est[t + k] lines up with mix[t] (est is k samples late when k > 0)."""
    n = min(mix.shape[-1], est.shape[-1], ALIGN_SECONDS * SR)
    a, b = mix[..., :n].mean(axis=0), est[..., :n].mean(axis=0)
    if not np.any(a) or not np.any(b):
        return 0
    size = 1 << math.ceil(math.log2(2 * n))
    xcorr = np.fft.irfft(np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size), size)
    lags = np.concatenate([xcorr[: max_lag + 1], xcorr[-max_lag:]])
    k = int(np.argmax(lags))
    return k if k <= max_lag else k - len(lags)


def shift(x: np.ndarray, k: int, n: int) -> np.ndarray:
    """out[:, t] = x[:, t + k], zero where x has nothing, n samples long."""
    out = np.zeros((x.shape[0], n), dtype=np.float32)
    src = x[:, max(k, 0) :]
    dst = max(-k, 0)
    m = max(0, min(n - dst, src.shape[-1]))
    out[:, dst : dst + m] = src[:, :m]
    return out


def energy_db(num: float, den: float, limit: float = RECON_LIMIT) -> float | None:
    if den <= 0:
        return None if num <= 0 else limit
    if num <= 0:
        return -limit
    return float(min(limit, 10 * math.log10(num / den)))


def frames(x: np.ndarray) -> np.ndarray:
    """Mean energy of each 100 ms frame."""
    n = x.shape[-1] // FRAME * FRAME
    if n == 0:
        return np.zeros(1)
    return (x[:, :n].astype(np.float64) ** 2).reshape(x.shape[0], -1, FRAME).mean(axis=(0, 2))


def floor_db(x: np.ndarray) -> float | None:
    e = frames(x)
    hi = float(np.percentile(e, 95))
    if hi <= 0:
        return None
    lo = float(np.percentile(e, 10))
    return FLOOR_LIMIT if lo <= hi * 10 ** (FLOOR_LIMIT / 10) else 10 * math.log10(lo / hi)


def envelope_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    ea, eb = np.sqrt(frames(a)), np.sqrt(frames(b))
    if ea.std() == 0 or eb.std() == 0:
        return None
    return float(np.corrcoef(ea, eb)[0, 1])


def load_set(folder: Path, mix: np.ndarray, song: str, label: str) -> tuple[StemSet, dict]:
    """Decode, align and gain-match one folder of stems; its own measurements."""
    paths = find_stems(folder, song)
    n = mix.shape[-1]
    raw: dict[str, np.ndarray] = {}
    for group, files in paths.items():
        for path in files:
            data = audio.decode(path)
            if group in raw:
                m = max(raw[group].shape[-1], data.shape[-1])
                data = audio.fit(raw[group], m) + audio.fit(data, m)
            raw[group] = data
    longest = max(g.shape[-1] for g in raw.values())
    summed = sum(audio.fit(g, longest) for g in raw.values())
    lag = find_lag(mix, summed)
    groups = {g: shift(x, lag, n) for g, x in raw.items()}
    total = sum(groups.values()).astype(np.float64)
    mix64 = mix.astype(np.float64)
    power = float(np.sum(total**2))
    gain = float(np.sum(mix64 * total) / power) if power > 0 else 1.0
    if gain <= 0:
        gain = 1.0  # nothing sensible to match (silence, or a polarity flip): leave it as it is
    groups = {g: (x * gain).astype(np.float32) for g, x in groups.items()}
    mix_energy = float(np.sum(mix64**2))
    stats = {
        "folder": str(folder),
        "files": {g: [p.name for p in paths[g]] for g in GROUPS if g in paths},
        "lag_ms": round(lag / SR * 1000, 1),
        "gain_db": round(20 * math.log10(gain), 2),
        "recon_db": energy_db(mix_energy, float(np.sum((mix64 - total * gain) ** 2))),
        "groups": {
            g: {
                "floor_db": floor_db(groups[g]),
                "level_db": energy_db(float(np.sum(groups[g].astype(np.float64) ** 2)), mix_energy),
            }
            for g in GROUPS
            if g in groups
        },
    }
    return StemSet(label, folder, stats["files"], groups), stats


def labels_for(folders: list[Path]) -> list[str]:
    names = [f.resolve().name or str(f) for f in folders]
    out = []
    for f, name in zip(folders, names, strict=True):
        out.append(f"{f.resolve().parent.name}/{name}" if names.count(name) > 1 else name)
    return out


def compare(mix_path: Path, folders: list[Path]) -> dict:
    mix = audio.decode(mix_path)
    song = mix_path.stem
    sets, report = [], {"mix": str(mix_path), "duration": round(mix.shape[-1] / SR, 1), "sets": {}}
    for folder, label in zip(folders, labels_for(folders), strict=True):
        s, stats = load_set(folder, mix, song, label)
        sets.append(s)
        report["sets"][label] = stats
    ref = sets[0]
    for s in sets[1:]:
        vs = {}
        for g in GROUPS:
            if g in ref.groups and g in s.groups:
                a, b = ref.groups[g].astype(np.float64), s.groups[g].astype(np.float64)
                vs[g] = {
                    "agreement_db": energy_db(float(np.sum(a**2)), float(np.sum((a - b) ** 2))),
                    "envelope_corr": envelope_corr(ref.groups[g], s.groups[g]),
                }
        report["sets"][s.label]["vs_first"] = vs
    report["reference"] = ref.label
    return report


# --------------------------------------------------------------------------- markdown


def _num(v, fmt: str = "{:.1f}", unit: str = "") -> str:
    if v is None:
        return "–"
    return fmt.format(v) + unit


def markdown(report: dict) -> str:
    sets = report["sets"]
    labels = list(sets)
    head = "| | " + " | ".join(f"`{name}`" for name in labels) + " |"
    rule = "| --- |" + " ---: |" * len(labels)
    lines = [
        f"# stemcut compare: {Path(report['mix']).name}",
        "",
        f"{report['duration']:g} s. Each set is aligned to the mix and gain-matched to it first.",
        "",
        head,
        rule,
        "| stems | "
        + " | ".join(
            ", ".join(f"{g}: {len(f)}" if len(f) > 1 else g for g, f in s["files"].items())
            for s in sets.values()
        )
        + " |",
        "| lag (ms) | " + " | ".join(_num(s["lag_ms"], "{:+.1f}") for s in sets.values()) + " |",
        "| gain (dB) | " + " | ".join(_num(s["gain_db"], "{:+.2f}") for s in sets.values()) + " |",
        "| mix reconstruction (dB) | " + " | ".join(_num(s["recon_db"]) for s in sets.values()) + " |",
    ]

    def table(title: str, note: str, cell) -> None:
        lines.extend(["", f"## {title}", "", note, "", head.replace("| |", "| group |", 1), rule])
        for g in GROUPS:
            lines.append(f"| {g} | " + " | ".join(cell(s, g) for s in sets.values()) + " |")

    table(
        "Floor (dB)",
        "Quietest 10% of 100 ms frames against the loudest 5%: lower is a cleaner silence (less bleed).",
        lambda s, g: _num(s["groups"].get(g, {}).get("floor_db")),
    )
    table(
        "Level (dB)",
        "Energy of the group against the mix's.",
        lambda s, g: _num(s["groups"].get(g, {}).get("level_db")),
    )
    if len(labels) > 1:
        first = f"`{report['reference']}`"
        table(
            f"Agreement with {first} (dB)",
            f"10·log10(|a|² / |a − b|²) with {first} as a: higher is closer (like SDR).",
            lambda s, g: "ref" if "vs_first" not in s else _num(s["vs_first"].get(g, {}).get("agreement_db")),
        )
        table(
            f"Envelope correlation with {first}",
            "Of the 100 ms RMS envelopes: 1 = the same dynamics.",
            lambda s, g: (
                "ref"
                if "vs_first" not in s
                else _num(s["vs_first"].get(g, {}).get("envelope_corr"), "{:.3f}")
            ),
        )
    return "\n".join(lines) + "\n"
