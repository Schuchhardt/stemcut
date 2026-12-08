#!/usr/bin/env python3
"""Measure separation quality against reference stems: SDR per stem and mix reconstruction.

Each track is a folder in MUSDB18-HQ layout (the 50 tracks of its test split are the
standard benchmark):

    TRACKS_DIR/<track>/mixture.wav  vocals.wav  drums.wav  bass.wav  other.wav

Usage:
    python scripts/benchmark.py MUSDB18HQ/test                        # htdemucs, whole tracks
    python scripts/benchmark.py MUSDB18HQ/test --roformer --excerpt 30
    python scripts/benchmark.py MUSDB18HQ/test --model htdemucs_ft --roformer --cache ~/.cache/stemcut-bench
    python scripts/benchmark.py MUSDB18HQ/test --roformer --excerpt 60 --limit 5 --batch-size 2   # speed

SDR is the MDX-challenge "global" SDR of each track, 10*log10(|s|^2 / |s - s_hat|^2),
then the mean (and median) over tracks; a stem whose reference is silent in the scored
excerpt (50 dB under the mix) is left out for that track. `instrumental` (mix minus
vocals) is scored against drums+bass+other, only where there are vocals: without them
it is the whole mix, and its SDR (30-50 dB) would only measure how little leaks into
the vocals. `recon` is how well the stems add up to the mix,
10*log10(|mix|^2 / |mix - sum|^2): above ~100 dB they sum to it to float precision.

One separation is scored with every --consistency mode asked for (default: all three;
`auto` is `other` with htdemucs_6s and `wiener` otherwise; vocals are never changed),
and with --roformer the same Demucs pass is also scored without RoFormer, at no extra
cost. --cache keeps the models' raw stems, so a long run can be resumed and scored
again without separating anything. The speed of each engine (seconds of audio per
second of compute) is printed at the end, cache hits left out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stemcut import consistency  # noqa: E402
from stemcut.audio import SAMPLE_RATE  # noqa: E402
from stemcut.engines import DEMUCS_MODELS  # noqa: E402
from stemcut.pipeline import Options, Separator  # noqa: E402
from stemcut.report import Reporter  # noqa: E402

STEMS = ("vocals", "drums", "bass", "other")
SILENT = 1e-5  # -50 dB
SCORED = (*STEMS, "instrumental")


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref, est = ref.astype(np.float64), est.astype(np.float64)
    num = np.sum(ref**2) + 1e-8
    den = np.sum((ref - est) ** 2) + 1e-8
    return float(10 * np.log10(num / den))


def load(path: Path, start: int, length: int | None) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True, start=start, frames=length or -1)
    if sr != SAMPLE_RATE:
        raise SystemExit(f"{path}: {sr} Hz; the references must be at {SAMPLE_RATE} Hz")
    return np.ascontiguousarray(data.T)


def window(track: Path, excerpt: float | None) -> tuple[int, int | None]:
    """The centered excerpt to score, or the whole track."""
    if not excerpt:
        return 0, None
    total = sf.info(track / "mixture.wav").frames
    length = min(total, int(excerpt * SAMPLE_RATE))
    return (total - length) // 2, length


# engine -> [seconds of audio separated, seconds it took], cache hits left out
TIMING: dict[str, list[float]] = {}


def cached(folder: Path | None, engine: str, seconds: float, compute) -> tuple[dict[str, np.ndarray], bool]:
    """An engine's stems for one track, from the cache when they are there."""
    if folder and (folder / "done").exists():
        return {p.stem: np.load(p) for p in sorted(folder.glob("*.npy"))}, True
    t0 = time.monotonic()
    raw = compute()
    spent = TIMING.setdefault(engine, [0.0, 0.0])
    spent[0] += seconds
    spent[1] += time.monotonic() - t0
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in raw.items():
            np.save(folder / f"{name}.npy", data.astype(np.float32, copy=False))
        (folder / "done").write_text("")
    return raw, False


def separate(sep: Separator, mix: np.ndarray, roformer: bool, cache: Path | None) -> tuple[dict, bool]:
    """Every Demucs stem, plus the RoFormer vocals as "roformer_vocals". Each engine is
    cached on its own, so a RoFormer pass serves every Demucs model."""
    opts, rep = sep.opts, sep.rep
    seconds = mix.shape[-1] / SAMPLE_RATE
    demucs, hit = cached(
        cache / f"{opts.model}-s{opts.shifts}" if cache else None,
        opts.model,
        seconds,
        lambda: sep._demucs_engine().separate(
            mix, set(DEMUCS_MODELS[opts.model].stems), rep.progress, opts.shifts
        ),
    )
    if roformer:
        vocals, hit_r = cached(
            cache / "roformer" if cache else None,
            "roformer",
            seconds,
            lambda: {"vocals": sep._roformer_engine().separate(mix, rep.progress)},
        )
        demucs["roformer_vocals"], hit = vocals["vocals"], hit and hit_r
    return demucs, hit


def silent(ref: np.ndarray, mix: np.ndarray) -> bool:
    """A reference stem 50 dB under the mix (no drums in this excerpt, ...): its SDR would
    only measure how little the estimate leaks, around -60 dB, and swamp the mean."""
    return float(np.sum(ref.astype(np.float64) ** 2)) < SILENT * float(np.sum(mix.astype(np.float64) ** 2))


def score(
    mix: np.ndarray, refs: dict[str, np.ndarray], stems: dict[str, np.ndarray]
) -> dict[str, float | None]:
    """SDR of each reference stem (None where the reference is silent, and instrumental
    where the vocals are); with htdemucs_6s, `other` is other + guitar + piano."""
    est = {s: stems[s] for s in ("vocals", "drums", "bass")}
    est["other"] = sum(a for name, a in stems.items() if name not in est)
    est["instrumental"] = mix - stems["vocals"]
    row: dict[str, float | None] = {
        name: None if silent(refs[name], mix) else sdr(refs[name], est[name]) for name in SCORED
    }
    if row["vocals"] is None:
        row["instrumental"] = None
    total = sum(a.astype(np.float64) for a in stems.values())
    row["recon"] = min(150.0, -consistency.residual_db(mix, total))  # 150: equal to float precision
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", type=Path)
    ap.add_argument("--model", default="htdemucs", choices=list(DEMUCS_MODELS))
    ap.add_argument("--roformer", action="store_true")
    ap.add_argument("--shifts", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, metavar="N", help="RoFormer chunks per pass (default: auto)")
    ap.add_argument(
        "--consistency",
        default="off,other,wiener",
        help="modes to score, comma separated (default: off,other,wiener)",
    )
    ap.add_argument("--excerpt", type=float, metavar="S", help="score a centered S-second excerpt per track")
    ap.add_argument("--limit", type=int, metavar="N", help="only the first N tracks")
    ap.add_argument("--every", type=int, default=1, metavar="K", help="only every K-th track (default: all)")
    ap.add_argument("--cache", type=Path, metavar="DIR", help="keep raw stems here (resume, rescore)")
    ap.add_argument("--json", type=Path, metavar="FILE", help="write per-track scores as JSON")
    args = ap.parse_args()
    modes = [m.strip() for m in args.consistency.split(",") if m.strip()]
    if not modes or any(m not in consistency.MODES for m in modes):
        ap.error(f"--consistency: choose from {', '.join(consistency.MODES)}")

    tracks = sorted(p for p in args.tracks.iterdir() if (p / "mixture.wav").exists())
    tracks = tracks[:: max(1, args.every)][: args.limit]
    if not tracks:
        print(f"no <track>/mixture.wav folders in {args.tracks}", file=sys.stderr)
        return 2

    opts = Options(
        model=args.model,
        roformer=args.roformer,
        shifts=args.shifts,
        device=args.device,
        batch_size=args.batch_size,
    )
    sep = Separator(opts, Reporter())
    systems = [("", False)] + ([("+ roformer", True)] if args.roformer else [])
    span = f"excerpt-{args.excerpt:g}" if args.excerpt else "full"
    results: dict[str, dict[str, dict[str, float]]] = {}
    for track in tracks:
        start, length = window(track, args.excerpt)
        mix = load(track / "mixture.wav", start, length)
        refs = {s: load(track / f"{s}.wav", start, length) for s in STEMS}
        refs["instrumental"] = refs["drums"] + refs["bass"] + refs["other"]
        folder = args.cache / span / track.name if args.cache else None
        raw, _ = separate(sep, mix, args.roformer, folder)
        for label, use_roformer in systems:
            stems = {s: raw[s] for s in DEMUCS_MODELS[args.model].stems}
            if use_roformer:
                stems["vocals"] = raw["roformer_vocals"]
            for mode in modes:
                fixed, _ = consistency.apply(
                    mix, stems, consistency.resolve(mode, args.model), consistency.LOCKED
                )
                name = " ".join(x for x in (args.model, label, f"[{mode}]") if x)
                results.setdefault(name, {})[track.name] = score(mix, refs, fixed)
        line = "  ".join(
            f"{k} {v:5.2f}" if v is not None else f"{k}   -  "
            for k, v in results[name][track.name].items()
            if k != "recon"
        )
        print(f"{track.name[:34]:<34} {line}", flush=True)

    width = max(len(n) for n in results)
    print(f"\n{'':<{width}}  " + "  ".join(f"{s:>12}" for s in (*SCORED, "recon")))
    for name, per_track in results.items():
        cells = []
        for metric in (*SCORED, "recon"):
            values = [row[metric] for row in per_track.values() if row[metric] is not None]
            cells.append(
                f"{statistics.mean(values):5.2f} ({statistics.median(values):5.2f})" if values else "-"
            )
        print(f"{name:<{width}}  " + "  ".join(f"{c:>12}" for c in cells))
    print(
        "mean (median) over",
        len(tracks),
        "tracks" + (f", {args.excerpt:g} s excerpts" if args.excerpt else ""),
    )
    first = next(iter(results.values()))
    skipped = {m: sum(row[m] is None for row in first.values()) for m in SCORED}
    if any(skipped.values()):
        print(
            "silent references left out: "
            + ", ".join(f"{m} in {k} track{'s' if k > 1 else ''}" for m, k in skipped.items() if k)
        )
    for engine, (audio_s, spent) in TIMING.items():
        batch = f", batch {sep._roformer.batch_size}" if engine == "roformer" and sep._roformer else ""
        print(
            f"speed {engine}: {audio_s / spent:.2f}x realtime on {sep.device}{batch} "
            f"({spent:.0f}s for {audio_s:.0f}s of audio)"
        )
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
