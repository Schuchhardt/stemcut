#!/usr/bin/env python3
"""Measure separation quality (SDR, dB, higher is better) against reference stems.

Each track is a folder in MUSDB18 layout:

    TRACKS_DIR/<track>/mixture.wav  vocals.wav  drums.wav  bass.wav  other.wav

Usage:
    python scripts/benchmark.py TRACKS_DIR                       # htdemucs
    python scripts/benchmark.py TRACKS_DIR --roformer
    python scripts/benchmark.py TRACKS_DIR --model htdemucs_ft --roformer

SDR here is the MDX-challenge "global" SDR: 10*log10(|s|^2 / |s - s_hat|^2),
averaged over tracks. `instrumental` is scored against drums+bass+other.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stemcut.pipeline import Options, Separator  # noqa: E402
from stemcut.report import Reporter  # noqa: E402

STEMS = ("vocals", "drums", "bass", "other")


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(ref.shape[0], est.shape[0])
    ref, est = ref[:n].astype(np.float64), est[:n].astype(np.float64)
    num = np.sum(ref**2) + 1e-8
    den = np.sum((ref - est) ** 2) + 1e-8
    return float(10 * np.log10(num / den))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", type=Path)
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--roformer", action="store_true")
    ap.add_argument("--shifts", type=int, default=1)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    tracks = sorted(p for p in args.tracks.iterdir() if (p / "mixture.wav").exists())
    if not tracks:
        print(f"no <track>/mixture.wav folders in {args.tracks}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as tmp:
        opts = Options(
            out_dir=Path(tmp),
            model=args.model,
            roformer=args.roformer,
            shifts=args.shifts,
            device=args.device,
            stems=",".join(STEMS) + ",instrumental",
            force=True,
        )
        sep = Separator(opts, Reporter())
        scores: dict[str, list[float]] = {s: [] for s in (*STEMS, "instrumental")}
        total_audio = total_time = 0.0
        for track in tracks:
            t0 = time.monotonic()
            result = sep.process(track / "mixture.wav", track.name)
            total_time += time.monotonic() - t0
            total_audio += result["duration"]
            refs = {s: sf.read(track / f"{s}.wav", dtype="float32")[0] for s in STEMS}
            refs["instrumental"] = refs["drums"] + refs["bass"] + refs["other"]
            row = []
            for name, ref in refs.items():
                est = sf.read(result["files"][name], dtype="float32")[0]
                scores[name].append(sdr(ref, est))
                row.append(f"{name} {scores[name][-1]:5.2f}")
            print(f"{track.name:<28} " + "  ".join(row), flush=True)

    label = (
        args.model
        + (" + roformer" if args.roformer else "")
        + (f" shifts={args.shifts}" if args.shifts != 1 else "")
    )
    means = "  ".join(f"{k} {np.mean(v):5.2f}" for k, v in scores.items())
    print(f"\n{label:<28} {means}")
    print(
        f"speed: {total_audio / total_time:.2f}x realtime on {sep.device} ({total_time:.0f}s for {total_audio:.0f}s of audio)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
