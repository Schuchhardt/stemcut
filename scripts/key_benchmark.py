#!/usr/bin/env python3
"""Measure key accuracy on GTZAN against the GTZAN-Bind key annotations.

    pip install pandas pyarrow            # to read the annotations
    python scripts/key_benchmark.py GENRES_DIR ANNOTATIONS.parquet

GENRES_DIR is GTZAN's genres/ folder (huggingface.co/datasets/marsyas/gtzan);
ANNOTATIONS is the GTZAN-Bind parquet (huggingface.co/datasets/seungheondoh/gtzan-bind),
which has a key for 837 of the clips.

exact: tonic and mode right. MIREX score: 1 exact, 0.5 a fifth away (same mode),
0.3 relative major/minor, 0.2 parallel major/minor, 0 otherwise, averaged.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stemcut import audio  # noqa: E402
from stemcut.key import detect_key  # noqa: E402

PITCH_CLASSES = {
    n: i for i, n in enumerate(["c", "c#", "d", "d#", "e", "f", "f#", "g", "g#", "a", "a#", "b"])
}


def load_truth(path: Path) -> dict[str, tuple[int, str]]:
    import pandas as pd

    truth = {}
    for r in pd.read_parquet(path).itertuples():
        if r.key:  # "minor a", "major c#"
            mode, tonic = r.key.split()
            truth[str(r.track_id)] = (PITCH_CLASSES[tonic], mode)
    return truth


def category(est: tuple[int, str], ref: tuple[int, str]) -> str:
    (t, m), (rt, rm) = est, ref
    if (t, m) == (rt, rm):
        return "exact"
    if m == rm and (t - rt) % 12 == 7:
        return "fifth up"
    if m == rm and (t - rt) % 12 == 5:
        return "fifth down"
    if m != rm and (t - rt) % 12 == (9 if m == "minor" else 3):
        return "relative"
    if m != rm and t == rt:
        return "parallel"
    return "other"


MIREX = {"exact": 1.0, "fifth up": 0.5, "fifth down": 0.5, "relative": 0.3, "parallel": 0.2, "other": 0.0}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("genres", type=Path)
    p.add_argument("annotations", type=Path)
    args = p.parse_args()

    truth = load_truth(args.annotations)
    files = sorted(f for f in args.genres.glob("*/*.wav") if not f.name.startswith(".") and f.stem in truth)
    results: dict[str, str] = {}
    started = time.monotonic()
    for i, f in enumerate(files, 1):
        try:
            mix = audio.decode(f)
        except Exception as e:  # noqa: BLE001 - GTZAN ships one unreadable clip (jazz.00054)
            print(f"skip {f.name}: {e}", file=sys.stderr)
            continue
        key = detect_key(mix, audio.SAMPLE_RATE)
        results[f.stem] = category((key.tonic, key.mode), truth[f.stem]) if key else "other"
        if i % 100 == 0:
            print(f"{i}/{len(files)}  {time.monotonic() - started:.0f}s", file=sys.stderr)

    print(f"\n{'':10s}{'n':>5s}{'exact':>8s}{'MIREX':>8s}")
    genres = sorted({i.split(".")[0] for i in results})
    for group in [*genres, "all"]:
        cats = [c for i, c in results.items() if group == "all" or i.startswith(group + ".")]
        exact = np.mean([c == "exact" for c in cats]) * 100
        score = np.mean([MIREX[c] for c in cats])
        print(f"{group:10s}{len(cats):5d}{exact:7.1f}%{score:8.3f}")
    counts = collections.Counter(results.values())
    print("\n" + "  ".join(f"{k} {counts[k] / len(results) * 100:.1f}%" for k in MIREX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
