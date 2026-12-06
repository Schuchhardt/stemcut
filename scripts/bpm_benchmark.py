#!/usr/bin/env python3
"""Measure BPM accuracy on GTZAN against the GTZAN-Rhythm tempo annotations.

    pip install pandas pyarrow            # to read the annotations
    python scripts/bpm_benchmark.py GENRES_DIR ANNOTATIONS.parquet
    python scripts/bpm_benchmark.py GENRES_DIR ANNOTATIONS.parquet --drums 10   # + htdemucs drums
    python scripts/bpm_benchmark.py GENRES_DIR ANNOTATIONS.parquet --librosa    # + librosa baseline

GENRES_DIR is GTZAN's genres/ folder (huggingface.co/datasets/marsyas/gtzan);
ANNOTATIONS is the GTZAN-Bind parquet (huggingface.co/datasets/seungheondoh/gtzan-bind),
whose tempo_mean comes from the GTZAN-Rhythm beat annotations.

Accuracy1: within 4% of the annotated tempo. Accuracy2: the same, also accepting
x2, x3, x1/2 and x1/3 (right pulse, other metrical level).
--drums N separates the first N clips of each genre with htdemucs and also scores
the tempo read from the separated drums, and from whichever of mix and drums has
the clearer pulse (stemcut reads the mix: neither scored better).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stemcut import audio  # noqa: E402
from stemcut.tempo import detect_tempo  # noqa: E402

FACTORS = (1.0, 2.0, 3.0, 0.5, 1.0 / 3.0)


def accuracy(est: float, ref: float) -> tuple[bool, bool]:
    def hit(f: float) -> bool:
        return abs(est * f - ref) <= 0.04 * ref

    return hit(1.0), any(hit(f) for f in FACTORS)


def load_truth(path: Path) -> dict[str, float]:
    import pandas as pd

    df = pd.read_parquet(path)
    return {str(r.track_id): float(r.tempo_mean) for r in df.itertuples()}


def table(results: dict[str, dict[str, float]], truth: dict[str, float]) -> None:
    names = list(results)
    ids = sorted(set.intersection(*(set(r) for r in results.values())))
    genres = sorted({i.split(".")[0] for i in ids})
    print(f"\n{'':12s}" + "".join(f"{n:>22s}" for n in names))
    for group in [*genres, "all"]:
        members = [i for i in ids if group == "all" or i.startswith(group + ".")]
        cells = []
        for n in names:
            hits = np.array([accuracy(results[n][i], truth[i]) for i in members])
            cells.append(f"{hits[:, 0].mean() * 100:6.1f}% /{hits[:, 1].mean() * 100:6.1f}%")
        print(f"{group:12s}" + "".join(f"{c:>22s}" for c in cells) + f"   n={len(members)}")
    print("(Accuracy1 / Accuracy2)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("genres", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument(
        "--drums", type=int, default=0, metavar="N", help="also score separated drums, N clips/genre"
    )
    p.add_argument("--librosa", action="store_true", help="also score librosa.feature.tempo")
    args = p.parse_args()

    truth = load_truth(args.annotations)
    files = sorted(f for f in args.genres.glob("*/*.wav") if not f.name.startswith("."))
    subset = set()
    if args.drums:
        for genre in sorted({f.parent for f in files}):
            subset |= set(sorted(genre.glob("*.wav"))[: args.drums])
        from stemcut.engines.demucs_engine import DemucsEngine

        engine = DemucsEngine("htdemucs", "cpu")
        engine.load()

    results: dict[str, dict[str, float]] = {"stemcut": {}}
    if args.drums:
        results["stemcut drums"] = {}
        results["clearer pulse"] = {}
    if args.librosa:
        import librosa

        results["librosa"] = {}

    started = time.monotonic()
    for i, f in enumerate(files, 1):
        if f.stem not in truth:
            continue
        try:
            mix = audio.decode(f)
        except Exception as e:  # noqa: BLE001 - GTZAN ships one unreadable clip (jazz.00054)
            print(f"skip {f.name}: {e}", file=sys.stderr)
            continue
        found = detect_tempo(mix, audio.SAMPLE_RATE)
        results["stemcut"][f.stem] = found.bpm if found else 0.0
        if args.librosa:
            y, sr = librosa.load(f, sr=22050)
            results["librosa"][f.stem] = float(librosa.feature.tempo(y=y, sr=sr)[0])
        if f in subset:
            drums = engine.separate(mix, {"drums"}, lambda _: None)["drums"]
            on_drums = detect_tempo(drums, audio.SAMPLE_RATE)
            results["stemcut drums"][f.stem] = on_drums.bpm if on_drums else 0.0
            clearer = max((t for t in (found, on_drums) if t), key=lambda t: t.confidence, default=None)
            results["clearer pulse"][f.stem] = clearer.bpm if clearer else 0.0
        if i % 100 == 0:
            print(f"{i}/{len(files)}  {time.monotonic() - started:.0f}s", file=sys.stderr)

    table({k: v for k, v in results.items() if k not in ("stemcut drums", "clearer pulse")}, truth)
    if args.drums:
        table(results, truth)  # only the separated subset: the clips every column scored
    return 0


if __name__ == "__main__":
    sys.exit(main())
