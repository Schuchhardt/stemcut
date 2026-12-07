#!/usr/bin/env python3
"""Measure key and BPM accuracy on electronic dance music: the GiantSteps datasets.

    git clone https://github.com/GiantSteps/giantsteps-key-dataset
    git clone https://github.com/GiantSteps/giantsteps-tempo-dataset
    (cd giantsteps-key-dataset && ./audio_dl.sh)      # 604 two-minute Beatport previews
    (cd giantsteps-tempo-dataset && ./audio_dl.sh)    # 664 more
    python scripts/giantsteps_benchmark.py key giantsteps-key-dataset
    python scripts/giantsteps_benchmark.py tempo giantsteps-tempo-dataset --librosa

It runs the same code as `stemcut analyze`. Key: exact and MIREX score (see
key_benchmark.py). Tempo: Accuracy1 (within 4%) and Accuracy2 (also x2, x3, x1/2, x1/3)
against the original annotations (Knees et al. 2015: Beatport's BPM) and the corrected
v2 (Schreiber & Mueller 2018: the metrical level fixed by listeners, in whole BPM); the
precision of the readings at the right level, against Beatport's BPM, which for most
tracks is the producer's exact tempo; and how the misses relate to the tempo.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bpm_benchmark import accuracy  # noqa: E402
from key_benchmark import MIREX, category  # noqa: E402

from stemcut import analysis  # noqa: E402

NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def parse_key(text: str) -> tuple[int, str] | None:
    """'Eb minor' -> (3, 'minor')."""
    parts = text.split()
    if len(parts) != 2 or parts[1] not in ("major", "minor") or parts[0][0] not in NOTES:
        return None
    tonic = NOTES[parts[0][0]] + parts[0][1:].count("#") - parts[0][1:].count("b")
    return tonic % 12, parts[1]


def track_id(audio: Path | str) -> str:
    """'.../1004923.LOFI.mp3' -> '1004923'."""
    return Path(audio).name.split(".")[0]


def audio_files(folder: Path, ids) -> list[Path]:
    files = sorted(f for f in folder.glob("*.mp3") if track_id(f) in ids)
    if not files:
        sys.exit(f"no annotated mp3 files in {folder} (run the dataset's audio_dl.sh, or pass --audio)")
    return files


def read_annotations(folder: Path, suffix: str) -> dict[str, str]:
    return {f.name[: -len(suffix)]: f.read_text().strip() for f in folder.glob(f"*{suffix}")}


def analyze_all(files: list[Path], todo: frozenset[str], jobs: int) -> dict[str, dict]:
    out = analysis.Output(todo, json_mode=False, quiet=True, csv_path=None)
    analysis.run(files, todo, None, jobs, out)
    return {track_id(p): r for p, r in out.rows.items()}


def table(rows: list[tuple[str, list[float]]], header: list[str]) -> None:
    print(f"\n{'':22s}{'n':>5s}" + "".join(f"{h:>16s}" for h in header))
    for name, values in rows:
        n, cells = values[0], values[1:]
        print(f"{name:22s}{int(n):5d}" + "".join(f"{c:>16s}" for c in cells))


def by_genre(ids: list[str], genres: dict[str, str], top: int = 8) -> list[tuple[str, list[str]]]:
    counts = collections.Counter(genres.get(i, "?") for i in ids)
    groups = [(g, [i for i in ids if genres.get(i, "?") == g]) for g, _ in counts.most_common(top)]
    return [("all", ids), *groups]


def bench_key(root: Path, audio_dir: Path, jobs: int) -> None:
    truth = {k: parse_key(v) for k, v in read_annotations(root / "annotations" / "key", ".LOFI.key").items()}
    truth = {k: v for k, v in truth.items() if v}
    genres = read_annotations(root / "annotations" / "genre", ".LOFI.genre")
    files = audio_files(audio_dir, truth)
    results = analyze_all(files, frozenset({"key"}), jobs)
    cats = {}
    for i, r in results.items():
        key = r.get("key")
        cats[i] = category((key["tonic"], key["mode"]), truth[i]) if key else "other"
    rows = []
    for name, ids in by_genre(sorted(cats), genres):
        c = [cats[i] for i in ids]
        exact = np.mean([x == "exact" for x in c]) * 100
        rows.append((name, [len(c), f"{exact:.1f}%", f"{np.mean([MIREX[x] for x in c]):.3f}"]))
    table(rows, ["exact", "MIREX"])
    counts = collections.Counter(cats.values())
    print("\n" + "  ".join(f"{k} {counts[k] / len(cats) * 100:.1f}%" for k in MIREX))
    _calibration(
        [(results[i]["key"]["score"], cats[i] == "exact") for i in cats if results[i].get("key")], "key score"
    )


RELATIONS = (("x1", 1.0), ("x1/2", 0.5), ("x2", 2.0), ("x2/3", 2 / 3), ("x4/3", 4 / 3), ("x3/2", 1.5))


def relation(est: float, ref: float) -> str:
    """How a reading relates to the tempo: 'x2/3' is 116 for 174."""
    for name, f in RELATIONS:
        if abs(est - ref * f) <= 0.04 * ref * f:
            return name
    return "other"


def bench_tempo(root: Path, audio_dir: Path, jobs: int, with_librosa: bool) -> None:
    v1 = {k: float(v) for k, v in read_annotations(root / "annotations" / "tempo", ".LOFI.bpm").items()}
    v2 = {k: float(v) for k, v in read_annotations(root / "annotations_v2" / "tempo", ".LOFI.bpm").items()}
    genres = read_annotations(root / "annotations" / "genre", ".LOFI.genre")
    files = audio_files(audio_dir, v1)
    results = analyze_all(files, frozenset({"bpm"}), jobs)
    est = {i: (r.get("tempo") or {}).get("bpm", 0.0) for i, r in results.items()}
    conf = {i: (r.get("tempo") or {}).get("confidence", 0.0) for i, r in results.items()}
    columns = {"stemcut": est}
    if with_librosa:
        import librosa

        lib = {}
        for f in files:
            y, sr = librosa.load(f, sr=22050)
            lib[track_id(f)] = float(librosa.feature.tempo(y=y, sr=sr)[0])
        columns["librosa"] = lib

    for label, truth in (("v1 (Knees et al. 2015)", v1), ("v2 (Schreiber & Mueller 2018)", v2)):
        ids = sorted(i for i in est if truth.get(i, 0.0) > 0)
        print(f"\n== annotations {label}: Accuracy1 / Accuracy2")
        rows = []
        for name, group in by_genre(ids, genres):
            cells = []
            for values in columns.values():
                hits = np.array([accuracy(values[i], truth[i]) for i in group])
                cells.append(f"{hits[:, 0].mean() * 100:.1f} / {hits[:, 1].mean() * 100:.1f}")
            rows.append((name, [len(group), *cells]))
        table(rows, list(columns))

    print("\n== precision: readings within 4% of Beatport's BPM (v1) that are within 0.1 / 0.5 BPM")
    for name, values in columns.items():
        d = np.array(
            [abs(values[i] - v1[i]) for i in est if v1.get(i, 0.0) > 0 and accuracy(values[i], v1[i])[0]]
        )
        print(
            f"  {name:10s} n={d.size:4d}  {np.mean(d <= 0.1) * 100:5.1f}% / {np.mean(d <= 0.5) * 100:5.1f}%"
        )

    print("\n== the reading against v2 (x2/3: 116 for 174)")
    for name, values in columns.items():
        ids = [i for i in est if v2.get(i, 0.0) > 0]
        counts = collections.Counter(relation(values[i], v2[i]) for i in ids)
        print(
            f"  {name:10s} "
            + "  ".join(f"{k} {counts[k] / len(ids) * 100:.1f}%" for k, _ in (*RELATIONS, ("other", 0)))
        )

    ids = sorted(i for i in est if v2.get(i, 0.0) > 0)
    _calibration([(conf[i], accuracy(est[i], v2[i])[1]) for i in ids], "BPM confidence (Accuracy2, v2)")


def _calibration(pairs: list[tuple[float, bool]], label: str) -> None:
    """How often the reading is right, by its own score: is the score worth showing?"""
    if not pairs:
        return
    scores = np.array([p[0] for p in pairs])
    right = np.array([p[1] for p in pairs])
    edges = np.quantile(scores, [0, 0.25, 0.5, 0.75, 1.0])
    print(f"\n{label} quartiles -> share right:")
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (scores >= lo) & (scores <= hi)
        print(f"  {lo:5.2f}-{hi:5.2f}: {right[m].mean() * 100:5.1f}%  (n={m.sum()})")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("key", "tempo"))
    p.add_argument("dataset", type=Path, help="a giantsteps-key-dataset or giantsteps-tempo-dataset checkout")
    p.add_argument("--audio", type=Path, help="folder with the mp3 files (default: DATASET/audio)")
    p.add_argument("-j", "--jobs", type=int, default=4)
    p.add_argument("--librosa", action="store_true", help="tempo: also score librosa.feature.tempo")
    args = p.parse_args()
    audio_dir = args.audio or args.dataset / "audio"
    if args.task == "key":
        bench_key(args.dataset, audio_dir, args.jobs)
    else:
        bench_tempo(args.dataset, audio_dir, args.jobs, args.librosa)
    return 0


if __name__ == "__main__":
    sys.exit(main())
