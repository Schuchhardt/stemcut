"""Key and BPM without splitting: `stemcut analyze`, and the analysis the split runs.

Both read the mix, so a song analyzed here, analyzed after a split or analyzed
during one gets the same key and tempo.
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import audio
from .errors import friendly_message
from .key import MAX_SECONDS as KEY_SECONDS
from .key import detect_key
from .tempo import MAX_SECONDS as TEMPO_SECONDS
from .tempo import detect_tempo

# the detectors read at most this much; a one-hour DJ mix is not decoded whole
DECODE_SECONDS = max(KEY_SECONDS, TEMPO_SECONDS)
LOW_TEMPO_CONFIDENCE = 0.2  # below it, GTZAN readings had the right pulse only 2/3 of the time
CSV_FIELDS = ("file", "key", "camelot", "key_score", "bpm", "bpm_confidence", "error")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def analyze(mix: np.ndarray, todo: frozenset[str], bpm_range: tuple[float, float] | None) -> dict:
    """Key and/or tempo of the mix, as their JSON dicts (None when nothing was found)."""
    found: dict = {}
    if "key" in todo:
        key = detect_key(mix, audio.SAMPLE_RATE)
        found["key"] = key.to_dict() if key else None
    if "bpm" in todo:
        tempo = detect_tempo(mix, audio.SAMPLE_RATE, bpm_range)
        found["tempo"] = tempo.to_dict() if tempo else None
    return found


def analyze_file(path: str, todo: tuple[str, ...], bpm_range: tuple[float, float] | None) -> dict:
    """One song: {"input", "key"?, "tempo"?, "seconds"}. Runs in a worker process."""
    started = time.monotonic()
    mix = audio.decode(Path(path), max_seconds=DECODE_SECONDS)
    found = analyze(mix, frozenset(todo), bpm_range)
    return {"input": path, **found, "seconds": round(time.monotonic() - started, 2)}


# --------------------------------------------------------------------------- output


class Output:
    """Human lines or JSON events on stdout, plus an optional CSV in input order."""

    def __init__(self, todo: frozenset[str], json_mode: bool, quiet: bool, csv_path: Path | None):
        self.todo, self.json, self.quiet, self.csv_path = todo, json_mode, quiet, csv_path
        self.rows: dict[str, dict] = {}

    def emit(self, **event) -> None:
        print(json.dumps(event, ensure_ascii=False), flush=True)

    def start(self, files: int, jobs: int) -> None:
        if self.json:
            self.emit(type="start", files=files, analyses=sorted(self.todo), jobs=jobs)

    def done(self, result: dict) -> None:
        self.rows[result["input"]] = result
        if self.json:
            self.emit(type="done", **result)
        elif not self.quiet:
            print(self.line(result), flush=True)

    def error(self, path: str, message: str) -> None:
        self.rows[path] = {"input": path, "error": message}
        if self.json:
            self.emit(type="error", input=path, message=message)
        else:
            print(f"✗ {Path(path).name}: {message}", file=sys.stderr, flush=True)

    def line(self, r: dict) -> str:
        cells = []
        if "key" in self.todo:
            key = r.get("key")
            cells.append(f"{key['camelot']:>3s}  {key['short']:<4s}" if key else "  -  -   ")
        if "bpm" in self.todo:
            tempo = r.get("tempo")
            if tempo:
                unsure = "?" if tempo["confidence"] < LOW_TEMPO_CONFIDENCE else " "
                cells.append(f"{tempo['bpm']:6.1f}{unsure}BPM")
            else:
                cells.append("     - BPM")
        return "  ".join(cells) + f"  {Path(r['input']).name}"

    def summary(self, ok: int, failed: int, seconds: float, interrupted: bool = False) -> None:
        if self.json:
            self.emit(type="summary", ok=ok, failed=failed, seconds=round(seconds, 1))
        elif not self.quiet or failed:
            from .report import fmt_seconds

            text = f"\nAnalyzed {ok} song{'s' if ok != 1 else ''} in {fmt_seconds(seconds)}"
            text += f", {failed} failed" if failed else ""
            text += " (interrupted)" if interrupted else ""
            print(text, file=sys.stderr)
            if (
                "bpm" in self.todo
                and not self.quiet
                and any(
                    (r.get("tempo") or {}).get("confidence", 1.0) < LOW_TEMPO_CONFIDENCE
                    for r in self.rows.values()
                )
            ):
                print("? = weak pulse: check that BPM by ear", file=sys.stderr)

    def write_csv(self, order: list[str]) -> None:
        if self.csv_path is None:
            return
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_name(f".{self.csv_path.name}.part")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, CSV_FIELDS)
            w.writeheader()
            for path in order:
                r = self.rows.get(path)
                if r is None:
                    continue
                key, tempo = r.get("key") or {}, r.get("tempo") or {}
                w.writerow(
                    {
                        "file": path,
                        "key": key.get("short", ""),
                        "camelot": key.get("camelot", ""),
                        "key_score": key.get("score", ""),
                        "bpm": tempo.get("bpm", ""),
                        "bpm_confidence": tempo.get("confidence", ""),
                        "error": r.get("error", ""),
                    }
                )
        os.replace(tmp, self.csv_path)


# --------------------------------------------------------------------------- run


def run(
    inputs: list[Path],
    todo: frozenset[str],
    bpm_range: tuple[float, float] | None,
    jobs: int,
    out: Output,
) -> tuple[int, int]:
    """Analyze every input, `jobs` at a time. Returns (ok, failed)."""
    paths = [str(p) for p in inputs]
    jobs = max(1, min(jobs, len(paths)))
    out.start(len(paths), jobs)
    started = time.monotonic()
    ok = failed = 0
    interrupted = False

    def collect(path: str, result: dict | None, error: BaseException | None) -> None:
        nonlocal ok, failed
        if error is None:
            ok += 1
            out.done(result)
        else:
            failed += 1
            out.error(path, friendly_message(error))

    try:
        if jobs == 1:
            for path in paths:
                try:
                    result = analyze_file(path, tuple(sorted(todo)), bpm_range)
                except KeyboardInterrupt:
                    raise
                except Exception as e:  # noqa: BLE001 - one bad file must not stop the batch
                    collect(path, None, e)
                else:
                    collect(path, result, None)
        else:
            _run_pool(paths, todo, bpm_range, jobs, collect)
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        out.write_csv(paths)
        out.summary(ok, failed, time.monotonic() - started, interrupted)
    return ok, failed


def _run_pool(paths, todo, bpm_range, jobs, collect) -> None:
    # one BLAS thread per worker: the workers already use every core. The pool starts
    # workers on demand, so the variables stay set while it lives ("spawn" re-imports
    # numpy in each worker, on every platform alike)
    saved = {v: os.environ.get(v) for v in THREAD_VARS}
    os.environ.update({v: "1" for v in THREAD_VARS})
    pool = ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"))
    args = (tuple(sorted(todo)), bpm_range)
    pending: dict[Future, str] = {}
    queue = iter(paths)
    try:
        # a few songs in flight at a time: a 10 000-file library does not queue 10 000
        # futures up front, and Ctrl-C stops quickly
        for path in queue:
            pending[pool.submit(analyze_file, path, *args)] = path
            if len(pending) >= 2 * jobs:
                break
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                path = pending.pop(fut)
                error = fut.exception()
                collect(path, None if error else fut.result(), error)
                nxt = next(queue, None)
                if nxt is not None:
                    pending[pool.submit(analyze_file, nxt, *args)] = nxt
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    finally:
        for v, value in saved.items():
            if value is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = value
