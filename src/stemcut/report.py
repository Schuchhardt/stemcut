"""Progress reporting: human (stderr, progress bars) or JSON lines (stdout).

The JSON protocol mirrors StemKit's python<->electron events, so stemcut can be
driven from scripts, n8n, a web backend or an agent:

  {"type":"start","files":2,"model":"htdemucs","roformer":false,"device":"cpu",...}
  {"type":"file","index":1,"total":2,"input":"song.mp3"}
  {"type":"info","message":"downloading htdemucs (81 MB, one time)"}
  {"type":"progress","stage":"stems","pct":42}
  {"type":"stem","name":"vocals","path":"stems/song/vocals.wav"}
  {"type":"done","input":"song.mp3","out_dir":"stems/song","files":{...},"key":{...},"tempo":{"bpm":128.0,...},"seconds":31.2,"split":true}
  {"type":"skipped","input":"other.mp3","out_dir":"stems/other","reason":"already split"}
  {"type":"error","input":"bad.mp3","message":"..."}
  {"type":"summary","ok":1,"analyzed":0,"skipped":1,"failed":0,"seconds":40.1}

"split": false on a done event means the stems were already there and only the
key/BPM was added; "analyzed" counts those among "ok".
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def fmt_seconds(s: float) -> str:
    s = int(round(s))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


class Reporter:
    def start(self, info: dict) -> None: ...
    def file_start(self, index: int, total: int, path: Path) -> None: ...
    def stage(self, stage: str, label: str) -> None: ...
    def progress(self, frac: float) -> None: ...
    def stage_end(self) -> None: ...
    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...
    def stem(self, name: str, path: Path) -> None: ...
    def file_done(self, result: dict) -> None: ...
    def file_skipped(self, path: Path, out_dir: Path) -> None: ...
    def file_error(self, path: Path, message: str) -> None: ...
    def summary(self, ok: int, skipped: int, failed: int, seconds: float, analyzed: int = 0) -> None: ...


class JsonReporter(Reporter):
    def __init__(self, stream=None):
        self.stream = stream or sys.stdout
        self._stage = None
        self._last_pct = -1
        self._last_t = 0.0

    def emit(self, **event) -> None:
        self.stream.write(json.dumps(event) + "\n")  # ascii-escaped: valid in any console encoding
        self.stream.flush()

    def start(self, info):
        self.emit(type="start", **info)

    def file_start(self, index, total, path):
        self.emit(type="file", index=index, total=total, input=str(path))

    def stage(self, stage, label):
        self._stage, self._last_pct, self._last_t = stage, -1, 0.0
        self.emit(type="progress", stage=stage, pct=0, message=label)

    def progress(self, frac):
        pct = int(frac * 100)
        now = time.monotonic()
        if pct != self._last_pct and (now - self._last_t >= 0.5 or pct >= 100):
            self._last_pct, self._last_t = pct, now
            self.emit(type="progress", stage=self._stage, pct=pct)

    def info(self, message):
        self.emit(type="info", message=message)

    def warn(self, message):
        self.emit(type="warning", message=message)

    def stem(self, name, path):
        self.emit(type="stem", name=name, path=str(path))

    def file_done(self, result):
        self.emit(type="done", **result)

    def file_skipped(self, path, out_dir):
        self.emit(type="skipped", input=str(path), out_dir=str(out_dir), reason="already split")

    def file_error(self, path, message):
        self.emit(type="error", input=str(path), message=message)

    def summary(self, ok, skipped, failed, seconds, analyzed=0):
        self.emit(
            type="summary",
            ok=ok,
            analyzed=analyzed,
            skipped=skipped,
            failed=failed,
            seconds=round(seconds, 1),
        )


class HumanReporter(Reporter):
    """Bars on a TTY, plain lines otherwise (logs, CI)."""

    def __init__(self, stream=None, quiet: bool = False):
        self.stream = stream or sys.stderr
        self.quiet = quiet
        self.tty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self._bar = None
        self._label = ""
        self._t0 = 0.0

    def _print(self, text: str) -> None:
        if self._bar is not None:
            self._bar.write(text, file=self.stream)
        else:
            print(text, file=self.stream, flush=True)

    def start(self, info):
        if self.quiet:
            return
        engine = info["model"] + (" + roformer vocals" if info.get("roformer") else "")
        self._print(
            f"stemcut · {engine} · {info['device']} · {info['format']} · "
            f"{info['files']} file{'s' if info['files'] != 1 else ''} -> {info['out']}"
        )

    def file_start(self, index, total, path):
        if not self.quiet:
            self._print(f"\n[{index}/{total}] {path.name}")

    def stage(self, stage, label):
        self.stage_end()
        self._label, self._t0 = label, time.monotonic()
        if self.quiet:
            return
        if self.tty:
            from tqdm import tqdm

            self._bar = tqdm(
                total=100,
                file=self.stream,
                leave=False,
                dynamic_ncols=True,
                desc=f"  {label}",
                bar_format="{desc} {bar:28} {percentage:3.0f}% {elapsed}",
            )
        else:
            self._print(f"  {label} ...")

    def progress(self, frac):
        if self._bar is not None:
            target = int(frac * 100)
            if target > self._bar.n:
                self._bar.update(target - self._bar.n)

    def stage_end(self):
        self._close_stage(ok=True)

    def _close_stage(self, ok: bool) -> None:
        if not self._label:
            return
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        if ok and not self.quiet:
            self._print(f"  ✓ {self._label}  {fmt_seconds(time.monotonic() - self._t0)}")
        self._label = ""

    def info(self, message):
        if not self.quiet:
            self._print(f"  · {message}")

    def warn(self, message):
        self._print(f"  ! {message}")

    def file_done(self, result):
        if self.quiet:
            return
        if result.get("split", True):
            names = " ".join(Path(p).name for p in result["files"].values())
            line = f"  → {result['out_dir']}  {names}"
        else:
            line = f"  → {result['out_dir']}  stems kept, analysis added"
        key = result.get("key")
        if key:
            line += f"  · key {key['name']} ({key['camelot']})"
            if key.get("close"):
                line += f" or {key['relative']['name']}"
        tempo = result.get("tempo")
        if tempo:
            line += f"  · {tempo['bpm']:g} BPM"
        self._print(line + f"  · {fmt_seconds(result['seconds'])}")

    def file_skipped(self, path, out_dir):
        if not self.quiet:
            self._print(f"  = already split -> {out_dir} (use --force to redo)")

    def file_error(self, path, message):
        self._close_stage(ok=False)
        self._print(f"  ✗ {path.name}: {message}")

    def summary(self, ok, skipped, failed, seconds, analyzed=0):
        if self.quiet and not failed:
            return
        parts = []
        if ok - analyzed or not analyzed:
            parts.append(f"{ok - analyzed} split")
        if analyzed:
            parts.append(f"{analyzed} analyzed (stems kept)")
        if skipped:
            parts.append(f"{skipped} skipped")
        if failed:
            parts.append(f"{failed} failed")
        self._print(f"\nDone in {fmt_seconds(seconds)}: {', '.join(parts)}")
