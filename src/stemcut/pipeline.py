"""Orchestration: decode -> engines -> derived outputs -> files + manifest.

Models load once and stay resident for the whole batch (StemKit spawns one
python process per song; a CLI batch should not pay the load per file).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__, audio
from .device import device_label, resolve_device
from .engines import DEFAULT_MODEL, DEMUCS_MODELS, ROFORMER
from .errors import StemcutError, friendly_message
from .key import detect_key
from .plan import Output, build_outputs, required_stems
from .report import Reporter
from .tempo import check_bpm_range, detect_tempo

MANIFEST = "stemcut.json"
EXTENSIONS = {"wav": ".wav", "flac": ".flac", "mp3": ".mp3"}


@dataclass
class Options:
    out_dir: Path = Path("stems")
    model: str = DEFAULT_MODEL
    roformer: bool = False
    device: str = "auto"
    shifts: int = 1
    overlap: float = 0.25
    stems: str | None = None
    preset: str | None = None
    fmt: str = "wav"
    bit_depth: str | None = None
    bitrate: int = 320
    layout: str = "folder"  # folder: out/song/vocals.wav · flat: out/song - vocals.wav
    detect_key: bool = False
    detect_bpm: bool = False
    bpm_range: tuple[float, float] | None = None  # BPM search range, e.g. (160, 190) for drum & bass
    force: bool = False
    outputs: list[Output] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.model not in DEMUCS_MODELS:
            raise StemcutError(f"unknown model {self.model!r}; choose from {', '.join(DEMUCS_MODELS)}")
        if self.bit_depth is None:
            self.bit_depth = audio.default_bit_depth(self.fmt)
        if self.fmt == "flac" and self.bit_depth == "32f":
            raise StemcutError("flac has no float samples: use --bit-depth 16 or 24")
        if self.bpm_range is not None:
            try:
                check_bpm_range(self.bpm_range)
            except ValueError as e:
                raise StemcutError(str(e)) from None
        if not self.outputs:
            self.outputs = build_outputs(DEMUCS_MODELS[self.model].stems, self.stems, self.preset)

    def fingerprint(self) -> dict:
        """Settings that change the produced audio; a rerun with the same ones is skipped."""
        settings = {
            "model": self.model,
            "roformer": self.roformer,
            "shifts": self.shifts,
            "overlap": self.overlap,
            "outputs": [asdict(o) | {"parts": list(o.parts)} for o in self.outputs],
            "format": self.fmt,
            "bit_depth": self.bit_depth if self.fmt != "mp3" else None,
            "bitrate": self.bitrate if self.fmt == "mp3" else None,
            "detect_key": self.detect_key,
        }
        if self.detect_bpm:  # only when on: songs split before BPM existed stay "done"
            settings["detect_bpm"] = True
            settings["bpm_range"] = list(self.bpm_range) if self.bpm_range else None
        return settings


def output_paths(opts: Options, song: str) -> tuple[Path, dict[str, Path], Path]:
    ext = EXTENSIONS[opts.fmt]
    if opts.layout == "flat":
        base = opts.out_dir
        files = {o.name: base / f"{song} - {o.name}{ext}" for o in opts.outputs}
        return base, files, base / f"{song}.{MANIFEST}"
    base = opts.out_dir / song
    return base, {o.name: base / f"{o.name}{ext}" for o in opts.outputs}, base / MANIFEST


def already_done(opts: Options, files: dict[str, Path], manifest: Path) -> bool:
    if opts.force or not manifest.exists():
        return False
    try:
        data = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return False
    return data.get("settings") == opts.fingerprint() and all(p.exists() for p in files.values())


def render(o: Output, mix: np.ndarray, raw: dict[str, np.ndarray]) -> np.ndarray:
    if o.op == "stem":
        return raw[o.parts[0]]
    if o.op == "minus":
        return mix - raw[o.parts[0]]
    total = np.zeros_like(mix)
    for p in o.parts:
        total += raw[p]
    return total


class Separator:
    def __init__(self, opts: Options, reporter: Reporter):
        self.opts = opts
        self.rep = reporter
        self.need = required_stems(opts.outputs)
        self.device = resolve_device(opts.device)
        self._demucs = None
        self._roformer = None
        self._warned: set[str] = set()

    # ------------------------------------------------------------------ engines

    def _demucs_engine(self):
        if self._demucs is None:
            from .engines import demucs_engine

            name = self.opts.model
            if not demucs_engine.is_cached(name):
                self.rep.info(f"downloading {name} ({DEMUCS_MODELS[name].size}, one time)")
            self.rep.info(f"loading {name} on {device_label(self.device)}")
            engine = demucs_engine.DemucsEngine(name, self.device)
            engine.load()
            self._demucs = engine
        return self._demucs

    def _roformer_engine(self):
        if self._roformer is None:
            from .engines import roformer_engine

            if not roformer_engine.is_cached():
                self.rep.info(f"downloading Mel-Band RoFormer vocals ({ROFORMER.size}, one time)")
            self.rep.info(f"loading Mel-Band RoFormer on {device_label(self.device)}")
            engine = roformer_engine.RoformerEngine(self.device)
            engine.load()
            self._roformer = engine
        return self._roformer

    def _note_fallback(self, engine) -> None:
        note = getattr(engine, "fallback_note", None)
        if note and note not in self._warned:
            self._warned.add(note)
            self.rep.warn(note)

    def separate_raw(self, mix: np.ndarray) -> dict[str, np.ndarray]:
        raw: dict[str, np.ndarray] = {}
        if self.opts.roformer and "vocals" in self.need:
            engine = self._roformer_engine()
            self.rep.stage("vocals", "vocals · roformer")
            raw["vocals"] = engine.separate(mix, self.rep.progress)
            self.rep.stage_end()
            self._note_fallback(engine)
        rest = self.need - raw.keys()
        if rest:
            engine = self._demucs_engine()
            label = "stems" if not raw else "instruments"
            self.rep.stage("stems", f"{label} · {self.opts.model}")
            raw.update(engine.separate(mix, rest, self.rep.progress, self.opts.shifts, self.opts.overlap))
            self.rep.stage_end()
            self._note_fallback(engine)
        for name, data in raw.items():
            if data.shape != mix.shape:  # engines trim to the input; guard anyway
                n = min(data.shape[-1], mix.shape[-1])
                fixed = np.zeros_like(mix)
                fixed[:, :n] = data[:, :n]
                raw[name] = fixed
        return raw

    # ------------------------------------------------------------------ files

    def process(self, path: Path, song: str) -> dict | None:
        """Split one file. Returns the result dict, or None when skipped."""
        opts = self.opts
        out_dir, files, manifest = output_paths(opts, song)
        if already_done(opts, files, manifest):
            self.rep.file_skipped(path, out_dir)
            return None

        started = time.monotonic()
        mix = audio.decode(path)
        raw = self.separate_raw(mix)

        rendered = {o.name: render(o, mix, raw) for o in opts.outputs}
        gain_db = 0.0
        if not audio.is_lossless_float(opts.fmt, opts.bit_depth):
            top = max(audio.peak(a) for a in rendered.values())
            if top > 1.0:
                # one gain for every file of the song keeps them summable and balanced
                gain = 0.999 / top
                gain_db = 20 * math.log10(gain)
                # new arrays: a "stem" output is the engine's own buffer, still used below
                rendered = {name: a * np.float32(gain) for name, a in rendered.items()}
                self.rep.warn(
                    f"stems peak above 0 dBFS; applied {gain_db:.1f} dB to all of them to avoid "
                    "clipping (use 32-bit float wav to keep the original level)"
                )

        # invalidate first: if this run dies halfway, a stale manifest next to a mix of
        # old and new files must not make a later run skip the song as finished
        manifest.unlink(missing_ok=True)
        for o in opts.outputs:
            audio.write(
                files[o.name], rendered[o.name], audio.SAMPLE_RATE, opts.fmt, opts.bit_depth, opts.bitrate
            )
            self.rep.stem(o.name, files[o.name])

        key = None
        if opts.detect_key:
            # drums smear the chroma; leave them out when we have them anyway
            source = mix - raw["drums"] if "drums" in raw else mix
            found = detect_key(source, audio.SAMPLE_RATE)
            key = found.to_dict() if found else None

        tempo = None
        if opts.detect_bpm:
            # from the mix: separated drums scored no better on GTZAN (scripts/bpm_benchmark.py --drums)
            beat = detect_tempo(mix, audio.SAMPLE_RATE, opts.bpm_range)
            tempo = beat.to_dict() if beat else None

        seconds = round(time.monotonic() - started, 1)
        duration = round(mix.shape[-1] / audio.SAMPLE_RATE, 2)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "stemcut": __version__,
                    "input": str(path),
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "duration": duration,
                    "sample_rate": audio.SAMPLE_RATE,
                    "device": self.device,
                    "seconds": seconds,
                    "gain_db": round(gain_db, 2),
                    "key": key,
                    "tempo": tempo,
                    "files": {name: p.name for name, p in files.items()},
                    "settings": opts.fingerprint(),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        return {
            "input": str(path),
            "out_dir": str(out_dir),
            "files": {name: str(p) for name, p in files.items()},
            "duration": duration,
            "key": key,
            "tempo": tempo,
            "seconds": seconds,
        }

    def run(self, inputs: list[Path]) -> tuple[int, int, int]:
        opts = self.opts
        self.rep.start(
            {
                "files": len(inputs),
                "model": opts.model,
                "roformer": opts.roformer,
                "device": device_label(self.device),
                "format": opts.fmt if opts.fmt == "mp3" else f"{opts.fmt} {opts.bit_depth}",
                "outputs": [o.name for o in opts.outputs],
                "out": str(opts.out_dir),
            }
        )
        ok = skipped = failed = 0
        started = time.monotonic()
        for index, (path, song) in enumerate(song_names(inputs), 1):
            self.rep.file_start(index, len(inputs), path)
            try:
                result = self.process(path, song)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - one bad file must not stop a batch
                failed += 1
                self.rep.file_error(path, friendly_message(e))
                continue
            if result is None:
                skipped += 1
            else:
                ok += 1
                self.rep.file_done(result)
        self.rep.summary(ok, skipped, failed, time.monotonic() - started)
        return ok, skipped, failed


def song_names(inputs: list[Path]) -> list[tuple[Path, str]]:
    """Output folder name per input: its file name without extension, de-duplicated
    when two inputs in different folders share a name."""
    used: dict[str, int] = {}
    named = []
    for path in inputs:
        base = path.stem.strip() or "track"
        count = used.get(base.lower(), 0) + 1
        used[base.lower()] = count
        named.append((path, base if count == 1 else f"{base} ({count})"))
    return named
