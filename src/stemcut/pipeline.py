"""Orchestration: decode -> engines -> derived outputs -> files + manifest.

Models load once and stay resident for the whole batch (StemKit spawns one
python process per song; a CLI batch should not pay the load per file).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__, audio
from . import consistency as mixture
from .analysis import DECODE_SECONDS, analyze
from .device import device_label, resolve_device
from .engines import DEFAULT_MODEL, DEMUCS_MODELS, ROFORMER
from .errors import StemcutError, friendly_message
from .key import VERSION as KEY_VERSION
from .plan import Output, build_outputs, required_stems
from .report import Reporter
from .tempo import VERSION as BPM_VERSION
from .tempo import check_bpm_range

MANIFEST = "stemcut.json"
EXTENSIONS = {"wav": ".wav", "flac": ".flac", "mp3": ".mp3"}
ANALYSIS_SETTINGS = ("detect_key", "key_version", "detect_bpm", "bpm_version", "bpm_range")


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
    consistency: str = mixture.DEFAULT  # how the stems are made to add up to the mix
    sample_rate: str = "source"  # of the files written: "source" or a rate in Hz, e.g. "48000"
    batch_size: int | None = None  # RoFormer chunks per forward pass; None: by free memory
    force: bool = False
    outputs: list[Output] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.model not in DEMUCS_MODELS:
            raise StemcutError(f"unknown model {self.model!r}; choose from {', '.join(DEMUCS_MODELS)}")
        if self.bit_depth is None:
            self.bit_depth = audio.default_bit_depth(self.fmt)
        if self.fmt == "flac" and self.bit_depth == "32f":
            raise StemcutError("flac has no float samples: use --bit-depth 16 or 24")
        self.sample_rate = str(self.sample_rate)
        if self.sample_rate != "source" and not (
            self.sample_rate.isdigit() and audio.MIN_RATE <= int(self.sample_rate) <= audio.MAX_RATE
        ):
            raise StemcutError(
                f"sample rate must be 'source' or {audio.MIN_RATE}-{audio.MAX_RATE} Hz, not {self.sample_rate!r}"
            )
        if self.batch_size is not None and self.batch_size < 1:
            raise StemcutError(f"batch size must be 1 or more, not {self.batch_size}")
        if self.consistency not in mixture.MODES:
            raise StemcutError(
                f"unknown consistency {self.consistency!r}; choose from {', '.join(mixture.MODES)}"
            )
        if self.bpm_range is not None:
            try:
                check_bpm_range(self.bpm_range)
            except ValueError as e:
                raise StemcutError(str(e)) from None
        if not self.outputs:
            self.outputs = build_outputs(DEMUCS_MODELS[self.model].stems, self.stems, self.preset)

    def runs_demucs(self) -> bool:
        """Demucs runs unless RoFormer alone gives every stem asked for (vocals, instrumental)."""
        need = required_stems(self.outputs)
        return bool(need - {"vocals"}) if self.roformer else bool(need)

    def effective_consistency(self) -> str:
        """Consistency needs every stem of the model, which only a demucs pass gives;
        RoFormer alone (karaoke, acapella) has nothing to reconcile: its vocals are
        locked and mix - vocals already sums exactly."""
        return self.consistency if self.runs_demucs() else "off"

    def audio_settings(self) -> dict:
        """What shapes the stems: a rerun with the same ones reuses them."""
        return {
            "model": self.model,
            "roformer": self.roformer,
            "consistency": self.effective_consistency(),
            "sample_rate": self.sample_rate,
            "shifts": self.shifts,
            "overlap": self.overlap,
            "outputs": [asdict(o) | {"parts": list(o.parts)} for o in self.outputs],
            "format": self.fmt,
            "bit_depth": self.bit_depth if self.fmt != "mp3" else None,
            "bitrate": self.bitrate if self.fmt == "mp3" else None,
        }

    def output_rate(self, path: Path) -> int:
        """Rate of the files written for this input: the source's (or the one asked
        for), within what the format holds; 44.1 kHz when the source's is unknown."""
        if self.sample_rate == "source":
            sr = audio.probe_rate(path) or audio.SAMPLE_RATE
        else:
            sr = int(self.sample_rate)
        return audio.mp3_rate(sr) if self.fmt == "mp3" else sr

    def analysis_settings(self) -> dict:
        return {
            "detect_key": self.detect_key,
            "key_version": KEY_VERSION if self.detect_key else None,
            "detect_bpm": self.detect_bpm,
            "bpm_version": BPM_VERSION if self.detect_bpm else None,
            "bpm_range": list(self.bpm_range) if self.detect_bpm and self.bpm_range else None,
        }

    def fingerprint(self) -> dict:
        """Everything a run was asked for, as recorded in the manifest."""
        return self.audio_settings() | self.analysis_settings()

    def analyses(self) -> frozenset[str]:
        return frozenset(name for name, on in (("key", self.detect_key), ("bpm", self.detect_bpm)) if on)


def output_paths(opts: Options, song: str) -> tuple[Path, dict[str, Path], Path]:
    ext = EXTENSIONS[opts.fmt]
    if opts.layout == "flat":
        base = opts.out_dir
        files = {o.name: base / f"{song} - {o.name}{ext}" for o in opts.outputs}
        return base, files, base / f"{song}.{MANIFEST}"
    base = opts.out_dir / song
    return base, {o.name: base / f"{o.name}{ext}" for o in opts.outputs}, base / MANIFEST


@dataclass(frozen=True)
class Plan:
    """What a song needs this run."""

    action: str  # "split" | "analyze" (stems kept, only key/BPM to add) | "skip"
    todo: frozenset[str] = frozenset()  # analyses to run: "key", "bpm"
    previous: dict | None = None  # the manifest whose stems are kept


def plan_song(opts: Options, files: dict[str, Path], manifest: Path) -> Plan:
    split = Plan("split", opts.analyses())
    if opts.force or not manifest.exists():
        return split
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return split
    settings = data.get("settings") if isinstance(data, dict) else None
    if not isinstance(settings, dict) or not all(p.exists() for p in files.values()):
        return split
    if {k: v for k, v in settings.items() if k not in ANALYSIS_SETTINGS} != opts.audio_settings():
        return split
    todo = frozenset(name for name in opts.analyses() if not _analysis_done(name, settings, opts))
    return Plan("analyze", todo, data) if todo else Plan("skip", previous=data)


def _analysis_done(name: str, settings: dict, opts: Options) -> bool:
    if name == "key":
        # a key (or BPM) from an older detector is read again, stems kept
        return bool(settings.get("detect_key")) and settings.get("key_version") == KEY_VERSION
    if not settings.get("detect_bpm") or settings.get("bpm_version") != BPM_VERSION:
        return False  # never read, or read by an older detector
    # a plain --bpm takes the earlier reading, whatever range it used; an explicit
    # --bpm-range is an instruction, and a different one is read again
    return opts.bpm_range is None or settings.get("bpm_range") == list(opts.bpm_range)


def write_manifest(path: Path, data: dict) -> None:
    """Atomic, like the stems: a crash leaves the previous manifest or none, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
            engine = roformer_engine.RoformerEngine(self.device, self.opts.batch_size)
            engine.load()
            self._roformer = engine
        return self._roformer

    def _note_fallback(self, engine) -> None:
        note = getattr(engine, "fallback_note", None)
        if note and note not in self._warned:
            self._warned.add(note)
            self.rep.warn(note)

    def separate_raw(self, mix: np.ndarray) -> dict[str, np.ndarray]:
        """The engines' stems: the ones the outputs need, or, when the stems are made to
        add up to the mix, every stem of the model (the residual is shared among them,
        so a stem comes out the same whichever outputs were asked for)."""
        raw: dict[str, np.ndarray] = {}
        need = set(self.need)
        if self.opts.effective_consistency() != "off":
            need = set(DEMUCS_MODELS[self.opts.model].stems)
        if self.opts.roformer and "vocals" in need:
            engine = self._roformer_engine()
            self.rep.stage("vocals", "vocals · roformer")
            raw["vocals"] = engine.separate(mix, self.rep.progress)
            self.rep.stage_end()
            self._note_fallback(engine)
        rest = need - raw.keys()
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

    def reconcile(self, mix: np.ndarray, raw: dict[str, np.ndarray]) -> tuple[dict, dict | None]:
        """Make the stems add up to the mix; returns them and the manifest's record."""
        if not self.opts.runs_demucs():
            return raw, None  # RoFormer alone: nothing to reconcile
        mode = self.opts.effective_consistency()
        before = None
        if mode != "off":
            locked = frozenset({"vocals"}) if self.opts.roformer else frozenset()
            raw, before = mixture.apply(mix, raw, mode, locked)
        elif set(raw) >= set(DEMUCS_MODELS[self.opts.model].stems):
            before = mixture.residual_db(mix, sum(raw.values()))  # measured, left as it is
        # how far the models' stems were from adding up to the mix, before (dB vs the mix)
        residual = round(before, 2) if before is not None and math.isfinite(before) else None
        return raw, {"mode": mode, "residual_db": residual}

    def to_rate(
        self, path: Path, sr: int, raw: dict[str, np.ndarray], reconciled: dict | None
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The mix decoded at `sr` (the original samples, at the source's own rate) and the
        stems resampled to it. `mix - stem` outputs are taken from that mix, so they null
        against the original file; with consistency on, the stems are reconciled with it
        again: what lies above the models' 22 kHz band goes to `other`."""
        out_mix = audio.decode(path, sr=sr)
        n = out_mix.shape[-1]
        raw = {name: audio.fit(audio.resample(a, audio.SAMPLE_RATE, sr), n) for name, a in raw.items()}
        if reconciled and reconciled["mode"] != "off":
            locked = frozenset({"vocals"}) if self.opts.roformer else frozenset()
            raw, _ = mixture.apply(out_mix, raw, reconciled["mode"], locked)
        return out_mix, raw

    # ------------------------------------------------------------------ files

    def process(self, path: Path, song: str) -> dict | None:
        """Split one file (or only analyze it, when its stems are already there).
        Returns the result dict, or None when skipped."""
        opts = self.opts
        out_dir, files, manifest = output_paths(opts, song)
        plan = plan_song(opts, files, manifest)
        if plan.action == "skip":
            self.rep.file_skipped(path, out_dir)
            return None
        if plan.action == "analyze":
            return self.reanalyze(path, out_dir, files, manifest, plan)

        started = time.monotonic()
        mix = audio.decode(path)
        raw, reconciled = self.reconcile(mix, self.separate_raw(mix))
        sr = opts.output_rate(path)
        out_mix = mix
        if sr != audio.SAMPLE_RATE:
            out_mix, raw = self.to_rate(path, sr, raw, reconciled)

        rendered = {o.name: render(o, out_mix, raw) for o in opts.outputs}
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
            audio.write(files[o.name], rendered[o.name], sr, opts.fmt, opts.bit_depth, opts.bitrate)
            self.rep.stem(o.name, files[o.name])

        found = analyze(mix, plan.todo, opts.bpm_range)
        seconds = round(time.monotonic() - started, 1)
        duration = round(mix.shape[-1] / audio.SAMPLE_RATE, 2)
        write_manifest(
            manifest,
            {
                "stemcut": __version__,
                "input": str(path),
                "created": _now(),
                "duration": duration,
                "sample_rate": sr,
                "device": self.device,
                "seconds": seconds,
                "gain_db": round(gain_db, 2),
                "consistency": reconciled,
                "key": found.get("key"),
                "tempo": found.get("tempo"),
                "files": {name: p.name for name, p in files.items()},
                "settings": opts.fingerprint(),
            },
        )
        return {
            "input": str(path),
            "out_dir": str(out_dir),
            "files": {name: str(p) for name, p in files.items()},
            "duration": duration,
            "key": found.get("key"),
            "tempo": found.get("tempo"),
            "seconds": seconds,
            "split": True,
        }

    def reanalyze(
        self, path: Path, out_dir: Path, files: dict[str, Path], manifest: Path, plan: Plan
    ) -> dict:
        """Stems already there with the same settings: add the missing key/BPM to the
        manifest, keep everything else (and every earlier analysis) as it was."""
        started = time.monotonic()
        mix = audio.decode(path, max_seconds=DECODE_SECONDS)
        found = analyze(mix, plan.todo, self.opts.bpm_range)
        data = dict(plan.previous or {})
        settings = dict(data.get("settings") or {})
        new = self.opts.analysis_settings()
        if "key" in plan.todo:
            settings["detect_key"], settings["key_version"] = True, KEY_VERSION
        if "bpm" in plan.todo:
            settings["detect_bpm"], settings["bpm_version"] = True, BPM_VERSION
            settings["bpm_range"] = new["bpm_range"]
        data.update(found)
        data.update(stemcut=__version__, analyzed=_now(), settings=settings)
        data.setdefault("duration", round(mix.shape[-1] / audio.SAMPLE_RATE, 2))
        write_manifest(manifest, data)
        return {
            "input": str(path),
            "out_dir": str(out_dir),
            "files": {name: str(p) for name, p in files.items()},
            "duration": data["duration"],
            "key": data.get("key"),
            "tempo": data.get("tempo"),
            "seconds": round(time.monotonic() - started, 1),
            "split": False,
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
        ok = analyzed = skipped = failed = 0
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
                analyzed += not result["split"]
                self.rep.file_done(result)
        self.rep.summary(ok, skipped, failed, time.monotonic() - started, analyzed)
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
