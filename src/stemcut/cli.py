"""stemcut command line.

stemcut song.mp3                        4 stems with htdemucs
stemcut song.mp3 --roformer             best vocals (Mel-Band RoFormer) + htdemucs rest
stemcut song.mp3 --best -m htdemucs_6s  6 stems with RoFormer vocals
stemcut *.wav -p karaoke -f mp3         instrumentals as mp3
stemcut song.wav -s vocals,rhythm=drums+bass --key --bpm --json
stemcut analyze ~/Music --csv library.csv   key + BPM only, no stems
stemcut models | doctor | download [model ...]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
SUBCOMMANDS = ("analyze", "compare", "models", "doctor", "download")


# --------------------------------------------------------------------------- parsers


def build_parser() -> argparse.ArgumentParser:
    from .audio import FORMATS
    from .device import DEVICES
    from .engines import DEFAULT_MODEL, DEMUCS_MODELS
    from .plan import PRESET_HELP

    presets = "\n".join(f"  {name:<11} {text}" for name, text in PRESET_HELP.items())
    p = argparse.ArgumentParser(
        prog="stemcut",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Split songs (wav, mp3, flac, m4a, ...) into stems, with optional key and BPM detection. Runs 100% locally.",
        epilog=(
            "presets (-p):\n" + presets + "\n\n"
            "custom outputs (-s, comma separated):\n"
            "  vocals,drums          stems from the model\n"
            "  instrumental          mix minus vocals   ·   no_drums, no_bass, ... mix minus a stem\n"
            "  rhythm=drums+bass     sum of stems, written as rhythm.<ext>\n\n"
            "other commands:\n"
            "  stemcut analyze INPUT...     key and BPM only, no stems (see stemcut analyze -h)\n"
            "  stemcut compare MIX DIR...   measure sets of stems of a song against each other\n"
            "  stemcut models               list models and whether they are downloaded\n"
            "  stemcut download [MODEL...]  fetch weights ahead of time (roformer, all, ...)\n"
            "  stemcut doctor               check PyTorch, GPU, ffmpeg and the model cache\n"
        ),
    )
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="audio files or folders (searched recursively)")
    p.add_argument("-o", "--out", default="stems", metavar="DIR", help="output folder (default: ./stems)")
    p.add_argument(
        "-m",
        "--model",
        choices=list(DEMUCS_MODELS),
        help=f"demucs model (default: {DEFAULT_MODEL}, htdemucs_ft with --best; htdemucs_6s adds guitar + piano)",
    )
    p.add_argument(
        "-r",
        "--roformer",
        action="store_true",
        help="vocals with Mel-Band RoFormer: cleanest vocals/instrumental (+913 MB, one time)",
    )
    p.add_argument(
        "--best",
        action="store_true",
        help="RoFormer vocals + htdemucs_ft for the rest; with -m htdemucs_6s: 6 stems with RoFormer vocals",
    )
    sel = p.add_mutually_exclusive_group()
    sel.add_argument(
        "-s", "--stems", metavar="LIST", help="outputs to write, e.g. vocals,drums or instrumental"
    )
    sel.add_argument("-p", "--preset", choices=list(PRESET_HELP), help="ready-made output set (see below)")
    p.add_argument("-f", "--format", default="wav", choices=FORMATS, help="output format (default: wav)")
    p.add_argument(
        "--bit-depth",
        choices=("16", "24", "32f"),
        help="wav/flac sample format (default: 32-bit float wav, 24-bit flac)",
    )
    p.add_argument("--bitrate", type=int, default=320, metavar="KBPS", help="mp3 bitrate (default: 320)")
    p.add_argument(
        "--sr",
        default="source",
        metavar="HZ",
        help="sample rate of the files written: source (default: the input's own, so 48 kHz stays "
        "48 kHz) or a rate such as 44100 or 48000",
    )
    p.add_argument(
        "--layout",
        choices=("folder", "flat"),
        default="folder",
        help="folder: OUT/song/vocals.wav (default) · flat: OUT/song - vocals.wav",
    )
    p.add_argument(
        "-k",
        "--key",
        action="store_true",
        help="detect the musical key (+ Camelot code); on songs already split, only analyzes",
    )
    p.add_argument(
        "--bpm", action="store_true", help="detect the tempo (BPM); on songs already split, only analyzes"
    )
    p.add_argument(
        "--bpm-range",
        metavar="LO-HI",
        help="only consider tempos in this range, e.g. 160-190 for drum & bass (implies --bpm)",
    )
    p.add_argument(
        "--consistency",
        default="auto",
        choices=("auto", "wiener", "other", "off"),
        help="make the stems add up to the mix: wiener shares what the models left out among the "
        "instrument stems by spectral energy, other puts it all in other, auto (default) is other "
        "with htdemucs_6s and wiener otherwise, off keeps the raw model output. Vocals are never changed",
    )
    p.add_argument("-d", "--device", default="auto", choices=DEVICES, help="compute device (default: auto)")
    p.add_argument(
        "--shifts",
        type=int,
        default=1,
        metavar="N",
        help="demucs random-shift passes averaged: higher = slightly better, N times slower (default: 1)",
    )
    p.add_argument(
        "--overlap", type=float, default=0.25, metavar="F", help="demucs chunk overlap (default: 0.25)"
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="RoFormer chunks (8 s each) per pass on the GPU (default: as many as fit, up to 4; "
        "1 on a CPU, where batching does not pay)",
    )
    p.add_argument(
        "--force", action="store_true", help="redo songs that were already split with the same settings"
    )
    out = p.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="machine-readable JSON lines on stdout")
    out.add_argument("-q", "--quiet", action="store_true", help="only print errors")
    p.add_argument("-v", "--verbose", action="store_true", help="show library warnings and tracebacks")
    p.add_argument("-V", "--version", action="version", version=f"stemcut {__version__}")
    return p


def build_analyze_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stemcut analyze",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Detect the key (+ Camelot code) and the BPM of songs without splitting them:\n"
            "about a second per song. Nothing is written to your music unless you ask for\n"
            "--write-tags."
        ),
        epilog=(
            "examples:\n"
            "  stemcut analyze ~/Music                        key and BPM of a whole library\n"
            "  stemcut analyze ~/Music --csv library.csv      ... also as a spreadsheet\n"
            "  stemcut analyze ~/Music/dnb --bpm-range 160-190\n"
            "  stemcut analyze ~/Music --write-tags           ... into the files' tags, for DJ software\n\n"
            "A ? after the BPM means a weak pulse (rubato, no drums): check it by ear.\n"
            "Folders that hold stemcut's own output (a stemcut.json) are skipped.\n\n"
            "Tags: TKEY + TBPM (MP3, AIFF, WAV), INITIALKEY + BPM (FLAC, Ogg, Opus),\n"
            "initialkey + tmpo (M4A). Only those change; a file is rewritten through a copy\n"
            'that replaces it once it reads back right. Needs mutagen: pip install "stemcut[tags]".'
        ),
    )
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="audio files or folders (searched recursively)")
    p.add_argument("-k", "--key", action="store_true", help="detect the key (default: key and BPM)")
    p.add_argument("--bpm", action="store_true", help="detect the BPM (default: key and BPM)")
    p.add_argument(
        "--bpm-range",
        metavar="LO-HI",
        help="only consider tempos in this range, e.g. 160-190 for drum & bass (implies --bpm)",
    )
    p.add_argument("--csv", metavar="FILE", help="also write the results to a CSV file, in input order")
    p.add_argument(
        "--write-tags",
        action="store_true",
        help="write the key and BPM into each file's tags, where Rekordbox, Serato and Traktor read "
        "them; a key or BPM already there is kept",
    )
    p.add_argument(
        "--overwrite-tags",
        action="store_true",
        help="also replace a key or BPM already in the tags (implies --write-tags)",
    )
    p.add_argument(
        "--camelot-tags",
        action="store_true",
        help="write the key as its Camelot code (8A) instead of Am (implies --write-tags)",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        metavar="N",
        help="songs analyzed in parallel (default: %(default)s)",
    )
    out = p.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true", help="machine-readable JSON lines on stdout")
    out.add_argument("-q", "--quiet", action="store_true", help="only print errors (with --csv)")
    p.add_argument("-v", "--verbose", action="store_true", help="show library warnings and tracebacks")
    return p


def build_download_parser() -> argparse.ArgumentParser:
    from .engines import DEMUCS_MODELS

    p = argparse.ArgumentParser(prog="stemcut download", description="Download model weights ahead of time.")
    p.add_argument(
        "names",
        nargs="*",
        default=["htdemucs"],
        metavar="MODEL",
        help=f"{', '.join(DEMUCS_MODELS)}, roformer or all (default: htdemucs)",
    )
    return p


def build_compare_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stemcut compare",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Measure sets of stems of the same song (stemcut's, another tool's) against the mix and\n"
            "against the first set: alignment, gain, how well they add up to the mix, how quiet\n"
            "each group is where it should be silent (bleed), and how close the sets are."
        ),
        epilog=(
            "example:\n"
            "  stemcut song.wav --best -o out\n"
            "  stemcut compare song.wav ~/Downloads/moises-song out/song -o compare.md"
        ),
    )
    p.add_argument("mix", type=Path, metavar="MIX", help="the original song")
    p.add_argument(
        "folders", nargs="+", type=Path, metavar="DIR", help="folders of stems; the first is the reference"
    )
    p.add_argument(
        "-o", "--out", type=Path, metavar="FILE", help="write the report here instead of printing it"
    )
    p.add_argument("--json", action="store_true", help="JSON instead of Markdown")
    return p


# --------------------------------------------------------------------------- inputs


def is_stemcut_output(f: Path) -> bool:
    """A stem written by stemcut: next to a stemcut.json (folder layout), or named
    "<song> - <stem>.<ext>" next to "<song>.stemcut.json" (flat layout)."""
    if (f.parent / "stemcut.json").exists():
        return True
    song, sep, _ = f.stem.rpartition(" - ")
    return bool(sep) and (f.parent / f"{song}.stemcut.json").exists()


def collect_inputs(raw: list[str], out_dir: Path | None) -> list[Path]:
    """Files given, plus the audio files in the folders given. `out_dir` (the split's
    output) is skipped; with None, every folder of stemcut output is."""
    from .audio import AUDIO_EXTENSIONS
    from .errors import StemcutError

    out_dir = out_dir.resolve() if out_dir is not None else None
    found: list[Path] = []
    for item in raw:
        path = Path(item).expanduser()
        if path.is_dir():
            for f in sorted(path.rglob("*")):
                if not f.is_file() or f.suffix.lower() not in AUDIO_EXTENSIONS or f.name.startswith("."):
                    continue
                if out_dir is None:
                    if is_stemcut_output(f):
                        continue
                # never re-split our own output when it lives under the input folder
                elif out_dir == f.resolve().parent or out_dir in f.resolve().parents:
                    continue
                found.append(f)
        elif path.is_file():
            found.append(path)
        else:
            raise StemcutError(f"input not found: {item}")
    seen: set[Path] = set()
    unique = []
    for f in found:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    if not unique:
        raise StemcutError("no audio files found in the given inputs")
    return unique


# --------------------------------------------------------------------------- environment


def quiet_libraries(verbose: bool, json_mode: bool) -> None:
    """Must run before torch / huggingface_hub are imported."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops run on CPU
    if json_mode:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep stdout pure JSON
    if not verbose:
        import logging
        import warnings

        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        os.environ.setdefault("HF_HUB_VERBOSITY", "error")


# --------------------------------------------------------------------------- commands


def cmd_split(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    from .engines import DEFAULT_MODEL

    if args.best:
        # an explicit -m wins: --best -m htdemucs_6s is 6 stems with RoFormer vocals
        args.model, args.roformer = args.model or "htdemucs_ft", True
    args.model = args.model or DEFAULT_MODEL
    if args.shifts < 0 or not 0.0 <= args.overlap < 1.0 or args.bitrate not in range(32, 321):
        parser.error("--shifts must be >= 0, --overlap in [0, 1), --bitrate between 32 and 320")
    bpm_range = None
    if args.bpm_range:
        from .tempo import parse_bpm_range

        try:
            bpm_range = parse_bpm_range(args.bpm_range)
        except ValueError as e:
            parser.error(f"--bpm-range: {e}")
    quiet_libraries(args.verbose, args.json)

    from .errors import StemcutError, friendly_message
    from .pipeline import Options, Separator
    from .plan import PlanError
    from .report import HumanReporter, JsonReporter

    reporter = JsonReporter() if args.json else HumanReporter(quiet=args.quiet)
    try:
        opts = Options(
            out_dir=Path(args.out).expanduser(),
            model=args.model,
            roformer=args.roformer,
            device=args.device,
            shifts=args.shifts,
            overlap=args.overlap,
            stems=args.stems,
            preset=args.preset,
            fmt=args.format,
            bit_depth=args.bit_depth,
            bitrate=args.bitrate,
            layout=args.layout,
            detect_key=args.key,
            detect_bpm=args.bpm or bpm_range is not None,
            bpm_range=bpm_range,
            consistency=args.consistency,
            sample_rate=args.sr,
            batch_size=args.batch_size,
            force=args.force,
        )
        inputs = collect_inputs(args.inputs, opts.out_dir)
    except (StemcutError, PlanError) as e:
        if args.json:
            reporter.emit(type="error", message=str(e))
        else:
            print(f"stemcut: error: {e}", file=sys.stderr)
        return EXIT_USAGE

    try:
        separator = Separator(opts, reporter)
        _, _, failed = separator.run(inputs)
    except KeyboardInterrupt:
        reporter.warn("interrupted")
        return EXIT_INTERRUPTED
    except Exception as e:  # noqa: BLE001 - setup failures (device, model download)
        if args.verbose:
            raise
        if args.json:
            reporter.emit(type="error", message=friendly_message(e))
        else:
            print(f"stemcut: error: {friendly_message(e)}", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_FAILED if failed else EXIT_OK


def cmd_analyze(argv: list[str]) -> int:
    parser = build_analyze_parser()
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    bpm_range = None
    if args.bpm_range:
        from .tempo import parse_bpm_range

        try:
            bpm_range = parse_bpm_range(args.bpm_range)
        except ValueError as e:
            parser.error(f"--bpm-range: {e}")
    want_bpm = args.bpm or bpm_range is not None
    todo = frozenset(
        name for name, on in (("key", args.key), ("bpm", want_bpm)) if on or not (args.key or want_bpm)
    )
    quiet_libraries(args.verbose, args.json)

    from . import analysis
    from .errors import StemcutError, friendly_message

    tagging = None
    if args.write_tags or args.overwrite_tags or args.camelot_tags:
        from .tags import MISSING, available

        if not available():
            parser.error(MISSING)
        tagging = analysis.Tagging(overwrite=args.overwrite_tags, camelot=args.camelot_tags)
    csv_path = Path(args.csv).expanduser() if args.csv else None
    out = analysis.Output(todo, args.json, args.quiet, csv_path, tagging)
    try:
        inputs = collect_inputs(args.inputs, None)
    except StemcutError as e:
        if args.json:
            out.emit(type="error", message=str(e))
        else:
            print(f"stemcut: error: {e}", file=sys.stderr)
        return EXIT_USAGE
    try:
        _, failed = analysis.run(inputs, todo, bpm_range, args.jobs, out, tagging)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except Exception as e:  # noqa: BLE001 - e.g. a worker killed for lack of memory
        if args.verbose:
            raise
        print(f"stemcut: error: {friendly_message(e)}", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_FAILED if failed or out.tag_failures else EXIT_OK


def cmd_models() -> int:
    quiet_libraries(False, False)
    from .engines import DEMUCS_MODELS, ROFORMER, demucs_engine, roformer_engine

    rows = [
        (
            m.name,
            "yes" if demucs_engine.is_cached(m.name) else "no",
            m.size,
            ", ".join(m.stems),
            m.description,
        )
        for m in DEMUCS_MODELS.values()
    ]
    rows.append(
        (
            f"{ROFORMER.name} (-r)",
            "yes" if roformer_engine.is_cached() else "no",
            ROFORMER.size,
            "vocals",
            ROFORMER.description,
        )
    )
    header = ("model", "cached", "size", "stems", "")
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(4)]
    print("  ".join(h.ljust(w) for h, w in zip(header[:4], widths, strict=True)))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r[:4], widths, strict=True)))
        print(f"    {r[4]}")
    return EXIT_OK


def cmd_download(argv: list[str]) -> int:
    args = build_download_parser().parse_args(argv)
    quiet_libraries(False, False)
    from .engines import DEMUCS_MODELS, ROFORMER, demucs_engine, roformer_engine
    from .errors import StemcutError

    names = list(DEMUCS_MODELS) + ["roformer"] if "all" in args.names else args.names
    for name in names:
        try:
            if name == "roformer":
                print(f"roformer ({ROFORMER.size}) ...", file=sys.stderr)
                path = roformer_engine.ensure_checkpoint()
            elif name in DEMUCS_MODELS:
                print(f"{name} ({DEMUCS_MODELS[name].size}) ...", file=sys.stderr)
                from demucs.pretrained import get_model

                get_model(name)
                path = "Hugging Face cache" if demucs_engine.is_cached(name) else "torch hub cache"
            else:
                raise StemcutError(f"unknown model {name!r}")
        except Exception as e:  # noqa: BLE001
            print(f"stemcut: error: {name}: {e}", file=sys.stderr)
            return EXIT_FAILED
        print(f"  ✓ {name} -> {path}", file=sys.stderr)
    return EXIT_OK


def cmd_compare(argv: list[str]) -> int:
    args = build_compare_parser().parse_args(argv)
    from . import compare
    from .errors import StemcutError

    missing = [str(p) for p in (args.mix, *args.folders) if not p.exists()]
    if missing:
        print(f"stemcut compare: error: not found: {', '.join(missing)}", file=sys.stderr)
        return EXIT_USAGE
    try:
        report = compare.compare(args.mix, args.folders)
    except StemcutError as e:
        print(f"stemcut compare: error: {e}", file=sys.stderr)
        return EXIT_FAILED
    text = json.dumps(report, indent=1) + "\n" if args.json else compare.markdown(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"stemcut compare: report -> {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return EXIT_OK


def cmd_doctor() -> int:
    quiet_libraries(False, False)
    import platform

    from .audio import ffmpeg_has_soxr, ffmpeg_path
    from .engines import DEMUCS_MODELS, demucs_engine, roformer_engine

    ok = True

    def line(label: str, value: str, good: bool = True) -> None:
        print(f"{'✓' if good else '✗'} {label:<11} {value}")

    line("stemcut", __version__)
    line("python", f"{platform.python_version()} ({platform.machine()}, {platform.system()})")
    try:
        import torch

        line("torch", torch.__version__)
        cuda = torch.cuda.is_available()
        detail = torch.cuda.get_device_name(0) if cuda else "not available"
        line("cuda", detail, True)
        from .device import mps_available, resolve_device

        line("mps", "available" if mps_available() else "not available")
        line("device", f"auto -> {resolve_device('auto')}")
    except ImportError as e:
        ok = False
        line("torch", f"missing ({e})", False)
    try:
        import demucs

        line("demucs", demucs.__version__)
    except ImportError:
        ok = False
        line("demucs", "missing: pip install demucs", False)
    ff = ffmpeg_path()
    if ff:
        line("ffmpeg", f"{ff}{' (soxr resampler)' if ffmpeg_has_soxr(ff) else ''}")
    else:
        line(
            "ffmpeg",
            "not found: wav/flac/ogg/mp3 still work via libsndfile; m4a/aac/opus/video need ffmpeg",
            True,
        )
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        line("cache", HF_HUB_CACHE)
    except ImportError:
        pass
    cached = [n for n in DEMUCS_MODELS if demucs_engine.is_cached(n)]
    if roformer_engine.is_cached():
        cached.append("roformer")
    line("models", ", ".join(cached) if cached else "none yet (first split downloads htdemucs, 81 MB)")
    return EXIT_OK if ok else EXIT_FAILED


def safe_console() -> None:
    """A Windows pipe or legacy console (cp1252) cannot encode ✓ → ·; replace
    unencodable characters instead of crashing mid-batch."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):  # not a TextIOWrapper (e.g. captured in tests)
            pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    safe_console()
    if argv and argv[0] in SUBCOMMANDS and not Path(argv[0]).exists():
        command, rest = argv[0], argv[1:]
        if command == "analyze":
            return cmd_analyze(rest)
        if command == "compare":
            return cmd_compare(rest)
        if command == "models":
            return cmd_models()
        if command == "doctor":
            return cmd_doctor()
        return cmd_download(rest)
    return cmd_split(argv)


if __name__ == "__main__":
    sys.exit(main())
