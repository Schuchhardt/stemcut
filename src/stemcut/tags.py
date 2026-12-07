"""Write the key and BPM into a song's own tags, where DJ software reads them.

    ID3 (MP3, AIFF, WAV)          TKEY, TBPM
    Vorbis comments (FLAC, Ogg)   INITIALKEY, BPM (and KEY, if the file already has one)
    MP4 (M4A, ALAC)               ----:com.apple.iTunes:initialkey, tmpo (a whole number)

This writes into the user's music, so it is careful:
- only the key and BPM frames change: cue points, beatgrids, artwork and every other
  tag stay as they are, and so does the ID3 version (2.3 when the file had none);
- a key or BPM already there is kept unless `overwrite` (and is only reported as kept
  when it differs: 8A where stemcut reads Am is the same key);
- a file with nothing to change is not touched;
- the change goes to a copy next to the file, which replaces it only once it reads
  back with the new values and the same audio length.

Needs mutagen (`pip install "stemcut[tags]"`), imported only here.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from .errors import StemcutError

FIELDS = ("key", "bpm")
MP4_KEY = "----:com.apple.iTunes:initialkey"
VORBIS = {"key": ("INITIALKEY", "KEY"), "bpm": ("BPM",)}  # the first one is always written
ID3_FRAMES = {"key": "TKEY", "bpm": "TBPM"}
MISSING = 'writing tags needs mutagen: pip install "stemcut[tags]"'


def available() -> bool:
    try:
        import mutagen  # noqa: F401
    except ImportError:
        return False
    return True


# --------------------------------------------------------------------------- values


def bpm_text(bpm: float) -> str:
    """128.0 -> '128', 126.5 -> '126.5'. ID3 asks for a whole number; DJ software also
    reads (and writes) decimals, and a whole BPM stays whole."""
    tenths = round(bpm * 10)
    return str(tenths // 10) if tenths % 10 == 0 else f"{tenths / 10:.1f}"


_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MUSICAL = re.compile(r"^([A-G])([#b♯♭]?)\s*(m|min|minor|maj|major)?$", re.IGNORECASE)
_CAMELOT = re.compile(r"^0?(1[0-2]|[1-9])\s*([AB])$", re.IGNORECASE)
_CAMELOT_MAJOR = [8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1]  # B number of each major tonic


def parse_key(text: str) -> tuple[int, str] | None:
    """'Am', 'A minor', 'Ebm', 'F#', '8A', '08A' -> (tonic, mode); None if unknown."""
    text = text.strip()
    m = _CAMELOT.match(text)
    if m:
        number, letter = int(m.group(1)), m.group(2).upper()
        tonic = _CAMELOT_MAJOR.index(number)
        return ((tonic + 9) % 12, "minor") if letter == "A" else (tonic, "major")
    m = _MUSICAL.match(text)
    if not m:
        return None
    tonic = _PITCH[m.group(1).upper()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2), 0)
    minor = (m.group(3) or "").lower() in ("m", "min", "minor")
    return tonic % 12, "minor" if minor else "major"


def _bpm_equal(old: str, new: str) -> bool:
    try:
        return abs(float(old) - float(new)) < 0.05  # 126.50 is 126.5
    except ValueError:
        return False


def _identical(field: str, old: str, new: str) -> bool:
    """Nothing to write: the file already holds this value, as written."""
    return _bpm_equal(old, new) if field == "bpm" else old.strip() == new


def _same(field: str, old: str, new: str) -> bool:
    """The same reading, maybe in another notation (8A and Am)."""
    if field == "bpm":
        return _bpm_equal(old, new)
    a, b = parse_key(old), parse_key(new)
    return a == b if a and b else old.strip() == new.strip()


# --------------------------------------------------------------------------- formats


def _open(path: Path):
    import mutagen

    try:
        f = mutagen.File(path)
    except mutagen.MutagenError as e:
        raise StemcutError(f"cannot read the tags of {path.name}: {e}") from None
    if f is None:
        raise StemcutError(f"cannot write tags to {path.name}: not a format with tags stemcut knows")
    return f


def _kind(f) -> str:
    from mutagen.id3 import ID3
    from mutagen.mp4 import MP4Tags

    if f.tags is None:
        try:
            f.add_tags()
        except Exception:  # noqa: BLE001 - mutagen raises various errors for "no tags here"
            raise StemcutError(
                f"cannot write tags to {Path(f.filename).name}: this format has no tags "
                "(MP3, FLAC, M4A, AIFF, WAV, Ogg and Opus do)"
            ) from None
    if isinstance(f.tags, ID3):
        return "id3"
    if isinstance(f.tags, MP4Tags):
        return "mp4"
    if hasattr(f.tags, "vendor"):  # Vorbis comments: FLAC, Ogg Vorbis, Opus, Speex
        return "vorbis"
    raise StemcutError(
        f"cannot write tags to {Path(f.filename).name}: {type(f).__name__} tags are not supported "
        "(MP3, FLAC, M4A, AIFF, WAV, Ogg and Opus are)"
    )


def _read(f, kind: str, field: str) -> str:
    tags = f.tags
    if kind == "id3":
        frame = tags.get(ID3_FRAMES[field])
        return str(frame.text[0]) if frame is not None and frame.text else ""
    if kind == "mp4":
        if field == "bpm":
            return str(tags["tmpo"][0]) if tags.get("tmpo") else ""
        value = tags.get(MP4_KEY)
        return bytes(value[0]).decode("utf-8", "replace") if value else ""
    for name in VORBIS[field]:
        if tags.get(name):
            return str(tags[name][0])
    return ""


def _set(f, kind: str, field: str, value: str) -> None:
    tags = f.tags
    if kind == "id3":
        from mutagen.id3 import Frames

        name = ID3_FRAMES[field]
        tags.setall(name, [Frames[name](encoding=0, text=[value])])  # ASCII: Latin-1 in 2.3 and 2.4
    elif kind == "mp4":
        from mutagen.mp4 import MP4FreeForm

        if field == "bpm":
            tags["tmpo"] = [int(value)]  # an integer atom: _expected() rounded it
        else:
            tags[MP4_KEY] = [MP4FreeForm(value.encode("utf-8"))]
    else:
        first, *others = VORBIS[field]
        tags[first] = [value]
        for name in others:  # keep a second field that is already there in step
            if name in tags:
                tags[name] = [value]


def _expected(kind: str, field: str, value: str) -> str:
    """What the file will hold: MP4 keeps a whole BPM (126.5 -> 127)."""
    return str(int(float(value) + 0.5)) if kind == "mp4" and field == "bpm" else value


def _save(f, kind: str, id3_version: int) -> None:
    if kind == "id3":
        f.save(v2_version=id3_version)
    else:
        f.save()


# --------------------------------------------------------------------------- write


def write(path: Path, values: dict[str, str], overwrite: bool = False) -> dict:
    """Write `values` ({"key": "Am", "bpm": "128"}, either may be missing) into the
    file's tags. Returns {"written": {field: value}, "kept": {field: a different value
    already there}}; a field that already says the same is in neither."""
    if not available():
        raise StemcutError(MISSING)
    path = Path(path).resolve()  # a symlinked library: change the file, keep the link
    f = _open(path)
    kind = _kind(f)
    written, kept = {}, {}
    for field in FIELDS:
        if field not in values:
            continue
        old, new = _read(f, kind, field), _expected(kind, field, values[field])
        if old and _identical(field, old, new):
            continue
        if old and not overwrite:
            if not _same(field, old, new):  # 8A where we read Am is not news
                kept[field] = old
            continue
        written[field] = new
    if not written:
        return {"written": {}, "kept": kept}

    # ID3: keep the file's version; 2.3 for a new tag, which every DJ app and OS reads
    id3_version = 4 if kind == "id3" and f.tags.version >= (2, 4, 0) and f.tags.size else 3
    length = getattr(f.info, "length", None)
    tmp = path.with_name(f".{path.name}.stemcut-tags.part")
    try:
        shutil.copy2(path, tmp)
        g = _open(tmp)
        _kind(g)
        for field, value in written.items():
            _set(g, kind, field, value)
        _save(g, kind, id3_version)
        check = _open(tmp)
        for field, value in written.items():
            if _read(check, kind, field) != value:
                raise StemcutError(f"the {field} tag of {path.name} did not read back as written")
        if length is not None and abs(getattr(check.info, "length", 0.0) - length) > 0.01:
            raise StemcutError(f"writing tags changed the audio length of {path.name}: left untouched")
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"written": written, "kept": kept}
