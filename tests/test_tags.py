import os
import subprocess

import numpy as np
import pytest
import soundfile as sf

mutagen = pytest.importorskip("mutagen")

from mutagen.id3 import APIC, GEOB, ID3, TIT2  # noqa: E402

from stemcut import audio, tags  # noqa: E402
from stemcut.errors import StemcutError  # noqa: E402
from stemcut.key import MAJOR_NAMES, MINOR_NAMES, camelot  # noqa: E402

from .conftest import SR, make_mix  # noqa: E402

# where each format keeps the key and the BPM
FIELDS = {
    "id3": lambda t: (t["TKEY"].text[0], t["TBPM"].text[0]),
    "vorbis": lambda t: (t["INITIALKEY"][0], t["BPM"][0]),
    "mp4": lambda t: (bytes(t[tags.MP4_KEY][0]).decode(), str(t["tmpo"][0])),
}
FORMATS = {".mp3": "id3", ".wav": "id3", ".aiff": "id3", ".flac": "vorbis", ".ogg": "vorbis", ".m4a": "mp4"}


def make_song(path):
    mix = make_mix(2.0)
    if path.suffix == ".mp3":
        audio.write(path, mix, SR, "mp3", "16", 192)
    elif path.suffix == ".m4a":
        if audio.ffmpeg_path() is None:
            pytest.skip("ffmpeg not installed")
        wav = path.with_suffix(".src.wav")
        sf.write(wav, mix.T, SR)
        subprocess.run(
            [audio.ffmpeg_path(), "-v", "error", "-i", str(wav), "-c:a", "aac", str(path)], check=True
        )
        wav.unlink()
    else:
        sf.write(path, mix.T, SR)
    return path


def read(path):
    f = mutagen.File(path)
    return FIELDS[FORMATS[path.suffix]](f.tags)


def test_bpm_text():
    assert [tags.bpm_text(b) for b in (128.0, 126.5, 127.96, 174.04, 87.25)] == [
        "128",
        "126.5",
        "128",
        "174",
        "87.2",
    ]


def test_key_notations():
    for tonic in range(12):
        for mode, names in (("major", MAJOR_NAMES), ("minor", MINOR_NAMES)):
            short = names[tonic] + ("m" if mode == "minor" else "")
            assert tags.parse_key(short) == tags.parse_key(camelot(tonic, mode)) == (tonic, mode)
    assert tags.parse_key("A minor") == tags.parse_key("08A") == tags.parse_key("am") == (9, "minor")
    assert tags.parse_key("1m") is None and tags.parse_key("") is None


@pytest.mark.parametrize("ext", list(FORMATS))
def test_each_format_gets_key_and_bpm_and_keeps_its_audio(tmp_path, ext):
    path = make_song(tmp_path / f"song{ext}")
    before = audio.decode(path)
    length = mutagen.File(path).info.length
    done = tags.write(path, {"key": "Am", "bpm": "126.5"})
    bpm = "127" if ext == ".m4a" else "126.5"  # an MP4 tempo is a whole number
    assert done == {"written": {"key": "Am", "bpm": bpm}, "kept": {}}
    assert read(path) == ("Am", bpm)
    assert mutagen.File(path).info.length == length
    assert np.array_equal(audio.decode(path), before)
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]  # no copy left behind
    # the same values again: nothing to do, the file is not touched
    stat = path.stat()
    assert tags.write(path, {"key": "Am", "bpm": "126.5"}) == {"written": {}, "kept": {}}
    assert (path.stat().st_mtime_ns, path.stat().st_ino) == (stat.st_mtime_ns, stat.st_ino)


def test_values_already_there_are_kept_unless_overwrite(tmp_path):
    path = make_song(tmp_path / "song.mp3")
    tags.write(path, {"key": "Dm", "bpm": "128"})
    stat = path.stat()
    assert tags.write(path, {"key": "Am", "bpm": "126.5"}) == {
        "written": {},
        "kept": {"key": "Dm", "bpm": "128"},
    }
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    # only what is missing is filled in
    f = mutagen.File(path)
    f.tags.delall("TBPM")
    f.save()
    assert tags.write(path, {"key": "Am", "bpm": "126.5"}) == {
        "written": {"bpm": "126.5"},
        "kept": {"key": "Dm"},
    }
    assert tags.write(path, {"key": "Am", "bpm": "126.5"}, overwrite=True)["written"] == {"key": "Am"}
    assert read(path) == ("Am", "126.5")


def test_the_same_key_in_another_notation_is_not_news(tmp_path):
    path = make_song(tmp_path / "song.flac")
    tags.write(path, {"key": "8A", "bpm": "126.50"})
    assert tags.write(path, {"key": "Am", "bpm": "126.5"}) == {"written": {}, "kept": {}}
    # asking to overwrite rewrites it in the notation asked for
    assert tags.write(path, {"key": "Am"}, overwrite=True) == {"written": {"key": "Am"}, "kept": {}}
    assert read(path) == ("Am", "126.50")


def test_a_second_vorbis_key_field_is_kept_in_step(tmp_path):
    path = make_song(tmp_path / "song.flac")
    f = mutagen.File(path)
    f["KEY"] = ["Dm"]  # how some taggers name it
    f.save()
    assert tags.write(path, {"key": "Am"}) == {"written": {}, "kept": {"key": "Dm"}}
    tags.write(path, {"key": "Am"}, overwrite=True)
    f = mutagen.File(path)
    assert f["INITIALKEY"] == ["Am"] and f["KEY"] == ["Am"]


@pytest.mark.parametrize("version", [3, 4, None])
def test_id3_version_and_other_frames_stay(tmp_path, version):
    path = make_song(tmp_path / "song.mp3")
    if version:
        t = ID3()
        t.add(TIT2(encoding=1, text=["Título"]))
        t.add(
            GEOB(
                encoding=0, mime="application/octet-stream", filename="", desc="Serato Markers2", data=b"cues"
            )
        )
        t.add(APIC(encoding=0, mime="image/png", type=3, desc="", data=b"\x89PNG fake"))
        t.save(path, v2_version=version)
    tags.write(path, {"key": "F#m", "bpm": "174"})
    t = ID3(path)
    assert t.version == (2, version or 3, 0)  # a new tag is 2.3: every DJ app and OS reads it
    assert (t["TKEY"].text, t["TBPM"].text) == (["F#m"], ["174"])
    if version:
        assert t["TIT2"].text == ["Título"]
        assert t.getall("GEOB")[0].data == b"cues" and t.getall("APIC")[0].data == b"\x89PNG fake"


def test_a_failed_write_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = make_song(tmp_path / "song.wav")
    original = path.read_bytes()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        tags.write(path, {"key": "Am", "bpm": "128"})
    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["song.wav"]


def test_files_without_tags_say_so(tmp_path):
    path = tmp_path / "noise.mp3"
    path.write_bytes(b"this is not audio\n" * 300)
    with pytest.raises(StemcutError, match="noise.mp3"):
        tags.write(path, {"key": "Am"})


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_symlink_stays_a_symlink(tmp_path):
    target = make_song(tmp_path / "real.flac")
    link = tmp_path / "link.flac"
    link.symlink_to(target)
    tags.write(link, {"key": "Am"})
    assert link.is_symlink() and mutagen.File(target)["INITIALKEY"] == ["Am"]


def test_without_mutagen_it_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setattr(tags, "available", lambda: False)
    with pytest.raises(StemcutError, match=r"stemcut\[tags\]"):
        tags.write(make_song(tmp_path / "song.wav"), {"key": "Am"})
