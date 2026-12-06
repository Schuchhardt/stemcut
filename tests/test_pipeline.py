import json

import numpy as np
import pytest
import soundfile as sf

from stemcut.errors import StemcutError
from stemcut.pipeline import Options, Separator, song_names
from stemcut.report import Reporter

from .conftest import SR, make_mix


class Recorder(Reporter):
    """Records every reporter call as (method, args)."""

    def __init__(self):
        self.events = []

    def names(self):
        return [e[0] for e in self.events]


for _name in (
    "start",
    "file_start",
    "stage",
    "progress",
    "stage_end",
    "info",
    "warn",
    "stem",
    "file_done",
    "file_skipped",
    "file_error",
    "summary",
):
    setattr(Recorder, _name, lambda self, *a, _n=_name: self.events.append((_n, a)))


def run(opts, song):
    rec = Recorder()
    sep = Separator(opts, rec)
    return sep, sep.process(song, song.stem), rec


def read(path):
    data, sr = sf.read(path, dtype="float32")
    return data.T


def test_default_writes_four_stems_and_manifest(tmp_path, song, mix, fake_engines):
    opts = Options(out_dir=tmp_path / "out")
    _, result, rec = run(opts, song)
    folder = tmp_path / "out" / "My Song"
    assert sorted(p.name for p in folder.iterdir()) == [
        "bass.wav",
        "drums.wav",
        "other.wav",
        "stemcut.json",
        "vocals.wav",
    ]
    np.testing.assert_allclose(read(folder / "vocals.wav"), mix * 0.4, atol=1e-6)
    manifest = json.loads((folder / "stemcut.json").read_text())
    assert manifest["files"]["vocals"] == "vocals.wav"
    assert manifest["settings"]["model"] == "htdemucs"
    assert manifest["duration"] == pytest.approx(3.0)
    assert result["out_dir"] == str(folder)
    assert rec.names().count("stem") == 4


def test_instrumental_nulls_against_vocals(tmp_path, song, mix, fake_engines):
    opts = Options(out_dir=tmp_path, preset="two-stems")
    run(opts, song)
    vocals, inst = read(tmp_path / "My Song" / "vocals.wav"), read(tmp_path / "My Song" / "instrumental.wav")
    np.testing.assert_allclose(vocals + inst, mix, atol=1e-6)


def test_karaoke_with_roformer_skips_demucs(tmp_path, song, mix, fake_engines):
    opts = Options(out_dir=tmp_path, preset="karaoke", roformer=True)
    run(opts, song)
    assert fake_engines["roformer"].calls == 1
    assert fake_engines["demucs"].calls == 0
    np.testing.assert_allclose(read(tmp_path / "My Song" / "instrumental.wav"), mix * 0.55, atol=1e-6)


def test_roformer_vocals_plus_demucs_rest(tmp_path, song, mix, fake_engines):
    opts = Options(out_dir=tmp_path, roformer=True)
    run(opts, song)
    assert fake_engines["roformer"].calls == 1 and fake_engines["demucs"].calls == 1
    np.testing.assert_allclose(read(tmp_path / "My Song" / "vocals.wav"), mix * 0.45, atol=1e-6)
    np.testing.assert_allclose(read(tmp_path / "My Song" / "drums.wav"), mix * 0.1, atol=1e-6)


def test_custom_sum_and_flat_layout(tmp_path, song, mix, fake_engines):
    opts = Options(out_dir=tmp_path, stems="rhythm=drums+bass,no_drums", layout="flat")
    run(opts, song)
    np.testing.assert_allclose(read(tmp_path / "My Song - rhythm.wav"), mix * 0.3, atol=1e-6)
    np.testing.assert_allclose(read(tmp_path / "My Song - no_drums.wav"), mix * 0.9, atol=1e-6)
    assert (tmp_path / "My Song.stemcut.json").exists()


def test_rerun_is_skipped_unless_settings_change(tmp_path, song, fake_engines):
    _, first, _ = run(Options(out_dir=tmp_path), song)
    _, second, rec = run(Options(out_dir=tmp_path), song)
    assert first is not None and second is None and "file_skipped" in rec.names()
    _, forced, _ = run(Options(out_dir=tmp_path, force=True), song)
    assert forced is not None
    _, changed, _ = run(Options(out_dir=tmp_path, shifts=2), song)
    assert changed is not None
    assert fake_engines["demucs"].calls == 3


def test_interrupted_redo_is_not_mistaken_for_done(tmp_path, song, fake_engines, monkeypatch):
    from stemcut import pipeline

    run(Options(out_dir=tmp_path), song)  # complete run, manifest for shifts=1

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline.audio, "write", boom)
    with pytest.raises(KeyboardInterrupt):
        run(Options(out_dir=tmp_path, shifts=2), song)  # dies while writing
    monkeypatch.undo()
    assert not (tmp_path / "My Song" / "stemcut.json").exists()


def test_clipping_protection_for_integer_formats(tmp_path, song, mix, fake_engines):
    fake_engines["demucs"].fractions = dict(fake_engines["demucs"].fractions, vocals=4.0)
    opts = Options(out_dir=tmp_path, fmt="wav", bit_depth="24")
    _, result, rec = run(opts, song)
    manifest = json.loads((tmp_path / "My Song" / "stemcut.json").read_text())
    assert manifest["gain_db"] < 0
    assert "warn" in rec.names()
    for f in result["files"].values():
        assert np.max(np.abs(read(f))) <= 1.0
    # one shared gain keeps the stems' balance
    ratio = np.max(np.abs(read(result["files"]["vocals"]))) / np.max(np.abs(read(result["files"]["drums"])))
    assert ratio == pytest.approx(40.0, rel=1e-3)


def test_float_wav_is_never_attenuated(tmp_path, song, fake_engines):
    fake_engines["demucs"].fractions = dict(fake_engines["demucs"].fractions, vocals=4.0)
    _, result, rec = run(Options(out_dir=tmp_path), song)
    assert np.max(np.abs(read(result["files"]["vocals"]))) > 1.0
    assert "warn" not in rec.names()


def test_key_detection_in_result(tmp_path, song, fake_engines):
    _, result, _ = run(Options(out_dir=tmp_path, detect_key=True), song)
    assert result["key"]["camelot"]


def test_bpm_in_manifest_and_result(tmp_path, fake_engines):
    path = tmp_path / "in" / "Beat.wav"
    path.parent.mkdir()
    sf.write(path, make_mix(8.0).T, SR, subtype="FLOAT")  # noise hits twice a second
    _, result, rec = run(Options(out_dir=tmp_path / "out", detect_bpm=True), path)
    manifest = json.loads((tmp_path / "out" / "Beat" / "stemcut.json").read_text())
    assert manifest["tempo"]["bpm"] == pytest.approx(120.0, abs=0.5)
    assert result["tempo"] == manifest["tempo"]
    assert manifest["settings"]["detect_bpm"] is True and manifest["settings"]["bpm_range"] is None


def test_bpm_off_leaves_settings_and_tempo_out(tmp_path, song, fake_engines):
    assert "detect_bpm" not in Options().fingerprint()  # manifests from before --bpm stay valid
    _, result, _ = run(Options(out_dir=tmp_path), song)
    assert result["tempo"] is None
    _, redo, _ = run(Options(out_dir=tmp_path, detect_bpm=True, bpm_range=(70.0, 140.0)), song)
    assert redo is not None  # asking for BPM is a change: not skipped
    manifest = json.loads((tmp_path / "My Song" / "stemcut.json").read_text())
    assert manifest["settings"]["bpm_range"] == [70.0, 140.0]
    assert manifest["tempo"] is None  # 3 s is too short to call a tempo


def test_options_validation():
    with pytest.raises(StemcutError):
        Options(model="nope")
    with pytest.raises(StemcutError, match="flac"):
        Options(fmt="flac", bit_depth="32f")
    with pytest.raises(StemcutError, match="BPM range"):
        Options(bpm_range=(190.0, 160.0))
    assert Options(fmt="flac").bit_depth == "24"
    assert Options(fmt="wav").bit_depth == "32f"


def test_song_names_are_unique(tmp_path):
    a, b, c = tmp_path / "x" / "Song.mp3", tmp_path / "y" / "song.wav", tmp_path / "z" / "Other.mp3"
    assert [n for _, n in song_names([a, b, c])] == ["Song", "song (2)", "Other"]


def test_one_bad_file_does_not_stop_the_batch(tmp_path, song, fake_engines):
    bad = tmp_path / "in" / "broken.mp3"
    bad.write_bytes(b"\x00" * 1000)
    rec = Recorder()
    ok, skipped, failed = Separator(Options(out_dir=tmp_path / "out"), rec).run([bad, song])
    assert (ok, skipped, failed) == (1, 0, 1)
    assert rec.names().count("file_error") == 1 and rec.names()[-1] == "summary"
