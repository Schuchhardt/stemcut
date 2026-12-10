import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stemcut import audio
from stemcut.errors import StemcutError
from stemcut.key import VERSION as KEY_VERSION
from stemcut.pipeline import Options, Separator, song_names
from stemcut.report import Reporter
from stemcut.tempo import VERSION as BPM_VERSION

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


def test_roformer_vocals_plus_demucs_rest_raw(tmp_path, song, mix, fake_engines):
    opts = Options(out_dir=tmp_path, roformer=True, consistency="off")
    run(opts, song)
    assert fake_engines["roformer"].calls == 1 and fake_engines["demucs"].calls == 1
    np.testing.assert_allclose(read(tmp_path / "My Song" / "vocals.wav"), mix * 0.45, atol=1e-6)
    np.testing.assert_allclose(read(tmp_path / "My Song" / "drums.wav"), mix * 0.1, atol=1e-6)
    manifest = manifest_of(tmp_path)
    # 0.45 + 0.1 + 0.2 + 0.3: the stems overshoot the mix by 5%, -26 dB
    assert manifest["consistency"] == {"mode": "off", "residual_db": pytest.approx(-26.02, abs=0.01)}


def stems_of(tmp_path, names=("vocals", "drums", "bass", "other")):
    return {n: read(tmp_path / "My Song" / f"{n}.wav") for n in names}


def test_roformer_stems_add_up_to_the_mix(tmp_path, song, mix, fake_engines):
    run(Options(out_dir=tmp_path, roformer=True), song)
    stems = stems_of(tmp_path)
    np.testing.assert_allclose(sum(stems.values()), mix, atol=1e-6)
    # the RoFormer vocals are locked; the 5% too much comes out of the others in
    # proportion to their energy (0.1^2 : 0.2^2 : 0.3^2)
    np.testing.assert_allclose(stems["vocals"], mix * 0.45, atol=1e-6)
    for name, frac in (("drums", 0.1), ("bass", 0.2), ("other", 0.3)):
        np.testing.assert_allclose(stems[name], mix * (frac - 0.05 * frac**2 / 0.14), atol=1e-5)
    manifest = manifest_of(tmp_path)
    assert manifest["consistency"]["mode"] == "wiener"
    assert manifest["consistency"]["residual_db"] == pytest.approx(-26.02, abs=0.01)
    assert manifest["settings"]["consistency"] == "wiener"


def test_consistency_other_puts_the_residual_in_other(tmp_path, song, mix, fake_engines):
    run(Options(out_dir=tmp_path, roformer=True, consistency="other"), song)
    stems = stems_of(tmp_path)
    np.testing.assert_allclose(sum(stems.values()), mix, atol=1e-6)
    np.testing.assert_allclose(stems["drums"], mix * 0.1, atol=1e-6)
    np.testing.assert_allclose(stems["other"], mix * 0.25, atol=1e-6)


def test_a_stem_does_not_depend_on_the_outputs_asked(tmp_path, song, mix, fake_engines):
    run(Options(out_dir=tmp_path / "a", roformer=True), song)
    run(Options(out_dir=tmp_path / "b", roformer=True, stems="drums"), song)
    np.testing.assert_allclose(
        read(tmp_path / "b" / "My Song" / "drums.wav"), read(tmp_path / "a" / "My Song" / "drums.wav")
    )
    assert fake_engines["roformer"].calls == 2  # the partition needs the RoFormer vocals


def test_roformer_alone_has_nothing_to_reconcile(tmp_path, song, fake_engines):
    run(Options(out_dir=tmp_path, roformer=True, preset="two-stems"), song)
    manifest = manifest_of(tmp_path)
    assert manifest["consistency"] is None and manifest["settings"]["consistency"] == "off"
    _, again, _ = run(Options(out_dir=tmp_path, roformer=True, preset="two-stems", consistency="other"), song)
    assert again is None  # the setting changes nothing here, so nothing is redone


def test_demucs_alone_keeps_its_vocals(tmp_path, song, mix, fake_engines):
    fake_engines["demucs"].fractions = dict(fake_engines["demucs"].fractions, vocals=0.3)  # 10% missing
    run(Options(out_dir=tmp_path), song)
    stems = stems_of(tmp_path)
    np.testing.assert_allclose(sum(stems.values()), mix, atol=1e-6)
    np.testing.assert_allclose(stems["vocals"], mix * 0.3, atol=1e-6)  # untouched
    for name, frac in (("drums", 0.1), ("bass", 0.2), ("other", 0.3)):
        np.testing.assert_allclose(stems[name], mix * (frac + 0.1 * frac**2 / 0.14), atol=1e-5)
    assert manifest_of(tmp_path)["settings"]["consistency"] == "wiener"
    _, again, _ = run(Options(out_dir=tmp_path, consistency="wiener"), song)
    assert again is None  # auto is wiener here: the same stems, nothing to redo


def test_auto_puts_the_residual_in_other_with_6_stems(tmp_path, song, mix, fake_engines):
    six = dict(fake_engines["demucs"].fractions, vocals=0.25, guitar=0.05, piano=0.05)  # 5% missing
    fake_engines["demucs"].fractions = six
    run(Options(out_dir=tmp_path, model="htdemucs_6s"), song)
    stems = stems_of(tmp_path, tuple(six))
    np.testing.assert_allclose(sum(stems.values()), mix, atol=1e-6)
    np.testing.assert_allclose(stems["other"], mix * 0.35, atol=1e-6)
    for name in ("vocals", "drums", "bass", "guitar", "piano"):
        np.testing.assert_allclose(stems[name], mix * six[name], atol=1e-6)
    manifest = manifest_of(tmp_path)
    assert manifest["consistency"]["mode"] == "other" and manifest["settings"]["consistency"] == "other"


def test_changing_consistency_splits_again(tmp_path, song, fake_engines):
    run(Options(out_dir=tmp_path), song)
    _, again, _ = run(Options(out_dir=tmp_path, consistency="off"), song)
    assert again["split"] is True and fake_engines["demucs"].calls == 2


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
    opts = Options(out_dir=tmp_path, fmt="wav", bit_depth="24", consistency="off")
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
    _, result, rec = run(Options(out_dir=tmp_path, consistency="off"), song)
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


def test_bpm_off_leaves_tempo_out(tmp_path, song, fake_engines):
    _, result, _ = run(Options(out_dir=tmp_path), song)
    assert result["tempo"] is None and result["split"] is True
    manifest = json.loads((tmp_path / "My Song" / "stemcut.json").read_text())
    assert manifest["settings"]["detect_bpm"] is False and manifest["tempo"] is None


def manifest_of(tmp_path):
    return json.loads((tmp_path / "My Song" / "stemcut.json").read_text())


def stem_mtimes(tmp_path):
    return {p.name: p.stat().st_mtime_ns for p in (tmp_path / "My Song").glob("*.wav")}


def fake_tempo(monkeypatch, bpm=128.0):
    """Count tempo calls and return a fixed tempo (the 3 s test song is too short)."""
    from stemcut import analysis
    from stemcut.tempo import Tempo

    seen = []

    def detect(audio, sr, bpm_range=None):
        seen.append(bpm_range)
        return Tempo(bpm if bpm_range is None else bpm_range[1] - 10, 0.8)

    monkeypatch.setattr(analysis, "detect_tempo", detect)
    return seen


def test_asking_for_bpm_later_only_analyzes(tmp_path, song, fake_engines, monkeypatch):
    seen = fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path), song)
    before, created = stem_mtimes(tmp_path), manifest_of(tmp_path)["created"]
    _, result, rec = run(Options(out_dir=tmp_path, detect_bpm=True), song)
    assert fake_engines["demucs"].calls == 1  # no second split
    assert result["split"] is False and result["tempo"] == {"bpm": 128.0, "confidence": 0.8}
    assert set(result["files"]) == {"drums", "bass", "other", "vocals"}
    assert "stem" not in rec.names() and "stage" not in rec.names()  # nothing separated or written
    assert stem_mtimes(tmp_path) == before  # stems untouched
    manifest = manifest_of(tmp_path)
    assert manifest["tempo"] == result["tempo"] and manifest["created"] == created
    assert manifest["analyzed"] and manifest["settings"]["detect_bpm"] is True
    assert seen == [None]


def test_analyses_add_up_and_are_not_repeated(tmp_path, song, fake_engines, monkeypatch):
    seen = fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path, detect_bpm=True), song)
    _, with_key, _ = run(Options(out_dir=tmp_path, detect_key=True), song)  # adds key, keeps tempo
    assert with_key["split"] is False and with_key["key"]["camelot"] and with_key["tempo"]["bpm"] == 128.0
    assert len(seen) == 1  # the tempo was not read again
    for opts in (Options(out_dir=tmp_path), Options(out_dir=tmp_path, detect_key=True, detect_bpm=True)):
        _, again, rec = run(opts, song)
        assert again is None and "file_skipped" in rec.names()
    manifest = manifest_of(tmp_path)
    assert manifest["key"] == with_key["key"] and manifest["tempo"]["bpm"] == 128.0
    assert manifest["settings"]["detect_key"] is True and manifest["settings"]["detect_bpm"] is True
    assert fake_engines["demucs"].calls == 1 and len(seen) == 1


def test_bpm_range_reruns_only_when_it_changes(tmp_path, song, fake_engines, monkeypatch):
    seen = fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path, detect_bpm=True, bpm_range=(160.0, 190.0)), song)
    _, same, _ = run(Options(out_dir=tmp_path, detect_bpm=True, bpm_range=(160.0, 190.0)), song)
    _, plain, _ = run(Options(out_dir=tmp_path, detect_bpm=True), song)  # takes the earlier reading
    assert same is None and plain is None and seen == [(160.0, 190.0)]
    _, other, _ = run(Options(out_dir=tmp_path, detect_bpm=True, bpm_range=(70.0, 140.0)), song)
    assert other["split"] is False and other["tempo"]["bpm"] == 130.0
    assert manifest_of(tmp_path)["settings"]["bpm_range"] == [70.0, 140.0]
    assert fake_engines["demucs"].calls == 1


def test_audio_change_or_missing_stem_splits_again(tmp_path, song, fake_engines, monkeypatch):
    fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path), song)
    _, changed, _ = run(Options(out_dir=tmp_path, shifts=2, detect_bpm=True), song)
    assert changed["split"] is True and fake_engines["demucs"].calls == 2
    (tmp_path / "My Song" / "bass.wav").unlink()
    _, missing, _ = run(Options(out_dir=tmp_path, shifts=2, detect_key=True), song)
    assert missing["split"] is True and fake_engines["demucs"].calls == 3
    _, forced, _ = run(Options(out_dir=tmp_path, shifts=2, detect_bpm=True, force=True), song)
    assert forced["split"] is True and fake_engines["demucs"].calls == 4


def test_manifest_from_before_bpm_is_still_valid(tmp_path, song, fake_engines, monkeypatch):
    fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path), song)
    path = tmp_path / "My Song" / "stemcut.json"
    old = manifest_of(tmp_path)
    for k in ("detect_bpm", "bpm_version", "bpm_range"):
        del old["settings"][k]
    del old["tempo"]
    path.write_text(json.dumps(old))
    _, skipped, _ = run(Options(out_dir=tmp_path), song)
    _, added, _ = run(Options(out_dir=tmp_path, detect_bpm=True), song)
    assert skipped is None and added["split"] is False and fake_engines["demucs"].calls == 1


def test_key_from_an_older_detector_is_read_again(tmp_path, song, fake_engines):
    run(Options(out_dir=tmp_path, detect_key=True), song)
    path = tmp_path / "My Song" / "stemcut.json"
    old = manifest_of(tmp_path)
    assert old["settings"]["key_version"] == KEY_VERSION
    del old["settings"]["key_version"]  # as written before the detector was versioned
    old["key"] = {"name": "stale"}
    path.write_text(json.dumps(old))
    _, plain, _ = run(Options(out_dir=tmp_path), song)
    assert plain is None  # no key asked for: nothing to do
    _, again, _ = run(Options(out_dir=tmp_path, detect_key=True), song)
    assert again["split"] is False and again["key"]["camelot"] and fake_engines["demucs"].calls == 1
    assert manifest_of(tmp_path)["settings"]["key_version"] == KEY_VERSION
    _, done, _ = run(Options(out_dir=tmp_path, detect_key=True), song)
    assert done is None


def test_bpm_from_an_older_detector_is_read_again(tmp_path, song, fake_engines, monkeypatch):
    fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path, detect_bpm=True), song)
    path = tmp_path / "My Song" / "stemcut.json"
    old = manifest_of(tmp_path)
    assert old["settings"]["bpm_version"] == BPM_VERSION
    del old["settings"]["bpm_version"]  # as written before the detector was versioned
    old["tempo"] = {"bpm": 116.0, "confidence": 0.5}
    path.write_text(json.dumps(old))
    _, again, _ = run(Options(out_dir=tmp_path, detect_bpm=True), song)
    assert again["split"] is False and again["tempo"]["bpm"] != 116.0 and fake_engines["demucs"].calls == 1
    assert manifest_of(tmp_path)["settings"]["bpm_version"] == BPM_VERSION
    _, done, _ = run(Options(out_dir=tmp_path, detect_bpm=True), song)
    assert done is None


def test_summary_counts_analysis_only_songs(tmp_path, song, fake_engines, monkeypatch):
    fake_tempo(monkeypatch)
    run(Options(out_dir=tmp_path), song)
    rec = Recorder()
    assert Separator(Options(out_dir=tmp_path, detect_bpm=True), rec).run([song]) == (1, 0, 0)
    name, args = rec.events[-1]
    assert name == "summary" and args[:3] == (1, 0, 0) and args[4] == 1


def song_at(tmp_path, sr, seconds=3.0):
    path = tmp_path / "in" / "My Song.wav"
    path.parent.mkdir(exist_ok=True)
    sf.write(path, make_mix(seconds, sr=sr).T, sr, subtype="FLOAT")
    return path


@pytest.mark.parametrize("roformer", [False, True])
def test_stems_keep_the_source_rate_and_add_up_to_it(tmp_path, fake_engines, roformer):
    path = song_at(tmp_path, 48000)
    original = sf.read(path, dtype="float32")[0].T
    opts = Options(out_dir=tmp_path / "out", roformer=roformer, stems="vocals,drums,bass,other,instrumental")
    _, result, _ = run(opts, path)
    stems = {name: sf.read(f, dtype="float32") for name, f in result["files"].items()}
    assert {sr for _, sr in stems.values()} == {48000}
    data = {name: d.T for name, (d, _) in stems.items()}
    assert data["vocals"].shape == original.shape
    # the four stems rebuild the original 48 kHz file, and the instrumental nulls against it
    np.testing.assert_allclose(
        sum(data[s] for s in ("vocals", "drums", "bass", "other")), original, atol=1e-5
    )
    np.testing.assert_allclose(data["vocals"] + data["instrumental"], original, atol=1e-6)
    manifest = json.loads((tmp_path / "out" / "My Song" / "stemcut.json").read_text())
    assert manifest["sample_rate"] == 48000 and manifest["settings"]["sample_rate"] == "source"
    assert manifest["duration"] == pytest.approx(3.0, abs=1e-3)


def test_sample_rate_asked_for(tmp_path, song, fake_engines):
    _, result, _ = run(Options(out_dir=tmp_path, sample_rate="48000"), song)
    info = sf.info(result["files"]["vocals"])
    assert info.samplerate == 48000 and info.frames == 144000  # 3 s
    _, again, _ = run(Options(out_dir=tmp_path, sample_rate=48000), song)
    assert again is None  # the same setting, however it was spelled
    _, changed, _ = run(Options(out_dir=tmp_path), song)
    assert changed["split"] is True and sf.info(changed["files"]["vocals"]).samplerate == SR


def test_mp3_at_a_rate_it_cannot_hold(tmp_path, fake_engines):
    path = song_at(tmp_path, 96000, seconds=1.0)
    _, result, _ = run(Options(out_dir=tmp_path / "out", fmt="mp3", preset="acapella"), path)
    assert json.loads((tmp_path / "out" / "My Song" / "stemcut.json").read_text())["sample_rate"] == 48000
    assert all(audio.probe_rate(Path(f)) == 48000 for f in result["files"].values())


def test_options_validation():
    with pytest.raises(StemcutError):
        Options(model="nope")
    with pytest.raises(StemcutError, match="flac"):
        Options(fmt="flac", bit_depth="32f")
    with pytest.raises(StemcutError, match="BPM range"):
        Options(bpm_range=(190.0, 160.0))
    with pytest.raises(StemcutError, match="consistency"):
        Options(consistency="maybe")
    for bad in ("44.1k", "100", "0"):
        with pytest.raises(StemcutError, match="sample rate"):
            Options(sample_rate=bad)
    with pytest.raises(StemcutError, match="batch size"):
        Options(batch_size=0)
    # how many chunks go through the GPU at once does not change the stems
    assert Options(batch_size=4).audio_settings() == Options().audio_settings()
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
