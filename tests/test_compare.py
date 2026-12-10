import json

import numpy as np
import pytest
import soundfile as sf

from stemcut import cli, compare

from .conftest import SR

SECONDS = 6.0


def noise(seed: int, gate: np.ndarray | None = None) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((2, int(SECONDS * SR))).astype(np.float32) * 0.05
    return x if gate is None else x * gate


@pytest.fixture
def song(tmp_path):
    """A mix of four noise stems (vocals silent for the first half), and its true stems."""
    gate = (np.arange(int(SECONDS * SR)) >= SECONDS * SR / 2).astype(np.float32)
    stems = {"vocals": noise(1, gate), "drums": noise(2), "bass": noise(3) * 0.5, "other": noise(4)}
    mix = sum(stems.values())
    path = tmp_path / "Song.wav"
    sf.write(path, mix.T, SR, subtype="FLOAT")
    return path, mix, stems


def write_set(folder, stems, name="{stem}.wav", scale=1.0, delay=0):
    folder.mkdir(parents=True, exist_ok=True)
    for stem, data in stems.items():
        data = np.pad(data, ((0, 0), (delay, 0)))[:, : data.shape[-1]] * scale
        sf.write(folder / name.format(stem=stem), data.T, SR, subtype="FLOAT")
    return folder


@pytest.mark.parametrize(
    "label,group",
    [
        ("vocals", "vocals"),
        ("Backing Vocals", "vocals"),
        ("Lead", "vocals"),
        ("drums", "drums"),
        ("Percussion", "drums"),
        ("Bass", "bass"),
        ("other", "rest"),
        ("Keys", "rest"),
        ("guitar", "rest"),
        ("instrumental", None),
        ("no_drums", None),
        ("No Vocals", None),
        ("Metronome", None),
        ("Count-in", None),
        ("click", None),
        ("mix", None),
    ],
)
def test_group_of(label, group):
    assert compare.group_of(label) == group


def test_stem_label_drops_the_song_name(tmp_path):
    assert compare.stem_label(tmp_path / "My Song_Vocals.mp3", "My Song") == "Vocals"
    assert compare.stem_label(tmp_path / "My Song - drums.wav", "My Song") == "drums"
    assert compare.stem_label(tmp_path / "bass.wav", "My Song") == "bass"
    # a song named after a stem does not make every file that stem
    assert compare.group_of(compare.stem_label(tmp_path / "All About That Bass - drums.wav", "x")) == "drums"


def test_a_stemcut_folder_counts_only_its_stems(tmp_path, song):
    path, mix, stems = song
    folder = write_set(tmp_path / "out", stems)
    sf.write(folder / "instrumental.wav", (mix - stems["vocals"]).T, SR, subtype="FLOAT")
    sf.write(folder / "guitar.wav", stems["other"].T * 0, SR, subtype="FLOAT")
    outputs = [{"name": s, "op": "stem", "parts": [s]} for s in (*stems, "guitar")]
    outputs.append({"name": "instrumental", "op": "minus", "parts": ["vocals"]})
    files = {o["name"]: f"{o['name']}.wav" for o in outputs}
    (folder / "stemcut.json").write_text(json.dumps({"files": files, "settings": {"outputs": outputs}}))
    found = compare.find_stems(folder, "Song")
    assert sorted(found) == ["bass", "drums", "rest", "vocals"]
    assert sorted(p.name for p in found["rest"]) == ["guitar.wav", "other.wav"]


def test_alignment_gain_and_agreement(tmp_path, song):
    path, mix, stems = song
    truth = write_set(tmp_path / "truth", stems)
    late = write_set(tmp_path / "late", stems, "Song_{stem}.wav", scale=0.5, delay=300)
    report = compare.compare(path, [truth, late])
    a, b = report["sets"]["truth"], report["sets"]["late"]
    assert a["lag_ms"] == 0 and a["gain_db"] == pytest.approx(0, abs=0.01) and a["recon_db"] > 100
    assert b["lag_ms"] == pytest.approx(300 / SR * 1000, abs=0.05)
    assert b["gain_db"] == pytest.approx(6.02, abs=0.01)
    assert b["recon_db"] > 25  # only the last 300 samples are missing (0.1% of the song)
    for g in ("vocals", "drums", "bass", "rest"):
        assert b["vs_first"][g]["agreement_db"] > 20
    # the vocals come in halfway: the same dynamics (steady noise has none to compare)
    assert b["vs_first"]["vocals"]["envelope_corr"] > 0.99
    # vocals are silent half the time: the floor of a clean stem is digital silence
    assert a["groups"]["vocals"]["floor_db"] == compare.FLOOR_LIMIT
    assert a["groups"]["drums"]["floor_db"] > -3  # steady noise: no quiet frames at all
    assert "vs_first" not in a


def test_bleed_shows_in_the_floor_and_the_agreement(tmp_path, song):
    path, mix, stems = song
    truth = write_set(tmp_path / "truth", stems)
    leaky = dict(stems, vocals=stems["vocals"] + 0.1 * stems["drums"], drums=0.9 * stems["drums"])
    leaky_dir = write_set(tmp_path / "leaky", leaky)
    report = compare.compare(path, [truth, leaky_dir])
    floor = report["sets"]["leaky"]["groups"]["vocals"]["floor_db"]
    assert -25 < floor < -15  # drums at -20 dB under the vocals' loudest frames
    assert report["sets"]["leaky"]["vs_first"]["vocals"]["agreement_db"] < 25


def test_lag_detection_both_ways():
    rng = np.random.default_rng(0)
    mix = rng.standard_normal((2, SR * 3)).astype(np.float32)
    for k in (0, 441, -441):
        late = compare.shift(mix, -k, mix.shape[-1])  # late by k samples
        assert compare.find_lag(mix, late) == k


def test_cli_markdown_json_and_errors(tmp_path, song, capsys):
    path, mix, stems = song
    a, b = write_set(tmp_path / "a", stems), write_set(tmp_path / "b", stems)
    assert cli.main(["compare", str(path), str(a), str(b)]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("# stemcut compare: Song.wav") and "## Agreement with `a` (dB)" in out
    report_path = tmp_path / "r" / "report.json"
    assert cli.main(["compare", str(path), str(a), "--json", "-o", str(report_path)]) == cli.EXIT_OK
    report = json.loads(report_path.read_text())
    assert report["reference"] == "a" and set(report["sets"]) == {"a"}
    assert cli.main(["compare", str(path), str(tmp_path / "missing")]) == cli.EXIT_USAGE
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["compare", str(path), str(empty)]) == cli.EXIT_FAILED
    assert "no stems found" in capsys.readouterr().err


def test_same_folder_names_get_told_apart(tmp_path, song):
    path, mix, stems = song
    a = write_set(tmp_path / "moises" / "Song", stems)
    b = write_set(tmp_path / "stemcut" / "Song", stems)
    assert list(compare.compare(path, [a, b])["sets"]) == ["moises/Song", "stemcut/Song"]
