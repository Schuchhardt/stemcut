import csv
import json

import numpy as np
import pytest
import soundfile as sf

from stemcut import analysis, audio, cli
from stemcut.tempo import Tempo

from .conftest import SR, make_mix


@pytest.fixture
def library(tmp_path):
    """Two songs, a broken file, and a folder and a flat file of earlier stemcut output."""
    music = tmp_path / "music"
    (music / "b").mkdir(parents=True)
    sf.write(music / "a.wav", make_mix(8.0).T, SR, subtype="FLOAT")
    sf.write(music / "b" / "c.wav", make_mix(5.0).T, SR, subtype="FLOAT")
    stems = music / "stems" / "a"
    stems.mkdir(parents=True)
    sf.write(stems / "vocals.wav", make_mix(1.0).T, SR)
    (stems / "stemcut.json").write_text("{}")
    sf.write(music / "b" / "c - drums.wav", make_mix(1.0).T, SR)
    (music / "b" / "c.stemcut.json").write_text("{}")
    return music


@pytest.fixture
def fake_tempo(monkeypatch):
    seen = []

    def detect(audio, sr, bpm_range=None):
        seen.append(bpm_range)
        return Tempo(174.0 if bpm_range else 87.0, 0.15 if bpm_range is None else 0.7)

    monkeypatch.setattr(analysis, "detect_tempo", detect)
    return seen


def test_skips_stemcut_output(library):
    found = cli.collect_inputs([str(library)], None)
    assert [p.relative_to(library).as_posix() for p in found] == ["a.wav", "b/c.wav"]
    assert cli.is_stemcut_output(library / "stems" / "a" / "vocals.wav")
    assert cli.is_stemcut_output(library / "b" / "c - drums.wav")
    assert not cli.is_stemcut_output(library / "a.wav")


def test_analyze_prints_a_line_per_song_and_writes_csv(library, fake_tempo, tmp_path, capsys):
    out_csv = tmp_path / "report" / "lib.csv"
    code = cli.main(["analyze", str(library), "--csv", str(out_csv), "-j", "1"])
    assert code == cli.EXIT_OK
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert len(lines) == 2 and lines[0].endswith("a.wav") and lines[1].endswith("c.wav")
    assert "87.0?BPM" in lines[0]  # weak pulse flagged
    assert "Analyzed 2 songs" in captured.err and "check that BPM by ear" in captured.err
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert [r["file"] for r in rows] == [str(library / "a.wav"), str(library / "b" / "c.wav")]
    assert rows[0]["camelot"] and rows[0]["bpm"] == "87.0" and rows[0]["error"] == ""
    assert not list(library.rglob("*.part")) and not (library / "a").exists()  # nothing written there


def test_analyze_json_protocol_and_failures(library, fake_tempo, capsys):
    (library / "broken.mp3").write_bytes(b"\x00" * 1000)
    code = cli.main(["analyze", str(library), "--bpm-range", "160-190", "--json", "-j", "1"])
    assert code == cli.EXIT_FAILED
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0] == {"type": "start", "files": 3, "analyses": ["bpm"], "jobs": 1}
    done = [e for e in events if e["type"] == "done"]
    assert len(done) == 2 and all("key" not in e for e in done)  # --bpm-range alone: BPM only
    assert done[0]["tempo"] == {"bpm": 174.0, "confidence": 0.7} and fake_tempo == [(160.0, 190.0)] * 2
    assert [e["type"] for e in events].count("error") == 1
    assert events[-1]["type"] == "summary" and (events[-1]["ok"], events[-1]["failed"]) == (2, 1)


def test_key_only(library, capsys):
    assert cli.main(["analyze", str(library / "a.wav"), "--key", "--json", "-j", "1"]) == cli.EXIT_OK
    done = [json.loads(x) for x in capsys.readouterr().out.splitlines() if '"done"' in x][0]
    assert done["key"]["camelot"] and "tempo" not in done


def test_parallel_workers_match_a_single_process(library, capsys):
    cli.main(["analyze", str(library), "--json", "-j", "1"])
    one = {
        e["input"]: e for e in map(json.loads, capsys.readouterr().out.splitlines()) if e["type"] == "done"
    }
    cli.main(["analyze", str(library), "--json", "-j", "2"])
    two = {
        e["input"]: e for e in map(json.loads, capsys.readouterr().out.splitlines()) if e["type"] == "done"
    }
    assert one.keys() == two.keys()
    for path in one:
        assert (one[path]["key"], one[path]["tempo"]) == (two[path]["key"], two[path]["tempo"])


def test_usage_errors(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["analyze", str(tmp_path), "-j", "0"])
    assert e.value.code == cli.EXIT_USAGE
    assert cli.main(["analyze", str(tmp_path / "missing")]) == cli.EXIT_USAGE


@pytest.mark.parametrize("ffmpeg", [True, False])
def test_decode_reads_only_the_start(tmp_path, monkeypatch, ffmpeg):
    if not ffmpeg:
        monkeypatch.setenv("STEMCUT_FFMPEG", str(tmp_path / "no-ffmpeg-here"))
    elif audio.ffmpeg_path() is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "long.wav"
    sf.write(path, make_mix(5.0).T, SR, subtype="FLOAT")
    data = audio.decode(path, max_seconds=2)
    assert data.shape == (2, 2 * SR)
    assert np.allclose(data, audio.decode(path)[:, : 2 * SR], atol=1e-4)
