import json

import pytest

from stemcut import cli
from stemcut.errors import StemcutError
from stemcut.tempo import Tempo


def test_collect_inputs_walks_folders_and_skips_own_output(tmp_path):
    music = tmp_path / "music"
    (music / "album").mkdir(parents=True)
    for name in ("a.mp3", "album/b.flac", "album/notes.txt", ".hidden.wav"):
        (music / name).write_bytes(b"x")
    out = music / "stems"
    (out / "a").mkdir(parents=True)
    (out / "a" / "vocals.wav").write_bytes(b"x")  # previous output: must not be re-split
    found = cli.collect_inputs([str(music), str(music / "a.mp3")], out)
    assert [p.relative_to(music).as_posix() for p in found] == ["a.mp3", "album/b.flac"]


def test_collect_inputs_errors(tmp_path):
    with pytest.raises(StemcutError, match="not found"):
        cli.collect_inputs([str(tmp_path / "missing.mp3")], tmp_path / "out")
    (tmp_path / "empty").mkdir()
    with pytest.raises(StemcutError, match="no audio files"):
        cli.collect_inputs([str(tmp_path / "empty")], tmp_path / "out")


def test_usage_errors_exit_2(tmp_path, song, capsys):
    assert cli.main([str(song), "-o", str(tmp_path), "-s", "voice"]) == cli.EXIT_USAGE
    assert "unknown stem 'voice'" in capsys.readouterr().err
    assert cli.main([str(tmp_path / "nope.wav")]) == cli.EXIT_USAGE
    assert cli.main([str(song), "-o", str(tmp_path), "--sr", "44.1k"]) == cli.EXIT_USAGE
    assert "sample rate" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        cli.main([str(song), "--overlap", "1.5"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        cli.main([str(song), "--bpm-range", "190-160"])
    assert e.value.code == 2
    assert "--bpm-range" in capsys.readouterr().err


def test_json_protocol(tmp_path, song, fake_engines, capsys):
    code = cli.main([str(song), "-o", str(tmp_path / "out"), "-p", "two-stems", "--key", "--json"])
    assert code == cli.EXIT_OK
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    types = [e["type"] for e in events]
    assert types[0] == "start" and types[1] == "file" and types[-2:] == ["done", "summary"]
    assert events[0]["outputs"] == ["vocals", "instrumental"]
    assert [e["name"] for e in events if e["type"] == "stem"] == ["vocals", "instrumental"]
    done = events[-2]
    assert set(done["files"]) == {"vocals", "instrumental"} and done["key"]["camelot"]
    assert done["split"] is True
    assert events[-1] == {
        "type": "summary",
        "ok": 1,
        "analyzed": 0,
        "skipped": 0,
        "failed": 0,
        "seconds": events[-1]["seconds"],
    }


def test_bpm_range_implies_bpm(tmp_path, song, fake_engines, monkeypatch, capsys):
    from stemcut import analysis

    seen = {}

    def fake_tempo(audio, sr, bpm_range=None):
        seen["range"] = bpm_range
        return Tempo(174.02, 0.71)

    monkeypatch.setattr(analysis, "detect_tempo", fake_tempo)
    assert cli.main([str(song), "-o", str(tmp_path), "--bpm-range", "160-190", "--json"]) == cli.EXIT_OK
    done = [json.loads(line) for line in capsys.readouterr().out.splitlines()][-2]
    assert seen["range"] == (160.0, 190.0)
    assert done["tempo"] == {"bpm": 174.0, "confidence": 0.71}


def test_best_shortcut(tmp_path, song, fake_engines, capsys):
    assert cli.main([str(song), "-o", str(tmp_path), "--best", "--json"]) == cli.EXIT_OK
    start = json.loads(capsys.readouterr().out.splitlines()[0])
    assert start["model"] == "htdemucs_ft" and start["roformer"] is True


def test_best_keeps_an_explicit_model(tmp_path, song, fake_engines, capsys):
    args = [str(song), "-o", str(tmp_path), "--best", "-m", "htdemucs_6s", "--json"]
    assert cli.main(args) == cli.EXIT_OK
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["model"] == "htdemucs_6s" and lines[0]["roformer"] is True
    assert lines[0]["outputs"] == ["drums", "bass", "other", "vocals", "guitar", "piano"]
    assert fake_engines["roformer"].calls == 1 and fake_engines["demucs"].calls == 1


def test_failed_file_exit_code(tmp_path, song, fake_engines, capsys):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"garbage")
    assert cli.main([str(bad), str(song), "-o", str(tmp_path / "o"), "-q"]) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "bad.wav" in err and "1 split, 1 failed" in err


def test_subcommand_names_do_not_shadow_files(tmp_path, monkeypatch, song, fake_engines):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").write_bytes(song.read_bytes())  # a song literally named "models"
    assert cli.main(["models", "-o", "out", "-q"]) == cli.EXIT_OK
    assert (tmp_path / "out" / "models" / "vocals.wav").exists()


def test_human_summary_names_analysis_only_songs():
    import io

    from stemcut.report import HumanReporter

    for args, expected in (
        ((1, 0, 0, 1.0, 1), "1 analyzed (stems kept)"),
        ((3, 1, 0, 1.0, 1), "2 split, 1 analyzed (stems kept), 1 skipped"),
        ((0, 2, 0, 1.0, 0), "0 split, 2 skipped"),
    ):
        out = io.StringIO()
        HumanReporter(out).summary(*args)
        assert out.getvalue().strip().endswith(": " + expected)
