import pytest

from stemcut.engines import DEMUCS_MODELS
from stemcut.plan import Output, PlanError, build_outputs, required_stems

FOUR = DEMUCS_MODELS["htdemucs"].stems
SIX = DEMUCS_MODELS["htdemucs_6s"].stems


def test_default_is_every_model_stem():
    outs = build_outputs(FOUR)
    assert [o.name for o in outs] == ["drums", "bass", "other", "vocals"]
    assert all(o.op == "stem" for o in outs)


def test_six_stem_model_default():
    assert [o.name for o in build_outputs(SIX)][-2:] == ["guitar", "piano"]


def test_karaoke_needs_only_vocals():
    outs = build_outputs(FOUR, preset="karaoke")
    assert outs == [Output("instrumental", "minus", ("vocals",))]
    assert required_stems(outs) == {"vocals"}


def test_presets():
    assert [o.name for o in build_outputs(FOUR, preset="two-stems")] == ["vocals", "instrumental"]
    assert build_outputs(FOUR, preset="drumless") == [Output("no_drums", "minus", ("drums",))]
    assert build_outputs(FOUR, preset="drums-bass") == [Output("drums_bass", "sum", ("drums", "bass"))]
    assert required_stems(build_outputs(FOUR, preset="acapella")) == {"vocals"}


def test_custom_specs():
    outs = build_outputs(FOUR, stems="vocals, no_bass ,rhythm=drums+bass")
    assert outs == [
        Output("vocals", "stem", ("vocals",)),
        Output("no_bass", "minus", ("bass",)),
        Output("rhythm", "sum", ("drums", "bass")),
    ]
    assert required_stems(outs) == {"vocals", "bass", "drums"}


def test_unknown_stem_lists_alternatives():
    with pytest.raises(PlanError, match="Available: drums, bass, other, vocals"):
        build_outputs(FOUR, stems="voice")


def test_guitar_hints_six_stem_model():
    with pytest.raises(PlanError, match="htdemucs_6s"):
        build_outputs(FOUR, stems="guitar")
    assert build_outputs(SIX, stems="guitar")[0].parts == ("guitar",)


@pytest.mark.parametrize("spec", ["=drums", "x=", "bad name=drums", "x=drums+nope", "vocals,vocals"])
def test_invalid_specs(spec):
    with pytest.raises(PlanError):
        build_outputs(FOUR, stems=spec)


def test_unknown_preset():
    with pytest.raises(PlanError):
        build_outputs(FOUR, preset="nope")
