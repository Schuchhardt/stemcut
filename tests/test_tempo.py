import numpy as np
import pytest

from stemcut.tempo import Tempo, detect_tempo, parse_bpm_range

SR = 44100


def kick():
    t = np.arange(int(0.25 * SR)) / SR
    freq = 50 + 100 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 12)


def noise(seconds, decay, seed):
    t = np.arange(int(seconds * SR)) / SR
    return np.random.default_rng(seed).standard_normal(t.size) * np.exp(-t * decay)


def snare():
    return 0.6 * noise(0.2, 25, 1)


def hat():
    return 0.2 * np.diff(noise(0.04, 90, 2), prepend=0.0)


def groove(bpm, bars, hits, jitter_ms=0.0, seed=0, loop=16):
    """`hits`: (sound, sixteenth-note positions in a loop of `loop` sixteenths, 16 = a 4/4 bar)."""
    rng = np.random.default_rng(seed)
    step = 60.0 / bpm / 4
    out = np.zeros(int((bars * 16 * step + 0.5) * SR))
    for sound, positions in hits:
        for rep in range(bars * 16 // loop):
            for pos in positions:
                at = (rep * loop + pos) * step + rng.normal(0.0, jitter_ms / 1000.0)
                i = max(0, int(at * SR))
                j = min(out.size, i + sound.size)
                out[i:j] += sound[: j - i]
    t = np.arange(out.size) / SR
    out += 0.05 * sum(np.sin(2 * np.pi * f * t) for f in (220.0, 261.63, 329.63))  # a pad
    return (0.8 * out / np.abs(out).max()).astype(np.float32)


def house(bpm, bars=24, jitter_ms=0.0):
    return groove(
        bpm, bars, [(kick(), (0, 4, 8, 12)), (hat(), (2, 6, 10, 14)), (snare(), (4, 12))], jitter_ms
    )


def drum_and_bass(bpm, bars=32):
    return groove(bpm, bars, [(kick(), (0, 10)), (snare(), (4, 12)), (hat(), range(0, 16, 2))])


def dotted_kick(bpm, with_snare, bars=33):
    """A kick every beat and a half, across the bar line, over eighth-note hats (and a
    snare on 2 and 4): a 3-bar loop where the kick alone pulses at 2/3 of the tempo."""
    hits = [(kick(), range(0, 48, 6)), (hat(), range(0, 48, 2))]
    if with_snare:
        hits.append((snare(), range(4, 48, 8)))
    return groove(bpm, bars, hits, loop=48)


@pytest.mark.parametrize("bpm", [122.0, 126.5, 128.0, 140.0])
def test_quantized_tempo_is_precise(bpm):
    found = detect_tempo(house(bpm), SR)
    assert found.bpm == pytest.approx(bpm, abs=0.1)
    assert 0.0 < found.confidence <= 1.0


def test_humanized_timing_and_stereo_input():
    sig = house(124.0, jitter_ms=8.0)
    found = detect_tempo(np.stack([sig, sig]), SR)
    assert found.bpm == pytest.approx(124.0, abs=0.3)


def test_range_settles_half_time_ambiguity():
    found = detect_tempo(drum_and_bass(174.0), SR, bpm_range=(160.0, 190.0))
    assert found.bpm == pytest.approx(174.0, abs=0.2)


@pytest.mark.parametrize("bpm", [170.0, 174.0])
@pytest.mark.parametrize("with_snare", [False, True])
def test_dotted_kick_is_not_the_beat(bpm, with_snare):
    # the detector used to take the kick for the beat here (113.3 for 170, 116 for 174),
    # as it did on 40% of GiantSteps drum & bass; the beat or half of it are both fine
    found = detect_tempo(dotted_kick(bpm, with_snare), SR)
    assert any(found.bpm == pytest.approx(bpm * f, abs=0.2) for f in (1.0, 0.5)), found


def test_steady_groove_is_more_confident_than_noise():
    rng = np.random.default_rng(3)
    groove_conf = detect_tempo(house(128.0), SR).confidence
    noise_tempo = detect_tempo(rng.standard_normal(SR * 20).astype(np.float32) * 0.1, SR)
    assert noise_tempo is None or noise_tempo.confidence < groove_conf / 2


def test_silence_and_short_clips_have_no_tempo():
    assert detect_tempo(np.zeros((2, SR * 10), dtype=np.float32), SR) is None
    assert detect_tempo(house(128.0)[: SR * 2], SR) is None


def test_tempo_dict_rounds():
    assert Tempo(127.9634, 0.6789).to_dict() == {"bpm": 128.0, "confidence": 0.68}


def test_parse_bpm_range():
    assert parse_bpm_range("160-190") == (160.0, 190.0)
    assert parse_bpm_range("87.5-175") == (87.5, 175.0)
    for bad in ("fast", "190-160", "120", "0-100", "100-1000"):
        with pytest.raises(ValueError):
            parse_bpm_range(bad)
