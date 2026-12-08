# stemcut

**Split any song into clean stems — vocals, drums, bass, guitar, piano — straight from your
terminal.** Local, batch-friendly and scriptable, with key and BPM detection built in.

```bash
stemcut song.mp3
# stems/song/{vocals,drums,bass,other}.wav  + stemcut.json
```

stemcut is a command-line stem splitter built on the best open source-separation models:
Meta's **Demucs v4** (htdemucs) for the full band and **Mel-Band RoFormer** for vocals. Point it
at a file — WAV, MP3, FLAC, M4A, OGG, AIFF, even a video — or at a whole music folder, and it
writes the stems as WAV, FLAC or MP3, plus a `stemcut.json` per song with its key, Camelot code
and BPM. Everything runs on your machine: no accounts, no API keys, no uploads.

- **State-of-the-art quality.** RoFormer vocals score ~3 dB SDR above Demucs
  ([numbers](#models-and-quality)), instrumentals null perfectly against the original, and the
  stems add back up to the mix: nothing the models missed is lost.
- **Made for batches.** Models load once per run, songs already split are skipped on rerun (or
  only analyzed, if you add `--key` or `--bpm` later), and a broken file is reported without
  stopping the batch.
- **Key and BPM of a whole library** with `stemcut analyze`, no stems needed: a line per song,
  a CSV, or straight into the files' tags (TKEY/TBPM) for Rekordbox, Serato or Traktor.
- **For DJs and producers.** Presets for karaoke, acapellas, two-stem DJ sets and drumless
  practice tracks; custom mixes like `rhythm=drums+bass`; key with Camelot code; BPM precise to
  a tenth on electronic music.
- **Automatable.** `--json` streams one event per line and exit codes tell what failed: drive
  it from shell scripts, n8n, a job queue or an AI agent.
- **Runs wherever PyTorch does:** NVIDIA GPUs (CUDA), Apple Silicon (MPS) or a plain CPU.

Inspired by [StemKit](https://github.com/danielravina/stemkit), a desktop app that splits songs
from YouTube: stemcut takes its separation engine to a CLI for local files, batches and
automation (see [how it differs](#how-it-differs-from-stemkit)).

## Install

Python 3.10+. Install it as an isolated tool:

```bash
uv tool install git+https://github.com/Schuchhardt/stemcut
```

or with pipx:

```bash
pipx install git+https://github.com/Schuchhardt/stemcut
```

**PyTorch and GPUs**: the GPU is used automatically when there is one.

| Machine | What to do |
| --- | --- |
| Apple Silicon Mac | nothing: it uses MPS (the Apple GPU) |
| Linux / Windows with NVIDIA | nothing on Linux (the PyPI `torch` ships CUDA); on Windows install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) |
| CPU only (Linux) | optional, saves ~2.5 GB: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing stemcut |

**Tags** (optional): writing the key and BPM into your files (`stemcut analyze --write-tags`)
needs [mutagen](https://github.com/quodlibet/mutagen), an optional extra because it is
GPL-2.0-or-later:

```bash
uv tool install "stemcut[tags] @ git+https://github.com/Schuchhardt/stemcut"
```

**ffmpeg** is optional: without it stemcut still reads WAV, FLAC, OGG, AIFF and MP3 (through
libsndfile). With ffmpeg on the `PATH` it also reads M4A/AAC, Opus and video files, and resamples
with soxr.

`stemcut doctor` checks all of this at once.

## Usage

```bash
stemcut song.mp3                             # 4 stems with htdemucs (fast)
stemcut song.mp3 --roformer                  # vocals with Mel-Band RoFormer (the cleanest)
stemcut song.mp3 --best                      # top quality: htdemucs_ft + RoFormer
stemcut song.mp3 -m htdemucs_6s              # 6 stems: + guitar, piano
stemcut song.mp3 --best -m htdemucs_6s       # 6 stems with RoFormer vocals

stemcut song.wav -p karaoke                  # instrumental only
stemcut song.wav -p two-stems -r             # vocals + instrumental (they sum exactly to the original)
stemcut song.wav -s vocals,no_drums          # custom outputs
stemcut song.wav -s "rhythm=drums+bass"      # a sum of stems -> rhythm.wav

stemcut ~/Music/sets/ -o ~/Stems -f mp3      # a whole folder (recursive) to 320 kbps MP3
stemcut *.flac -f flac --bit-depth 24 --key  # 24-bit FLAC + key and Camelot code
stemcut song.mp3 --key --bpm                 # key and BPM in stemcut.json
stemcut ~/Music/dnb/ --bpm-range 160-190     # BPM searched within the genre's range
stemcut video.mov --sr 48000                 # stems at 48 kHz (default: the source's rate)
```

Running the same command again **skips** songs already split with the same settings (handy when
a batch gets interrupted); `--force` redoes them. Adding `--key`, `--bpm` or another `--bpm-range`
to a folder you already split **does not separate it again**: the stems are kept and only the
analysis runs, about a second per song, and it is added to `stemcut.json`. Analyses add up
(`--key` today, `--bpm` tomorrow: the manifest keeps both), and a key or BPM found by an older
version of its detector is read again on the next `--key` or `--bpm`. Changing anything that
shapes the audio (model, `--roformer`, outputs, format, `--shifts`, ...) or a missing stem file
redoes the song. A broken file does not stop the batch: it is reported and the run goes on (exit code 1 at
the end).

### Key and BPM only: `stemcut analyze`

No stems, and nothing written to your music unless you ask for tags: the key and BPM of a file,
a folder or a whole library, several songs at a time (604 two-minute previews took 2 min 12 s on
4 CPU cores).

```bash
stemcut analyze ~/Music                       # key (Camelot + name) and BPM, one line per song
stemcut analyze ~/Music --csv library.csv     # ... also as a spreadsheet, in input order
stemcut analyze ~/Music/dnb --bpm-range 160-190
stemcut analyze set.mp3 --key --json          # key only, JSON lines
```

```
 8A  Am     128.0 BPM  Artist - Track.mp3
11B  A      115.4?BPM  Other - Ballad.mp3
```

A `?` after the BPM marks a weak pulse (confidence below 0.2): check that one by ear. Folders of
stemcut's own output (with a `stemcut.json`) are skipped, only the first 10 minutes of a file are
read (enough for both detectors, and a one-hour DJ mix is not decoded whole), and `-j N` sets
how many songs run in parallel (default: 4, or fewer cores). The CSV has `file, key, camelot,
key_score, bpm, bpm_confidence, error` (and `tags`); `--json` streams `start`, a `done` (`input`,
`key`, `tempo`, `tags`, `seconds`) or `error` per song, and `summary` (with the tag counts).

#### Into the files' tags: `--write-tags`

```bash
stemcut analyze ~/Music --write-tags                  # fill in the key and BPM where missing
stemcut analyze ~/Music --overwrite-tags              # ... and replace the ones already there
stemcut analyze ~/Music --write-tags --camelot-tags   # the key as 8A instead of Am
```

The key and BPM go where DJ software looks for them: `TKEY` and `TBPM` (ID3: MP3, AIFF, WAV),
`INITIALKEY` and `BPM` (Vorbis comments: FLAC, Ogg, Opus), `initialkey` and `tmpo` (M4A). The key
is written as `Am`, `F#` or `Ebm`, the ID3 notation, or as `8A` with `--camelot-tags`; the BPM as
`128` or `126.5` (M4A only holds a whole BPM). Most DJ apps read them when a track is imported;
for tracks already in the library, reload the tags (Rekordbox: *Reload Tag*; Serato: *Rescan ID3
Tags*). An app that analyzes the track itself may show its own reading instead.

This writes into your music, so it is careful:

- **Only those two tags change.** Title, artwork, cue points and beatgrids kept in tags
  (Serato's), every other frame and the ID3 version stay as they were (a file with no tag gets
  ID3 2.3, which every DJ app and OS reads).
- **A key or BPM already there is kept** (Beatport's, Mixed In Key's...): the summary counts
  those files, and `--overwrite-tags` replaces them. The same key in another notation (`8A` for
  `Am`) does not count as different.
- **Through a copy.** A file with nothing to change is not touched. Otherwise the change is made
  on a copy next to it, which replaces it only once it reads back with the new values and the
  same audio length: interrupted or failed, the original is as it was.
- A file that cannot be tagged is reported with the reason and makes the exit code 1; its key
  and BPM are still printed.

### Comparing stems: `stemcut compare`

```bash
stemcut song.wav --best -o out                               # stemcut's stems
stemcut compare song.wav ~/Downloads/moises/song out/song    # vs another tool's export
stemcut compare song.wav moises/ out/song -o compare.md      # report to a file (--json: JSON)
```

For a commercial song there are no true stems to score against, so `compare` measures what can
be measured, and prints a Markdown report. Each folder of stems is first **aligned** to the mix
(an MP3 export is often a few ms late) and **gain-matched** to it (one gain for the whole set,
least squares), so a set exported quieter is not penalised. Then, per set and per group
(vocals, drums, bass, and the rest):

| Metric | What it says |
| --- | --- |
| mix reconstruction (dB) | how well the stems add back up to the mix (≥ 100 dB: exactly) |
| floor (dB) | the quietest 10% of 100 ms frames against the loudest 5%: how silent the stem is where it should be. Bleed raises it |
| level (dB) | the group's energy against the mix's |
| agreement with the first set (dB) | 10·log10(‖a‖² / ‖a − b‖²): SDR with the first set standing in for the truth |
| envelope correlation | of the 100 ms loudness curves: do the two sets agree on *when* each part plays |

A folder written by stemcut is read from its `stemcut.json` (only the model stems, not the
instrumental or `no_<stem>`); any other folder by file name (`Song_Vocals.mp3`, `drums.wav`,
`Keys.wav` goes to the rest), leaving out mixes, instrumentals, metronome and count-in tracks.
Agreement is symmetric and says how *different* two sets are, not which is better: with MUSDB's
true stems as the first set it is exactly the SDR that `scripts/benchmark.py` reports. Between
two tools, a low floor and a high reconstruction are the signs of the cleaner set, and listening
to where they disagree settles the rest.

### Presets (`-p`)

| Preset | Writes | For |
| --- | --- | --- |
| `all` (default) | every stem of the model | editing, remixing |
| `karaoke` | `instrumental` | karaoke and backing tracks |
| `acapella` | `vocals` | acapellas for mashups |
| `two-stems` | `vocals` + `instrumental` | DJing: the two sum bit for bit to the original |
| `drumless` | `no_drums` | drummers playing along |
| `drums-bass` | `drums_bass` | the rhythm section |

### Custom outputs (`-s`, comma separated)

- `vocals`, `drums`, `bass`, `other` (and `guitar`, `piano` with `-m htdemucs_6s`): a stem
  straight from the model.
- `instrumental`: the original mix minus the vocals. `no_<stem>` (`no_drums`, `no_bass`, …): the
  mix minus that stem. Subtracting from the mix makes a stem and its complement **null
  perfectly** against the original, and takes a single model pass: `-r -p karaoke` does not even
  load Demucs.
- `name=a+b`: a sum of stems, written as `name.<ext>`.

### Formats

| `-f` | Default | Notes |
| --- | --- | --- |
| `wav` | 32-bit float | never clips: stems can legitimately go over 0 dBFS |
| `wav --bit-depth 16/24` | | |
| `flac` | 24-bit | |
| `mp3` | 320 kbps (`--bitrate`) | LAME encoder through `lameenc`, no ffmpeg needed |

In integer formats (anything but float WAV), if a stem goes over 0 dBFS **the same gain is
applied to every stem of the song** (not a per-stem limiter), so they stay balanced and summable;
the gain is recorded as `gain_db` in the manifest.

**Sample rate (`--sr`).** The models run at 44.1 kHz, but the stems are written **at the rate of
the original** (`--sr source`, the default): a 48 kHz video soundtrack or a 96 kHz master gets
48/96 kHz stems that still add up to the original file sample for sample. `--sr 44100` or
`--sr 48000` force a rate. MP3 only holds up to 48 kHz, so a 96 kHz source becomes 48 kHz MP3
stems (and 88.2 kHz becomes 44.1 kHz). The rate written is `sample_rate` in `stemcut.json`.

**Size.** Float WAV is the default because a stem can legitimately peak above 0 dBFS (two
stems cancelling in the mix): 32-bit float keeps that without touching the gain. It costs
~21 MB per stereo minute at 44.1 kHz (~85 MB per stem for a 4-minute song, ~340 MB for 4 stems).
`--bit-depth 24` is 25% smaller and `-f flac` (24-bit) less than half, both with the shared gain
described above when a stem would clip; `-f mp3` is ~10 MB per 4-minute stem.

## Key and BPM

```bash
stemcut song.mp3 --key --bpm
stemcut ~/Music/dnb/ --bpm-range 160-190     # implies --bpm
```

Both land in `stemcut.json` and in the `done` event of `--json`:

```json
"key":   {"name": "A minor", "short": "Am", "camelot": "8A", "tonic": 9, "mode": "minor", "score": 0.81,
          "relative": {"name": "C major", "short": "C", "camelot": "8B", "score": 0.52},
          "margin": 0.29, "close": false},
"tempo": {"bpm": 128.0, "confidence": 0.67}
```

**Key**, plus the Camelot code for harmonic mixing: pure numpy, under half a second per song.
Log-frequency spectrum in 1/3 semitones → tuning estimate (a record 40 cents sharp keeps its
key) → spectral whitening, so drums and noise drop out → NNLS note salience: every frame is
explained as a sum of notes with their harmonics, so the 3rd harmonic of a C is not counted as
a G → the summed chroma is matched against the average of the Krumhansl-Kessler and Temperley
key profiles.

Measured on two datasets. GTZAN (837 clips of 10 genres with a key annotation from GTZAN-Bind,
[`scripts/key_benchmark.py`](scripts/key_benchmark.py)) is where the method was tuned, checked
on its even and odd halves. GiantSteps Key (604 two-minute Beatport previews of electronic dance
music, 85% in minor keys, [`scripts/giantsteps_benchmark.py`](scripts/giantsteps_benchmark.py))
was measured once afterwards, as an independent test:

| | Exact | MIREX score | Off by a fifth (up / down) | Relative | Parallel |
| --- | ---: | ---: | ---: | ---: | ---: |
| GTZAN: stemcut | **56.3%** | **0.642** | 3.0% / 5.6% | 4.9% | 10.8% |
| GTZAN: a plain chroma (earlier stemcut) | 20.5% | 0.358 | 18.4% / 2.7% | 10.3% | 8.1% |
| GiantSteps: stemcut | **52.6%** | **0.620** | 4.3% / 7.3% | 7.3% | 6.8% |
| GiantSteps: a plain chroma (earlier stemcut) | 20.7% | 0.342 | 16.1% / 2.2% | 7.8% | 10.1% |

The plain chroma (log magnitude of every FFT bin, Krumhansl-Kessler alone) counted harmonics
and noise like notes, and read the key a fifth up nearly as often as it got it right. By genre
the exact rate now goes from 89% (country), 71% (reggae) and 67% (rock) down to 26% (hip-hop)
and 25% (blues): dominant-seventh harmony, sparse loops and major/minor ambiguity are the hard
cases, and the most common miss left is the parallel mode (C major for C minor). On GiantSteps
it goes from 63% (electro house) and 56% (techno) down to 43% (trance) and 40% (drum & bass),
and 22% of the readings are not even a related key: one-chord loops and riffs often do not state
a key clearly, and detectors tuned on dance music do better there. Modulating or atonal music
still gets *a* key: treat it as a hint, more so on those genres.

The key `score` (how well the chroma matches the key profile) is not a confidence, unlike the
BPM's: on GiantSteps the quarter of readings with the lowest scores was right 43% of the time
and the other three 54-60%, so it does not single out the wrong ones; do not filter on it.

**Relative major or minor.** E minor and G major share every note; only how much each note
weighs tells them apart. Each reading carries its `relative` key with its own score, and the
`margin` between the two. Under 0.1 the reading is `"close": true`, shown as `9B? G` in
`stemcut analyze` and as `G major (9B) or E minor` after a split: treat both as candidates. On
GTZAN that happens on 11% of the clips, which are right 38% of the time and their relative 23%
(above 0.1: 59% and 3%); on GiantSteps, 10% of the tracks, right 35% of the time and their
relative 15% (above: 55% and 6%). Many relative mix-ups still come with a wider margin (half on
GTZAN, four in five on GiantSteps), so a clear margin is no guarantee. For harmonic mixing the
two share the Camelot number (9A, 9B), so a relative mix-up still mixes. The bass (the lowest
notes, where the tonic usually sits) was tried as a tie-breaker and not adopted: settling close
calls by it lost 1.2 points on GiantSteps; a bonus for the bass's tonic gained 1.2 on one half of
GTZAN and 1.0 on GiantSteps but lost 0.7 on the other half of GTZAN, and on neither dataset did
it reduce the relative mix-ups, the one confusion it was meant for.

The key and the BPM are read from the mix (removing the separated drums made no real
difference: 20.9% vs 19.8% exact on 86 clips with the plain chroma), so they come out the same
whether they are computed with a split or added later.

**BPM**: pure numpy, no extra dependency, about a second per song. Spectral flux over mel bands
→ autocorrelation in 8 s windows → a metrical comb that scores each candidate tempo at 1, 2 and
4 beats, with the beat divided in two and not in three, weighed by a prior around 120 BPM → the
beat period fitted over the whole track.

- **Precise.** Quantized music (house, techno, most electronic music) lands within 0.1 BPM —
  126.5 reads 126.5 — instead of on the 2-3 BPM steps of a plain autocorrelation. On
  GiantSteps, 81% of the readings at the right tempo are within 0.1 BPM of Beatport's BPM, and
  in 70% of the rest the corrected annotations change Beatport's BPM too, to a value stemcut
  is closer to.
- **`confidence`** (0-1) says how clearly the track pulses at that tempo, and it is a useful
  flag: on GTZAN, readings at 0.4 or above have the right pulse 98-100% of the time; below 0.2
  (rubato, no drums, a changing tempo) only 68%, so check those by ear.
- **Half or double time** is the typical miss: drum & bass at 174 can read 87 because its snare
  lands every other beat, and swung hip-hop at 88 can read 176. The audio alone cannot settle
  it — it is a genre convention — so `--bpm-range` limits the search, like Rekordbox's BPM
  range: `160-190` for drum & bass, `70-110` for hip-hop, `115-135` for house.
- **A dotted rhythm is not the beat.** A kick every beat and a half (drum & bass, dubstep) used
  to read as 2/3 of the tempo, 116 for 174: the comb now wants the beat to split in two, not in
  three. Music in 6/8 or 12/8 is the case where that is the wrong assumption.
- One BPM per song: a track that changes tempo gets its dominant one.

Measured on GTZAN (999 clips of 30 s, 10 genres, hand-annotated tempo from GTZAN-Rhythm) with
[`scripts/bpm_benchmark.py`](scripts/bpm_benchmark.py):

| | Accuracy1 | Accuracy2 |
| --- | ---: | ---: |
| stemcut | **71.8%** | **92.6%** |
| librosa 1.0 `feature.tempo` | 65.9% | 84.0% |

Accuracy1: within 4% of the annotated tempo. Accuracy2: the same, also accepting ×2, ×3, ×½
and ×⅓ (the right pulse at another metrical level). stemcut scores higher than librosa on
Accuracy2 in 9 of the 10 genres (disco ties at 99%) and on Accuracy1 in 8 (disco: 94% vs 95%,
reggae: 73% vs 75%).

On electronic dance music: GiantSteps Tempo (664 two-minute Beatport previews), against the
original annotations (Beatport's BPM, Knees et al. 2015) and the corrected v2 (Schreiber &
Müller 2018), with [`scripts/giantsteps_benchmark.py`](scripts/giantsteps_benchmark.py):

| Accuracy1 / Accuracy2 | v1 | v2 |
| --- | ---: | ---: |
| stemcut | **69.1% / 87.0%** | **78.8% / 94.4%** |
| stemcut before the dotted-rhythm fix | 58.0% / 71.7% | 66.9% / 78.5% |
| librosa 1.0 `feature.tempo` | 33.6% / 41.9% | 40.8% / 47.4% |

Before the fix, 13% of the tracks (40% of the drum & bass) read at 2/3 of the tempo; now 1.8%.
Its two weights were chosen on the even-numbered half of GiantSteps and on GTZAN; on the other
half, Accuracy2 (v2) went from 78.6% to 94.7%. librosa falls in the same trap more often (28%
of the tracks at 2/3), which explains much of its gap here. What is left for stemcut is mostly
half or double time: drum & bass reads 87 on 42% of the tracks, and with `--bpm-range 160-190`
its Accuracy1 goes from 52% to 85% (v2). The confidence flags less on this music: tracks below
0.2 are rare (3%), and the lowest quarter of the readings is right 89% of the time, against
95-98% for the others.

Reading the tempo from the separated drums did not help: on 100 of those clips (`--drums 10`)
the drums scored 70% / 91% and the clearer of mix and drums 71% / 94%, against 71% / 93% for the
mix. So stemcut reads the mix, and `--bpm` works the same with any preset or model.

## Models and quality

| Model | Download | Stems | Vocals | Drums | Bass | Other | Instrumental | CPU speed* |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `htdemucs` (default) | 81 MB | 4 | 9.42 | 10.89 | 8.08 | 6.66 | 14.84 | 2.9× |
| `-m htdemucs_ft` | 321 MB | 4 | 9.74 | 11.05 | **8.30** | 6.75 | 15.15 | 0.74× |
| `-m htdemucs_6s` | 53 MB | 6 | 9.34 | 10.56 | 7.33 | 6.13† | 14.78 | 3.7× |
| `--roformer` (+ htdemucs) | +913 MB | 4 | **12.76** | 11.15 | 8.03 | 7.58 | **18.09** | 0.22× |
| `--best` (ft + roformer) | 1.2 GB | 4 | **12.76** | **11.31** | 8.27 | **7.61** | **18.09** | 0.18× |
| `--best -m htdemucs_6s` | 1 GB | 6 | **12.76** | 10.56 | 7.33 | 6.83† | **18.09** | 0.22× |

SDR in dB (higher is better) with the default `--consistency auto`, measured with
[`scripts/benchmark.py`](scripts/benchmark.py) `--excerpt 20 --every 2`: 20 s from the middle of
every other track of the MUSDB18-HQ **test** split (25 tracks), mean over tracks. A stem whose
reference is silent in the excerpt is left out for that track, and the instrumental is scored
only where there are vocals (without them it is the whole mix, and its 30–50 dB would swamp the
mean). Over all 50 test tracks, Demucs alone, the vocals / instrumental are 9.32 / 15.52
(htdemucs), 9.62 / 15.81 (htdemucs_ft) and 9.27 / 15.48 (htdemucs_6s). Excerpts rather than
whole songs: good for comparing engines with each other, not a paper-grade figure.
\* 4-core x86 CPU, no GPU, 30 s excerpts (speed = seconds of audio processed per second of
compute: 2.9× = a 4-minute song in ~1.4 min; 0.22× = ~18 min). RoFormer alone runs at 0.24×;
the rows with it add both passes. A GPU (CUDA/MPS) is much faster; not measured here.
† With htdemucs_6s, `other` is scored as other + guitar + piano: MUSDB18 has no separate
guitar and piano references.

In short: **RoFormer adds ~3.3 dB SDR on vocals and instrumentals** (a big step in source
separation), but it is slow on a CPU. Without a GPU, `htdemucs` is the sweet spot, and
`-r -p karaoke` / `-r -p acapella` run RoFormer alone.

`htdemucs_ft` (321 MB, ~4× slower than htdemucs) gives somewhat cleaner stems; `htdemucs_6s`
(53 MB) adds guitar and piano, a few tenths of a dB behind on the other stems (piano is the
weakest stem). Weights are downloaded once to the
Hugging Face cache (`~/.cache/huggingface`; set `HF_HOME` to move it), or ahead of time with
`stemcut download roformer htdemucs_ft`. `stemcut models` shows what is downloaded.

### Stems that add up to the mix (`--consistency`)

Separation models do not return stems that add back up to the mix exactly: whatever they
leave out, or count twice, is simply lost. On the 50 MUSDB18-HQ test excerpts the raw stems
rebuild the mix to only 29 dB with htdemucs, 21 dB with htdemucs_ft and 20 dB with
htdemucs_6s. With RoFormer the gap is wider, because the vocals come from one model and the
rest from another: 20, 18 and 17 dB.

So by default (`--consistency auto`) stemcut puts the residual, mix − sum of the stems, back
into the stems, which then add up to the mix to float precision. **The vocals are never
changed**: mix − vocals stays exactly the instrumental the vocal model left, and giving the
vocals a share cost htdemucs_6s 0.3 dB of vocal SDR (in 35 of 47 excerpts with vocals). The
residual goes to the other stems:

- `wiener`, what `auto` picks with htdemucs and htdemucs_ft: it is shared out among drums,
  bass and other per frequency bin (4096-point STFT), in proportion to each stem's energy
  there, so each stem gets back the part of the mix that sounds like it.
- `other`, what `auto` picks with htdemucs_6s: all of it goes into `other`. Sharing it with
  6s's guitar and piano cost bass 0.17 dB (in more than half the excerpts); `other` changes
  no stem but `other`.
- `off` keeps the raw model output.

| Change in SDR, `auto` vs `off` | Mode | Drums | Bass | Other | Mix rebuilt to |
| --- | --- | ---: | ---: | ---: | ---: |
| htdemucs (50 excerpts) | wiener | +0.10 | +0.02 | −0.04 | 29 dB → exact |
| htdemucs_ft (50) | wiener | +0.03 | −0.10 | +0.07 | 21 dB → exact |
| htdemucs_6s (50) | other | 0 | 0 | **+0.45** | 20 dB → exact |
| htdemucs + RoFormer (25) | wiener | **+0.30** | −0.05 | **+0.93** | 20 dB → exact |
| htdemucs_ft + RoFormer (25) | wiener | +0.17 | +0.02 | **+0.91** | 18 dB → exact |
| htdemucs_6s + RoFormer (25) | other | 0 | 0 | **+1.34** | 17 dB → exact |

Mean change per excerpt, `scripts/benchmark.py --excerpt 20` (standard errors 0.02–0.35 dB:
with Demucs alone the changes are within noise, in bold the ones well outside it). Vocals and
instrumental are unchanged in every row. Where the models leave more out, with RoFormer vocals,
putting it back helps most. The rule was chosen on the even tracks and checked on the odd
ones; RoFormer was only run on the even ones. `stemcut.json` records the mode used
(`consistency.mode`) and how far the raw stems were from the mix (`consistency.residual_db`).

Songs split by an earlier stemcut are split again on the next run, as for any change of
settings: their stems did not add up to the mix, and were always written at 44.1 kHz.

## Automation: `--json`

With `--json`, stdout is a stream of JSON events (one per line) and the exit code says whether
anything failed — easy to consume from a script, n8n, a worker or an agent:

```bash
stemcut song.mp3 -p two-stems --key --bpm --json
```

```json
{"type": "start", "files": 1, "model": "htdemucs", "roformer": false, "device": "cpu", "outputs": ["vocals", "instrumental"], ...}
{"type": "file", "index": 1, "total": 1, "input": "song.mp3"}
{"type": "progress", "stage": "stems", "pct": 42}
{"type": "stem", "name": "vocals", "path": "stems/song/vocals.wav"}
{"type": "stem", "name": "instrumental", "path": "stems/song/instrumental.wav"}
{"type": "done", "input": "song.mp3", "out_dir": "stems/song", "files": {...}, "key": {"name": "A minor", "camelot": "8A", ...}, "tempo": {"bpm": 128.0, "confidence": 0.67}, "seconds": 18.0, "split": true}
{"type": "summary", "ok": 1, "analyzed": 0, "skipped": 0, "failed": 0, "seconds": 18.4}
```

A `done` event with `"split": false` means the stems were already there and only the key/BPM was
added (no `stem` events precede it); `analyzed` in the summary counts those songs among `ok`.
A song with nothing to do gets a `skipped` event.

Exit codes: `0` all good · `1` a file failed · `2` usage error · `130` interrupted.

Every song also gets a `stemcut.json` with its duration, key, BPM, files, device, timing and the
exact settings used (`analyzed` holds the time of the last analysis-only run, if any).

## How it works

```
input (wav/mp3/…) ──► ffmpeg or libsndfile ──► 44.1 kHz stereo float32
                                                   │
                       ┌───────────────────────────┴───────────────────────────┐
                       ▼ (--roformer, vocals wanted)                           ▼ (other stems)
         Mel-Band RoFormer (vocals, fp16 on GPU)                demucs htdemucs / _ft / _6s
                       └───────────────────────────┬───────────────────────────┘
                                                   ▼
            add up to the mix: residual → drums / bass / other (vocals untouched)
                                                   ▼
           outputs: stem · mix − stem · sum of stems ──► source rate ──► wav / flac / mp3
                                                   └──► stemcut.json (+ key / Camelot, BPM)
```

- Models load **once per run** and stay resident for the whole batch.
- On a GPU the full track stays in RAM and only the chunks go through the GPU (less VRAM).
- RoFormer works on 8 s chunks. On a GPU several go through the model at once: as many as
  fit in a third of the free memory (~1 GB each), up to 4, halved automatically if the GPU
  runs out of memory; `--batch-size N` sets it. On a CPU it is one at a time: two chunks
  together took 121 s against 56 s for one on a 4-core CPU, so batching does not pay there.
  The result is the same whatever the batch size.
- If MPS fails mid-song (ops without an Apple GPU kernel), the song finishes on the CPU
  automatically.
- Files are written atomically (`.part` + rename): an interrupted run never leaves a
  half-written stem that looks finished.

## How it differs from StemKit

Taken from StemKit: the engine combination (RoFormer for vocals + htdemucs for the rest), the
Mel-Band RoFormer model code patched for Apple Silicon, its chunked inference loop, the MPS→CPU
fallback, freeing memory between phases and the JSON event protocol.

What changes:

| | StemKit | stemcut |
| --- | --- | --- |
| Interface | Electron + React app, YouTube as the source | CLI, local files and folders, batches |
| Demucs | 4.0 with pickle weights from `dl.fbaipublicfiles.com` and a `weights_only=False` shim | 4.1: **safetensors** weights from Hugging Face, no pickle |
| Demucs progress | monkeypatches demucs' internal tqdm bars | native `apply_model` callback |
| RoFormer checkpoint | own HTTP download, `torch.load(weights_only=False)` | pinned Hugging Face revision, SHA-256 check, `weights_only=True` (never runs code from the checkpoint) |
| Normalization | unstandardized mix | the same mean/std standardization as Demucs' official `Separator` |
| Models | one Python process per song | models resident for the whole batch |
| Instrumental | sum of stems in the player | `mix − vocals`: nulls exactly, a single pass with `-r` |
| Key | Krumhansl-Kessler over a log-magnitude chroma (stemcut's first port of it: 20.5% exact on GTZAN) | tuning + whitening + NNLS note salience, two averaged profiles: 56.3% exact |
| Extras | player, pitch shift, export | output presets, custom sums, `no_<stem>`, Camelot, BPM, skip of finished songs, manifest |

## Development

```bash
uv venv && uv pip install -e ".[dev]"
pytest                                               # unit tests (fake engines, no downloads)
STEMCUT_TEST_MODELS=1 pytest tests/test_models.py    # end to end with the real models
ruff check . && ruff format --check .
python scripts/benchmark.py MUSDB_DIR --roformer     # SDR against reference stems
python scripts/bpm_benchmark.py GTZAN/genres gtzan_bind.parquet --librosa   # BPM accuracy
python scripts/key_benchmark.py GTZAN/genres gtzan_bind.parquet             # key accuracy
python scripts/giantsteps_benchmark.py key giantsteps-key-dataset            # key, electronic
python scripts/giantsteps_benchmark.py tempo giantsteps-tempo-dataset        # BPM, electronic
```

```
src/stemcut/
  cli.py          arguments, subcommands (analyze, models, doctor, download), exit codes
  pipeline.py     per-file orchestration, skip, clipping, manifest
  analysis.py     key + BPM of the mix; `stemcut analyze` (parallel workers, CSV)
  plan.py         presets and outputs (stem / mix − stem / sum)
  audio.py        decoding (ffmpeg | libsndfile), atomic wav/flac/mp3 writes
  engines/        demucs_engine.py · roformer_engine.py
  key.py          key: tuning, whitening, NNLS note salience, key profiles + Camelot
  tempo.py        BPM: spectral flux, autocorrelation, metrical comb + subdivision, period fit
  tags.py         key/BPM into ID3, Vorbis and MP4 tags, through a verified copy
  report.py       human output (progress bars) and JSON events
  vendor/         patched Mel-Band RoFormer (MIT, see THIRD_PARTY_NOTICES.md)
scripts/benchmark.py · scripts/bpm_benchmark.py · scripts/key_benchmark.py ·
scripts/giantsteps_benchmark.py
```

## Notes

- The only network traffic is downloading weights from Hugging Face the first time each model
  is used. Your audio never leaves your machine.
- Splitting copyrighted music for personal use or practice is one thing; publishing the stems is
  another: check the rights before you distribute them.
- MIT license. Third-party code and weights: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
  The optional `tags` extra installs mutagen, which is GPL-2.0-or-later.
