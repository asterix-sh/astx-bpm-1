# ASTX-BPM-1

A small neural network that listens to music and says its tempo in beats a minute. It is made to run live: it
hears audio a block at a time, gives a first answer four seconds in, and settles on an exact one within about ten.
It has 97,057 weights (0.4 MB), needs no GPU and no libraries, and gets through a four-minute song in about two
seconds on one CPU core.

On 3,267 test files it never trained on, set beside seven other tempo finders given the same audio, it is right
(within 4% of the labelled tempo) on **85.5%**, against 80.0% for the next best. It is clearly ahead on dance
music, pop and rock and above all producers' loops, level with the best on GTZAN's ten genres, and behind on
ballroom dance music and on older acoustic music (classical, jazz). The full table, and what it does and does not show, is under
[Results](#results).

This is version 1, frozen on 2026-11-28: the weights here will not change under this name. Its sibling for key and
scale is ASTX-KS-1.

## Contents

- `src/`: the model in plain C++20, with no dependencies: features, network, and the finder that runs them live.
- `weights/tempo_network.bin`: the weights as the C++ reads them. `tempo_network.pt` is the same for PyTorch.
- `training/`: the scripts that built the dataset and trained the network.
- `benchmark/`: the scripts that ran every model on the same files.
- `tests/cli.sh`: checks of the command line on tones it makes with ffmpeg (`tests/cli.sh build/astx_bpm`).

## Using it

It needs a C++20 compiler, CMake, and `ffmpeg` and `ffprobe` on the PATH to read audio files.

```bash
cmake -B build && cmake --build build
```

```bash
build/astx_bpm --check
```

```bash
build/astx_bpm --tempo song.mp3
```

`--check` holds the build's arithmetic to PyTorch's on a made-up input (they agree to about 0.00006).
`--tempo` prints the tempo every five seconds as the file plays and once more at its end, with how sure it is from 0 to 1, and a second
answer when twice or half the tempo is nearly as likely (see "Half or double"):

```
song.mp3
  5 s: 128.00 bpm, 0.16
  10 s: 128.00 bpm, 0.96
  15 s: 128.00 bpm, 0.96
```

Any file that ffprobe or ffmpeg cannot read is named on stderr, the rest are still answered, and the exit status is 1.
`--mel-features <folder> <file>...` writes each file's features to `<folder>/<name>.f32`; it writes nothing and exits 1
if two files share a name, and exits 1 if a file cannot be read or written, leaving no part-written `.f32`.

In your own program, use `TempoFinder` (`src/TempoFinder.h`): `prepare (sampleRate)`, then `push (samples, count)`
with mono audio as it arrives, and read `estimate()`. Nothing is allocated after `prepare`. In an audio plugin,
run it on a thread of its own, not the audio thread.

## How it works

It hears twelve seconds at a time, in three steps.

**1. Pulses.** The audio is mixed to mono and resampled to 11,025 Hz. About 43 times a second (a 1,024-sample
Hann window every 256 samples) the magnitude spectrum is summed into 40 bands evenly spaced on the mel scale from
30 Hz to 5 kHz and log-compressed (`ln (1 + x)`). Three layers of convolutions over bands and frames (3 by 5, 3 by
5 and 3 by 3; 16, 32 and 32 maps; the bands halved after each) and one last layer over what is left turn each
frame into 16 numbers: 16 signals over time. Nothing tells these signals what to be. Training makes them whatever
about the sound best marks its beats.

**2. Echoes.** For each signal, how alike it is to itself moved later by every delay up to six seconds: its
autocorrelation over the window, with the mean taken off, each delay averaged over the frames that overlap, and
divided by the signal's own strength. A steady beat shows as a peak at its period and at every multiple of it.
The echoes are read at 740 delays evenly spaced on a log scale from 2.5 to 260 frames. Nothing in this step is
trained.

**3. Scores.** Seven layers of convolutions along the delays (5 taps and 48 maps each, every layer looking twice
as far as the one before) give a score to each of 256 tempos from 50 to 250 bpm, spaced on the same log scale,
0.63% apart. Four learned channels beside the echoes tell the layers where on the scale they are.

Why this shape. Sliding along a log scale of delays is the same as changing the tempo, so whatever the last step
learns about one tempo it knows about every tempo. And the middle step builds in what a tempo is (something that
repeats), so the trained parts can be small and learn from little music. The first run, on about 10,000 files,
took six minutes to train and already beat every model in the table below on most sets.

**Live.** `TempoFinder` makes the pulses a frame at a time as audio arrives (each layer keeps only the few frames
its kernel spans). Once a second, from four seconds in, it works out the echoes and scores for the last twelve
seconds and adds them to an average that remembers about twenty seconds. The tempo shown changes only when
another's average is clearly higher (0.5 in mean log chance), so it does not flicker.

**Exactness.** The scores are a little under a beat a minute apart, so the answer is then made exact: a comb of
the beat's multiples is slid along the echoes of the last 24 seconds, read four times finer than the frames by
band-limited interpolation, to within 2% either side of the scored tempo, and the best fit is taken. On producers'
loops this took the share of right answers within 0.1 bpm of the label from about half to 94 to 100%. An answer
within 0.15 of a whole number is given as that number, since music is made at whole tempos far more often than
not; one further off is left alone, since a sample that was stretched really is at 148.3.

**Half or double.** Most of what any tempo finder gets wrong is a tempo heard at half or twice what people would
write down. There is no rule for it here: the tempo given is the one the network scores highest, which is what
the people who labelled its training music would have written. An earlier version doubled slow answers when twice
the tempo scored nearly as high, for finished trap and drill at 150 heard at 75; trained on more music, the
network gets those right by itself, and the rule then only over-doubled (see below).

What it does instead is offer a second answer. When twice or half the tempo scores nearly as high (within 0.75 in
mean log chance), `estimate().alternative` holds it, and `--tempo` prints it as "or 150". On the 3,267 test files
a second answer is offered about one time in ten; when the tempo given is wrong, the second answer is the right
one three times in ten (139 of 474). Shown to people as "75, or 150", that turns a wrong answer into a choice.

**How sure.** The confidence is the share of chance within about 2% of the answer, ramped up over the first six
seconds of answers. Measured on an earlier run of the same recipe over 1,753 test files: answers given under 0.3
were right 24% of the time; 0.3 to 0.5, 54%; 0.5 to 0.7, 74%; 0.7 to 0.85, 85%; 0.85 to 0.95, 95%; over 0.95,
100%.

## Training

Each example is a twelve-second stretch of a file:

- played faster or slower by up to a quarter, by squeezing or spreading its frames, with its label moved to match;
- at a random loudness (-30 to +3 dB) and spectral tilt (up to 6 dB either way), with one stretch of bands blanked;
- three times in ten starting with silence for up to two thirds of the window, as is heard live when the music has
  only just begun. Without this the answers in the first ten seconds were poor: on GTZAN, right at ten seconds
  went from 40% to 71% when it was added.

The target is a bell 1.5 scores wide round the right tempo. AdamW, weight decay 0.01, one-cycle learning rate to
0.002, batch 64, 60 epochs of 300 steps, mixed precision. The weights kept are a running average of the training
weights, at the epoch that did best on held-back files. One run takes six to ten minutes on an RTX 5070.

The features are made by the same C++ that runs the model (`astx_bpm --mel-features`), so training hears exactly
what use will.

### Data

| Set | Trained on | Held back | Test | Tempo from |
| --- | --- | --- | --- | --- |
| GiantSteps-MTG (dance previews) | 1,031 | 126 | | Schreiber and Müller 2018 |
| GiantSteps tempo (dance previews) | | | 661 | corrected annotations, Schreiber and Müller 2018 |
| GTZAN (ten genres) | 687 | 109 | 198 | Percival and Tzanetakis 2014 |
| Freesound Loop Dataset | 5,868 | 872 | 1,708 | the uploader |
| Looperman loops | 1,399 | 124 | | the uploader |
| Producers' loops, three collections, named by their makers | 1,188 | 136 | 288 | the file name |
| A fourth producer's loops, a maker never trained on | | | 69 | the file name |
| Type beats (finished instrumentals) | 61 | 5 | 14 | the title |
| The author's own finished songs | | | 51 | the author |
| Ballroom (ISMIR 2004) | 376 | | 322 | the ISMIR 2004 annotations |
| Extended Ballroom (thirteen dances), less every track that is a Ballroom recording | 3,372 | 394 | | Marchand and Peeters 2016 (v1.1) |
| ACM Mirum (pop, rock and more) | 968 | 164 | 278 | Percival and Tzanetakis 2014 |
| Hainsworth (rock, jazz, classical, folk and more) | | | 222 | Hainsworth 2004 |
| Groove MIDI Dataset audio (real drummers to a click, 4/4) | 1,016 | 3 | | the dataset |
| Lakh MIDI songs, rendered with soundfonts | 14,503 | | 466 | the MIDI file |

A loop shorter than thirty seconds whose length is a whole number of beats at its tempo is repeated to thirty
seconds, as a loop is heard in a song (an mp3's padding is cut off first). One that is not is used as it is if it
is at least eight seconds long. Songs are cut at five minutes. Which part a file falls in comes from a hash of its
name, so it is the same every time.

MIDI songs: of 178,561 files in the Lakh collection, 66,310 pass these rules, and the first 15,000 by name were
rendered: one tempo from first note to last; counted in quarter notes; drums; at least 300 notes and a minute
long; and at least 85% of notes starting on a sixteenth or a triplet eighth of the file's own grid. The last rule
throws out performances recorded into a sequencer left at its default tempo.

Extended Ballroom's own download script fetches its audio from a site that no longer serves it. The audio used
here is a copy kept on GitHub (Pliploop/AllTempo), with ACM Mirum's and Hainsworth's; every one of Extended
Ballroom's 4,180 files matches the MD5 in the set's own metadata. Extended Ballroom holds recordings that are also
in Ballroom, under other names: `training/ballroom_overlap.py` compares Chromaprint fingerprints and leaves out
the 414 tracks that share any real part of their fingerprint with a Ballroom recording, so that Ballroom's test
half is music the model has not heard.

Share of training examples from each pool in the released weights: dance previews 15%, GTZAN 11%, Freesound loops
19%, producers' loops 16%, type beats 4%, Looperman 9%, MIDI 8%, drums 3%, Ballroom 2%, Extended Ballroom 6%, ACM
Mirum 7%.

## Results

Every model was given the same audio: the test files prepared as above, at most 700 a set, 3,267 in all. A model
is right when its tempo is within 4% of the label. ASTX-BPM-1 is run through the C++ in this repository, heard
from the start of the file, and the answer at the end is scored.

| Test (files) | ASTX-BPM-1 | TempoCNN deepsquare | TempoCNN deeptemp | Beat This | Essentia multifeature | madmom | Essentia Percival | librosa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GiantSteps tempo (661) | **90.9%** | 87.1% | 88.4% | 83.5% | 59.9% | 65.1% | 50.8% | 40.8% |
| GTZAN, test fifth (198) | 71.2% | 68.7% | 64.6% | 65.7% | 66.7% | **71.7%** | 69.7% | 56.6% |
| Freesound loops (700) | **76.9%** | 70.1% | 72.1% | 51.6% | 62.0% | 54.6% | 65.7% | 51.1% |
| Ballroom, test half (322) | 88.2% | 90.7% | 88.8% | **95.3%** | 67.4% | 83.2% | 62.4% | 52.5% |
| ACM Mirum, test fifth (276) | **88.0%** | 81.5% | 77.2% | 84.4% | 65.2% | 81.5% | 68.8% | 55.1% |
| Hainsworth, never trained on (222) | 77.5% | 78.8% | 72.1% | **83.8%** | 74.3% | 80.6% | 68.9% | 69.4% |
| MIDI songs (466) | **89.5%** | 85.8% | 85.8% | 86.5% | 80.5% | 80.9% | 80.0% | 76.0% |
| Producers' loops A (98) | **83.7%** | 63.3% | 59.2% | 44.9% | 64.3% | 25.5% | 42.9% | 69.4% |
| Producers' loops B (180) | **96.7%** | 78.3% | 71.1% | 63.9% | 73.3% | 34.4% | 19.4% | 68.9% |
| Producers' loops C (10) | **90.0%** | 60.0% | 60.0% | 60.0% | 80.0% | 20.0% | 50.0% | 70.0% |
| Loops by an unseen maker (69) | **100%** | 82.6% | 79.7% | 66.7% | 89.9% | 37.7% | 27.5% | 78.3% |
| Type beats (14) | **100%** | 35.7% | 71.4% | 35.7% | 50.0% | 7.1% | 14.3% | 42.9% |
| The author's songs (51) | 96.1% | 96.1% | 96.1% | 92.2% | **98.0%** | 78.4% | 94.1% | 94.1% |
| **All (3,267)** | **85.5%** | 80.0% | 79.0% | 74.5% | 68.0% | 66.1% | 61.3% | 57.4% |

Counting twice, three times, a half and a third of the label as right too: ASTX-BPM-1 94.3%, TempoCNN deepsquare
91.8%, madmom 91.7%, TempoCNN deeptemp 90.7%, Essentia multifeature 88.1%, Beat This 87.9%, Essentia Percival
86.6%, librosa 70.7%.

How the others were run:

| Model | Version and settings |
| --- | --- |
| TempoCNN (Schreiber and Müller) | `essentia-tensorflow` 2.1b6, `TempoCNN` with `deepsquare-k16-3.pb` and `deeptemp-k16-3.pb`, the global tempo |
| Beat This (Foscarin, Schlüter and Widmer) | `beat_this`, checkpoint `final0`, no DBN; tempo is 60 over the median gap between beats |
| madmom (Böck et al.) | 0.17.dev0, `RNNBeatProcessor` then `TempoEstimationProcessor (fps=100)`, the first tempo |
| Essentia multifeature and Percival | `RhythmExtractor2013 (method="multifeature")` and `PercivalBpmEstimator` |
| librosa | 0.11, `librosa.feature.tempo` with its defaults |

### What this table does and does not show

- **It is one benchmark, built by the people who built the model.** The sets lean towards the music the model was
  made for: dance music and producers' loops. A benchmark of ballroom, jazz and classical would put it lower.
- **Older acoustic music and ballroom are where it trails.** On Hainsworth (rock, jazz, classical, folk), never
  trained on, Beat This, madmom and TempoCNN deepsquare all do better. On Ballroom it went from 67% before any
  ballroom training to 79% with half of Ballroom and 88% with Extended Ballroom too, still behind Beat This's 95%.
- **Trained on none of the test files, but on files of the same kinds**: 70% of GTZAN and ACM Mirum, half of
  Ballroom with Extended Ballroom, and other loops by the same makers as producers' sets A, B and C. Hainsworth,
  the unseen maker's loops, the author's songs and GiantSteps tempo were never trained on at all.
- **The others may have trained on some of these files.** Beat This was trained on Ballroom among other sets, and
  TempoCNN on Extended Ballroom (which shares recordings with Ballroom), the GiantSteps-MTG set and Lakh MIDI.
  None of this was checked file by file.
- **GTZAN and Ballroom here are parts of those sets**, not the whole sets that papers report on. A score on all of
  either needs a run trained without it. That has not been done, and nothing here should be set beside published
  figures for those sets.
- **More ballroom costs GTZAN.** Ballroom counts quickstep and jive fast where GTZAN's swing, blues and country are
  counted slow, and Extended Ballroom pulls the network's answers on GTZAN faster: 74.2% live before it, 71.2%
  after. Giving GTZAN a larger share of training did not bring it back.
- **Choices were made looking at test scores**: how much ballroom to train on, and dropping the doubling rule.
  The figures they touch (GTZAN, Ballroom, the author's songs) are a little flattered by that.
- **madmom and Beat This find beats.** They were not made to choose between a tempo and its half, and counted
  with multiples they are near the top.
- **Small sets are noisy.** One file is 7 points on the type beats and 2 on the author's songs. Two training runs
  of the same recipe differ by about half a point on GiantSteps and one to three on the smaller sets.

### What moved the scores, and what did not

| Change | Measured on | Before | After |
| --- | --- | --- | --- |
| Training examples that start with silence | right at ten seconds, live: GiantSteps / GTZAN / Freesound loops | 78 / 40 / 59% | 85 / 71 / 75% |
| Fine-tuning the answer against the echoes | right answers within 0.1 bpm, producers' loops | 46 to 67% | 94 to 100% |
| Reading the echoes four times finer when fine-tuning | 15 s of a 120 bpm drum pattern | 120.18 | 120.00 |
| Doubling a slow answer only when double is close, against always | the author's songs / GTZAN | 98 / 72% | 98 / 78% |
| Half of Ballroom at 2% of examples | Ballroom's other half / GTZAN | 67 / 82% | 79 / 81% |
| Extended Ballroom (3,372) and ACM Mirum (968) added | live: Ballroom / ACM Mirum / Hainsworth / GTZAN / all 3,267 | 79.2 / 78.6 / 76.1 / 74.2 / 83.8% | 88.2 / 88.0 / 77.5 / 71.2 / 85.5% |
| The doubling rule removed, with the weights above | live: GTZAN / the author's songs / all 3,267 | 66.2 / 96.1 / 84.3% | 71.2 / 96.1 / 85.5% |
| 4,230 then 14,503 MIDI songs with exact tempos | GiantSteps / GTZAN / loops | 91.2 / 81.3 / 80.9% | 91.8 / 81.8 / 81.7% |
| 1,016 real drum recordings | the same | 91.8 / 81.8 / 81.7% | 91.1 / 80.3 / 81.6% |

The last two rows are inside the difference between one run and the next: more music of a kind the model has
already heard changes nothing. What moved it was teaching it something it had not met (a window that is partly
empty, dances and pop it had never heard) and reading its own answer more carefully.

Also tried and dropped: labelling 106,000 Free Music Archive tracks by agreement between this model, both
TempoCNNs and Beat This. Tried first on the test files, a tempo that three of the four agree on is right 89.7% of
the time, no better than this model's own sure answers, and where the other three outvote it they are right 56
times in 120. So those labels would have taught it nothing.

The last checks before version 1 were about choosing, not training. The same recipe from five seeds moves the
3,267-file score by about 0.3 points, so the released weights are not a lucky draw. And choosing among the runs
by their average over seven kinds of music (so that no one kind, such as dance music, outweighs the rest) in
place of by all files together picks a run 0.3 points ahead on that average (86.6% against 86.3%), which is
the same spread: the released weights stay.

## Limits

- Tempos from 50 to 250 bpm, one tempo at a time. Music that speeds up or slows down gets the tempo of its last
  twenty seconds or so.
- Half and double remain the main error, and which is "right" is a matter of convention that differs between
  kinds of music.
- It needs a sample rate of at least 11,025 Hz.
- Music with no steady pulse gets an unsure answer, not none: read the confidence.

## Reproducing it

`training/tempo_dataset.py` lists the files with their tempos and parts, makes the features and packs them; its
header says how each dataset is laid out under one folder. `training/midi_tempo_songs.py` picks and renders the
MIDI songs (it needs `mido`, `fluidsynth` and General MIDI soundfonts), and `training/ballroom_overlap.py` (it
needs Chromaprint's `fpcalc`) the Extended Ballroom tracks to leave out. Then:

```bash
python training/tempo_dataset.py DATASETS build/astx_bpm FEATURES tempo_songs
```

```bash
python training/train_tempo_network.py --songs FEATURES/tempo_songs.tsv --out RUN --mix train:edm=0.15,train:gtzan=0.11,train:loops=0.19,train:producer=0.16,train:beats=0.04,train:looperman=0.09,train:midi=0.08,train:drums=0.03,train:ballroom=0.02,train:xballroom=0.06,train:mirum=0.07
```

The run writes `tempo_network.bin` and `TempoReference.h`: copy them to `weights/` and `src/`, rebuild, and
`astx_bpm --check` must pass. `benchmark/prepare.py`, `run.py MODEL` and `table.py` make the table above.

The producers' loops, the type beats and the author's songs are not public, so the released weights cannot be
rebuilt exactly from public data. Everything else can be fetched from its source.

## Sources

- Schreiber and Müller, "A Single-Step Approach to Musical Tempo Estimation Using a Convolutional Neural Network",
  ISMIR 2018 (TempoCNN, and the tempos for GiantSteps-MTG); "A Crowdsourced Experiment for Tempo Estimation of
  Electronic Dance Music", ISMIR 2018 (the corrected GiantSteps tempos).
- Knees et al., "Two Data Sets for Tempo Estimation and Key Detection in Electronic Dance Music", ISMIR 2015.
- Tzanetakis and Cook 2002 (GTZAN); Percival and Tzanetakis 2014 (its tempos).
- Gouyon et al. 2006 (the ISMIR 2004 Ballroom set). Marchand and Peeters, "The Extended Ballroom Dataset", ISMIR
  2016 late-breaking session.
- Peeters and Flocon-Cholet, "Perceptual Tempo Estimation using GMM-Regression", ACM MIRUM 2012 (ACM Mirum), with
  Percival and Tzanetakis 2014's tempos. Hainsworth, "Techniques for the Automated Analysis of Musical Audio", PhD
  thesis, Cambridge 2004.
- Ramires et al., "The Freesound Loop Dataset and Annotation Tool", ISMIR 2020.
- Gillick et al., "Learning to Groove with Inverse Sequence Transformations", ICML 2019 (Groove MIDI Dataset).
- Raffel, "Learning-Based Methods for Comparing Sequences", 2016 (Lakh MIDI).
- Foscarin, Schlüter and Widmer, "Beat This!", ISMIR 2024. Böck et al., "madmom", 2016. Bogdanov et al.,
  "Essentia", 2013. McFee et al., "librosa", 2015.
- Tempo annotations were read from github.com/tempoeval/tempo_eval; the audio of Extended Ballroom, ACM Mirum and
  Hainsworth from github.com/Pliploop/AllTempo.

## Training data

The network was trained on GiantSteps-MTG, GTZAN with Percival and Tzanetakis's tempos, the Freesound Loop
Dataset, Ballroom (ISMIR 2004), Extended Ballroom, ACM Mirum, the Groove MIDI Dataset, Lakh MIDI songs rendered
with soundfonts, loops from looperman.com, and private collections of producers' loops and type beats. GiantSteps
tempo and Hainsworth were used only to test it. [Data](#data) says how much of each was used and where its tempos
came from.

None of these datasets is redistributed here: this repository holds no audio, only the code that prepared it and
the weights it trained. Fetch each set from its own source, under its own terms.

## Licence

- The code (`src/`, `training/`, `benchmark/`, `CMakeLists.txt`) is under the MIT licence: [`LICENSE`](LICENSE).
- The weights (`weights/tempo_network.bin` and `weights/tempo_network.pt`) are under Creative Commons
  Attribution-NonCommercial 4.0 (CC BY-NC 4.0): [`weights/LICENSE`](weights/LICENSE). Use them, change them and
  share them for any non-commercial purpose, crediting ASTX-BPM-1 by Asterix Audio. Asterix Audio uses them in
  its own plugins; for any other commercial use, ask.
