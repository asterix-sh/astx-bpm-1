# ASTX-BPM-1

A small neural network that listens to music and says its tempo in beats a minute. It is made to run live: it
hears audio a block at a time, gives a first answer four seconds in, and settles on an exact one within about ten.
It has 97,057 weights (0.4 MB), needs no GPU and no libraries, and gets through a four-minute song in about two
seconds on one CPU core.

On 2,769 test files it never trained on, set beside seven other tempo finders given the same audio, it is right
(within 4% of the labelled tempo) on **84.9%**, against 80.0% for the next best. It is clearly ahead on dance
music, on mixed genres and above all on producers' loops, and clearly behind on ballroom dance music. The full
table, and what it does and does not show, is under [Results](#results).

Its sibling for key and scale is ASTX-KS-1.

## Contents

- `src/`: the model in plain C++20, with no dependencies: features, network, and the finder that runs them live.
- `weights/tempo_network.bin`: the weights as the C++ reads them. `tempo_network.pt` is the same for PyTorch.
- `training/`: the scripts that built the dataset and trained the network.
- `benchmark/`: the scripts that ran every model on the same files.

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
`--tempo` prints the tempo every five seconds as the file plays, with how sure it is from 0 to 1:

```
song.mp3
  5 s: 128.00 bpm, 0.16
  10 s: 128.00 bpm, 0.96
  15 s: 128.00 bpm, 0.96
```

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
write down. This one doubles an answer under 76 bpm only when the network scores twice the tempo nearly as high
(within 2 in mean log chance, and until it falls 3 behind). Finished trap and drill at 150 is often heard at 75
with 150 close behind; a slow song from older music is heard slow with nothing close. The cost of this rule is in
the results below.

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

Share of training examples from each pool in the released weights: dance previews 17%, GTZAN 13%, Freesound loops
22%, producers' loops 18%, type beats 4%, Looperman 10%, MIDI 10%, drums 4%, Ballroom 2%.

## Results

Every model was given the same audio: the test files prepared as above, at most 700 a set, 2,769 in all. A model
is right when its tempo is within 4% of the label. ASTX-BPM-1 is run through the C++ in this repository, heard
from the start of the file, and the answer at the end is scored.

| Test (files) | ASTX-BPM-1 | TempoCNN deepsquare | TempoCNN deeptemp | Beat This | Essentia multifeature | madmom | Essentia Percival | librosa |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GiantSteps tempo (661) | **91.5%** | 87.1% | 88.4% | 83.5% | 59.9% | 65.1% | 50.8% | 40.8% |
| GTZAN, test fifth (198) | **73.2%** | 68.7% | 64.6% | 65.7% | 66.7% | 71.7% | 69.7% | 56.6% |
| Freesound loops (700) | **78.3%** | 70.1% | 72.1% | 51.6% | 62.0% | 54.6% | 65.7% | 51.1% |
| Ballroom, test half (322) | 79.2% | 90.7% | 88.8% | **95.3%** | 67.4% | 83.2% | 62.4% | 52.5% |
| MIDI songs (466) | 86.1% | 85.8% | 85.8% | **86.5%** | 80.5% | 80.9% | 80.0% | 76.0% |
| Producers' loops A (98) | **82.7%** | 63.3% | 59.2% | 44.9% | 64.3% | 25.5% | 42.9% | 69.4% |
| Producers' loops B (180) | **97.2%** | 78.3% | 71.1% | 63.9% | 73.3% | 34.4% | 19.4% | 68.9% |
| Producers' loops C (10) | **100%** | 60.0% | 60.0% | 60.0% | 80.0% | 20.0% | 50.0% | 70.0% |
| Loops by an unseen maker (69) | **98.6%** | 82.6% | 79.7% | 66.7% | 89.9% | 37.7% | 27.5% | 78.3% |
| Type beats (14) | **100%** | 35.7% | 71.4% | 35.7% | 50.0% | 7.1% | 14.3% | 42.9% |
| The author's songs (51) | 96.1% | 96.1% | 96.1% | 92.2% | **98.0%** | 78.4% | 94.1% | 94.1% |
| **All (2,769)** | **84.9%** | 80.0% | 79.8% | 72.8% | 67.8% | 63.4% | 59.9% | 56.7% |

Counting twice, three times, a half and a third of the label as right too: ASTX-BPM-1 94.4%, TempoCNN deepsquare
91.9%, madmom 91.3%, TempoCNN deeptemp 90.9%, Essentia multifeature 87.6%, Beat This 86.8%, Essentia Percival
86.3%, librosa 68.7%.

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
- **Ballroom is a real weakness.** Quickstep is counted at about 200 bpm and jive at about 170, which this model
  mostly hears at half. The models ahead of it there were trained on ballroom music. Before training on half of
  the set it scored about 67% on it.
- **Trained on none of the test files, but on files of the same kinds**: 70% of GTZAN, half of Ballroom, and
  other loops by the same makers as producers' sets A, B and C. The unseen maker's loops, the author's songs and
  GiantSteps tempo are a maker, a catalogue and a set it never trained on at all.
- **The others may have trained on some of these files.** Beat This was trained on Ballroom among other sets, and
  TempoCNN on Extended Ballroom (which shares recordings with Ballroom), the GiantSteps-MTG set and Lakh MIDI.
  None of this was checked file by file.
- **GTZAN and Ballroom here are parts of those sets**, not the whole sets that papers report on. A score on all of
  either needs a run trained without it. That has not been done, and nothing here should be set beside published
  figures for those sets.
- **The doubling rule costs GTZAN.** GTZAN is 73.2% with it and about 81% without (each file scored whole). It is
  there for finished modern songs: without it the author's songs score 92 to 94%. On held-back files the rule
  does not help at all, so its worth rests on those 51 songs, and its margin was chosen looking at them.
- **Two choices were made looking at test scores**: that margin, and how much Ballroom to train on (a larger share
  gave Ballroom 88.5% and GTZAN 74%). Both figures are a little flattered by that.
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
| 4,230 then 14,503 MIDI songs with exact tempos | GiantSteps / GTZAN / loops | 91.2 / 81.3 / 80.9% | 91.8 / 81.8 / 81.7% |
| 1,016 real drum recordings | the same | 91.8 / 81.8 / 81.7% | 91.1 / 80.3 / 81.6% |

The last two rows are inside the difference between one run and the next: more music of a kind the model has
already heard changes nothing. What moved it was teaching it something it had not met (a window that is partly
empty, a dance it had never heard) and reading its own answer more carefully.

Also tried and dropped: labelling 106,000 Free Music Archive tracks by agreement between this model, both
TempoCNNs and Beat This. Tried first on the test files, a tempo that three of the four agree on is right 89.7% of
the time, no better than this model's own sure answers, and where the other three outvote it they are right 56
times in 120. So those labels would have taught it nothing.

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
MIDI songs (it needs `mido`, `fluidsynth` and General MIDI soundfonts). Then:

```bash
python training/tempo_dataset.py DATASETS build/astx_bpm FEATURES tempo_songs
```

```bash
python training/train_tempo_network.py --songs FEATURES/tempo_songs.tsv --out RUN --mix train:edm=0.17,train:gtzan=0.13,train:loops=0.22,train:producer=0.18,train:beats=0.04,train:looperman=0.1,train:midi=0.1,train:drums=0.04,train:ballroom=0.02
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
- Gouyon et al. 2006 (the ISMIR 2004 Ballroom set).
- Ramires et al., "The Freesound Loop Dataset and Annotation Tool", ISMIR 2020.
- Gillick et al., "Learning to Groove with Inverse Sequence Transformations", ICML 2019 (Groove MIDI Dataset).
- Raffel, "Learning-Based Methods for Comparing Sequences", 2016 (Lakh MIDI).
- Foscarin, Schlüter and Widmer, "Beat This!", ISMIR 2024. Böck et al., "madmom", 2016. Bogdanov et al.,
  "Essentia", 2013. McFee et al., "librosa", 2015.
- Tempo annotations were read from github.com/tempoeval/tempo_eval.

## Licence and data

No licence has been chosen yet: until one is, all rights are reserved. Before this is made public, decide whether
weights trained on copyrighted previews (GiantSteps), GTZAN, Ballroom and loops fetched from looperman.com may be
released as they are, or whether a second set trained only on freely licensed sources should stand beside them.
