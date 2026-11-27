#!/usr/bin/env python3
"""Turns MIDI files of real songs into training songs whose tempo is known from the file.

    training/midi_tempo_songs.py FOLDER [--count 15000] [--jobs 28] [--only label]

  FOLDER  the datasets folder, holding lakh/lmd_full (the Lakh MIDI collection, unpacked) and soundfonts/*.sf2 or
          *.sf3 (General MIDI soundfonts)
  --count        how many of the files kept to play: the first so many by name, which is as good as at random
  --only label   stop after writing the tempos: no playing

Needs mido, and fluidsynth and ffmpeg on the PATH. Writes FOLDER/lakh/tempos.tsv, a line for every file played
(`name <tab> beats a minute <tab> the file`), and FOLDER/lakh/tempo-audio/<name>.ogg, the busiest forty-five
seconds of each, played through one of the soundfonts. training/tempo_dataset.py takes it from there.

A MIDI file states its tempo, but the statement is only worth something when the music was written to it. A file is
kept when:
  - it holds one tempo from its first note to its last, between 50 and 248 beats a minute;
  - every time signature it states counts in quarter notes (in 6/8 the beat felt is not the one the tempo counts);
  - it has drums, at least 300 notes, and lasts at least a minute;
  - and at least 85% of its notes start on a sixteenth or a triplet eighth of the file's own grid, give or take a
    twenty-fourth of a beat: a performance recorded into a sequencer left at its default tempo does not.
What the rule leaves is printed at the end.
"""

import argparse
import hashlib
import multiprocessing
import pathlib
import shutil
import subprocess
import tempfile

import mido

SECONDS = 45.0


def label(path):
    """(beats a minute, where the busiest stretch starts) for one file, or (None, why not)."""
    try:
        file = mido.MidiFile(path, clip=True)
        if file.type == 2 or file.ticks_per_beat <= 0:
            return None, "not a song"

        beat = file.ticks_per_beat
        tempos, onsets, drums, quarters = [], [], 0, True

        for track in file.tracks:
            tick = 0
            for message in track:
                tick += message.time
                if message.type == "set_tempo":
                    tempos.append((tick, message.tempo))
                elif message.type == "time_signature":
                    quarters = quarters and message.denominator == 4
                elif message.type == "note_on" and message.velocity > 0:
                    onsets.append(tick)
                    drums += message.channel == 9
    except Exception:
        return None, "cannot be read"

    if len(onsets) < 300:
        return None, "too few notes"
    if drums < 64:
        return None, "no drums"
    if not quarters:
        return None, "not counted in quarter notes"

    onsets.sort()
    first, last = onsets[0], onsets[-1]
    tempos.sort()
    # The tempo in force at the first note, and any other that comes before the last.
    sounding = [tempo for tick, tempo in tempos if tick <= first][-1:] or [500000]
    sounding += [tempo for tick, tempo in tempos if first < tick < last]

    if max(sounding) / min(sounding) > 1.005:
        return None, "changes tempo"

    bpm = 60e6 / sounding[0]
    seconds = lambda ticks: ticks / beat * 60.0 / bpm

    if not 50.0 <= bpm <= 248.0:
        return None, "tempo out of range"
    if seconds(last - first) < 60.0:
        return None, "too short"

    def off(tick, step):
        return min(tick % step, step - tick % step)

    on_grid = sum(min(off(tick, beat / 4), off(tick, beat / 3)) <= beat / 24 for tick in onsets)

    if on_grid < 0.85 * len(onsets):
        return None, "not played to its grid"

    # The forty-five seconds with the most notes starting in them.
    times = [seconds(tick) for tick in onsets]
    best, start, low = 0, times[0], 0
    for high, time in enumerate(times):
        while times[low] < time - SECONDS:
            low += 1
        if high - low > best:
            best, start = high - low, times[low]

    return round(bpm, 3), start


def labelled(path):
    return label(str(path))


def render(job):
    name, path, start, soundfont, target = job

    if pathlib.Path(target).exists():
        return True

    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        whole = f"{scratch}/whole.wav"
        quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
        try:
            subprocess.run(["fluidsynth", "-ni", "-F", whole, "-r", "44100", "-g", "0.5", soundfont, path], timeout=300, **quiet)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(start), "-t", str(SECONDS), "-i", whole, "-ac", "1",
                            "-c:a", "libvorbis", "-q:a", "5", f"{scratch}/{name}.ogg"], timeout=120, **quiet)
            shutil.move(f"{scratch}/{name}.ogg", target)
        except (subprocess.TimeoutExpired, OSError):
            return False

    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--count", type=int, default=15000)
    parser.add_argument("--jobs", type=int, default=28)
    parser.add_argument("--only", choices=["label"])
    options = parser.parse_args()

    folder = pathlib.Path(options.folder).expanduser().resolve()
    files = sorted((folder / "lakh/lmd_full").rglob("*.mid"))
    soundfonts = sorted(str(p) for p in (folder / "soundfonts").iterdir() if p.suffix in (".sf2", ".sf3"))

    with multiprocessing.Pool(options.jobs) as pool:
        labels = pool.map(labelled, files, chunksize=32)

    reasons, kept = {}, []

    for file, (bpm, rest) in zip(files, labels):
        if bpm is None:
            reasons[rest] = reasons.get(rest, 0) + 1
        else:
            kept.append(("midi-" + hashlib.sha1(str(file.relative_to(folder)).encode()).hexdigest()[:10], bpm, file, rest))

    print(f"{len(files)} files, {len(kept)} kept")
    for reason, count in sorted(reasons.items(), key=lambda r: -r[1]):
        print(f"  {count:6d}  {reason}")

    kept = sorted(kept)[:options.count]
    (folder / "lakh/tempos.tsv").write_text("".join(f"{name}\t{bpm:g}\t{file.relative_to(folder)}\n" for name, bpm, file, _ in kept))

    if options.only == "label":
        return

    out = folder / "lakh/tempo-audio"
    out.mkdir(exist_ok=True)

    with multiprocessing.Pool(options.jobs) as pool:
        made = pool.map(render, [(name, str(file), start, soundfonts[int(name[-4:], 16) % len(soundfonts)], str(out / f"{name}.ogg"))
                                 for name, _, file, start in kept], chunksize=4)

    print(f"{sum(made)} of {len(kept)} played into {out}")


if __name__ == "__main__":
    main()
