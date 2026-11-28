#!/usr/bin/env python3
"""Lists the songs and loops the ASTX-BPM-1 tempo network is trained and scored on, makes their features,
and packs them into one file.

    training/tempo_dataset.py FOLDER DSP OUT [NAME] [--jobs 28]

  FOLDER  the datasets folder, each set in a folder of its own as the README lays out, with a clone of
          github.com/tempoeval/tempo_eval at FOLDER/tempo_eval for the published tempo labels
  DSP     the astx_bpm program (this repository's CMakeLists.txt)
  OUT     where the features go: OUT/<set>/<file's stem>.f32 for each file, as `astx_bpm --mel-features` writes
          them, then OUT/NAME.tsv and OUT/NAME.f16 (NAME is `tempo_songs` unless given)

Needs NumPy and ffmpeg. OUT/NAME.tsv has a line a file: `features file <tab> beats a minute <tab> part <tab> where
its features start in the packed file <tab> how many frames`, and OUT/NAME.f16 is every file's features one after
another as 16-bit floats. Give a new NAME when a training run may still be reading the old file. Features already
made are kept, so a second run only makes what is new.

A loop is heard in a song going round, so a file shorter than thirty seconds whose length is a whole number of
beats at its tempo (give or take the padding an mp3 adds, which is cut off) is repeated to thirty seconds. One
that is not (it has a tail, or its tempo is not what its name says) is used as it is, if it is at least eight
seconds long. Songs are cut at five minutes.

The sets, and the parts they fall in (`train:<kind>` is trained on, `held` chooses which weights to keep,
`test:<set>` is never seen by training or choosing):

    mtg-key         GiantSteps-MTG key set with Schreiber and Müller's tempos (tempo_eval's
                    giantsteps_mtg_key/schreiber2018): electronic dance music. 90% train:edm, 10% held.
    tempo           GiantSteps tempo set with the corrected tempos (annotations_v2): all test:giantsteps.
    gtzan           GTZAN with Percival and Tzanetakis's tempos: ten genres. The parts are ASTX-KS-1's: 70%
                    train:gtzan, 10% held, 20% test:gtzan.
    fsl10k          the Freesound Loop Dataset, with the tempo its uploader gave: ASTX-KS-1's parts too, 70%
                    train:loops, 10% held, 20% test:loops.
    looperman       loops from looperman.com with their uploaders' tempos: by uploader, 90% train:looperman, 10%
                    held.
    friends-loops, pack-loops, telegram-loops, type-beats, own, trap-loops
                    files named with their tempo by their makers (FOLDER/<set>/answers.tsv: `audio file <tab> key
                    <tab> beats a minute`, which ASTX-KS-1's training/named_key_songs.py writes). The parts scored
                    on are the ones ASTX-KS-1 is scored on (NAMED below); a tenth of what is left is held.
    ballroom        the ISMIR 2004 Ballroom set: thirty seconds each of ten ballroom dances. Half train:ballroom,
                    half test:ballroom: quickstep, jive and waltz are counted in ways nothing else here teaches,
                    and the models ours is set beside were trained on ballroom music too.
    extended-ballroom  the Extended Ballroom set's 4,180 previews of thirteen dances (from a copy of the audio checked
                    against the set's own MD5s, at FOLDER/alltempo/repo/extended_ballroom), less every one whose
                    Chromaprint fingerprint shares words with a recording in the Ballroom set
                    (FOLDER/extended-ballroom/overlap.tsv), so that Ballroom's test half stays unheard. 90%
                    train:xballroom, 10% held.
    acm-mirum       ACM Mirum: pop, rock and more, with Percival and Tzanetakis's tempos. 70% train:mirum, 10%
                    held, 20% test:mirum.
    hainsworth      Hainsworth's 222 recordings of many genres, classical and jazz among them, with his tempos:
                    all test:hainsworth, never trained on.
    groove          the Groove MIDI Dataset's audio: drummers playing to a metronome, the tempo exact. Takes in 4/4
                    of at least eight seconds, by drummer and session: 90% train:drums, 10% held.
    midi-tempo      MIDI songs with one steady tempo, played through soundfonts (training/midi_tempo_songs.py's
                    FOLDER/lakh/tempos.tsv and the audio it leaves). 97% train:midi, 3% test:midi.
"""

import argparse
import hashlib
import json
import multiprocessing
import pathlib
import subprocess
import tempfile
import zipfile

import numpy as np

BANDS = 40
RATE = 44100
LOOPED, LONGEST, SHORTEST = 30.0, 300.0, 8.0

# Sets whose makers named each file with its tempo: the part trained on, the part scored on, and the share of the
# set that is scored on.
NAMED = {
    "friends-loops": ("train:producer", "test:friendloops", 0.2),
    "pack-loops": ("train:producer", "test:packloops", 0.2),
    "telegram-loops": ("train:producer", "test:telegramloops", 0.15),
    "type-beats": ("train:beats", "test:beats", 0.2),
    "own": (None, "test:own", 1.0),
    "trap-loops": (None, "test:traploops", 1.0),
}


def share(name):
    """A number from 0 to 1 that depends only on the file's name, so its part is the same every time."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xffffffff


def mtg(folder):
    listing = folder / "tempo_eval/annotations/references/giantsteps_mtg_key/schreiber2018/giantsteps_mtg_tempo.tsv"
    for line in listing.read_text().splitlines():
        fields = line.split("\t")
        if len(fields) > 1 and fields[1].replace(".", "").isdigit() and float(fields[1]) > 0:
            name = f"{fields[0]}.LOFI"
            yield "mtg-key", folder / f"mtg-key/audio/{name}.mp3", float(fields[1]), "held" if share(name) < 0.1 else "train:edm"


def giantsteps(folder):
    for path in sorted((folder / "tempo/annotations_v2/tempo").glob("*.bpm")):
        yield "giantsteps", folder / f"tempo/audio/{path.stem}.mp3", float(path.read_text().split()[0]), "test:giantsteps"


def gtzan(folder):
    listing = folder / "tempo_eval/annotations/references/gtzan/percival2014/genres_tempos.mf"
    for line in listing.read_text().splitlines():
        file, bpm = line.split("\t")
        name = pathlib.Path(file).stem
        at = share(name)
        yield "gtzan", folder / f"gtzan/genres/{name.split('.')[0]}/{name}.wav", float(bpm), "test:gtzan" if at < 0.2 else "held" if at < 0.3 else "train:gtzan"


def loops(folder):
    with zipfile.ZipFile(folder / "fsl10k/FSL10K.zip") as archive:
        sounds = json.loads(archive.read("metadata.json"))
    files = {path.stem.split("_")[0]: path for path in (folder / "fsl10k/audio/wav").iterdir()}

    for name, sound in sorted(sounds.items()):
        bpm = (sound.get("annotations") or {}).get("bpm")
        if bpm and name in files:
            at = share(name)
            yield "loops", files[name], float(bpm), "test:loops" if at < 0.2 else "held" if at < 0.3 else "train:loops"


def looperman(folder):
    for line in (folder / "looperman/metadata.jsonl").read_text().splitlines():
        loop = json.loads(line)
        path = folder / "looperman" / loop["file"]
        if loop.get("bpm") and path.exists():
            yield "looperman", path, float(loop["bpm"]), "held" if share(str(loop["uploader_id"])) < 0.1 else "train:looperman"


def named(folder, name):
    trained, tested, share_tested = NAMED[name]
    audio = folder / name / "audio" if (folder / name / "audio").exists() else folder / name
    for line in (folder / name / "answers.tsv").read_text().splitlines():
        file, _, bpm = line.split("\t")
        stem = pathlib.Path(file).stem
        if float(bpm) > 0:
            part = tested if share(stem) < share_tested else "held" if share(stem + " held") < 0.1 else trained
            yield name, audio / file, float(bpm), part


def ballroom(folder):
    tempos = folder / "tempo_eval/annotations/references/ballroom/ismir2004"
    for path in sorted((folder / "ballroom/BallroomData").glob("*/*.wav")):
        label = tempos / f"{path.stem}.bpm"
        if label.exists():
            yield "ballroom", path, float(label.read_text().split()[0]), "test:ballroom" if share(path.stem) < 0.5 else "train:ballroom"


def extended_ballroom(folder):
    import xml.etree.ElementTree as ET
    root = folder / "alltempo/repo/extended_ballroom/ballroom_extended_2016"
    shared = {line.split("\t")[0] for line in (folder / "extended-ballroom/overlap.tsv").read_text().splitlines()}
    for genre in ET.parse(root / "extendedballroom_v1.1.xml").getroot():
        for song in genre:
            name = song.get("id")
            if name not in shared and float(song.get("bpm", 0)) > 0:
                yield "extended-ballroom", root / genre.tag / f"{name}.mp3", float(song.get("bpm")), "held" if share(name) < 0.1 else "train:xballroom"


def acm_mirum(folder):
    labels = folder / "tempo_eval/annotations/references/acm_mirum/percival2014/acm_mirum_tempos.mf"
    for line in labels.read_text().splitlines():
        file, bpm = line.split("\t")
        name = pathlib.Path(file).stem
        at = share(name)
        yield "acm-mirum", folder / f"alltempo/repo/acm_mirum/acm-mirum/Audio/{name}.mp3", float(bpm), "test:mirum" if at < 0.2 else "held" if at < 0.3 else "train:mirum"


def hainsworth(folder):
    for path in sorted((folder / "tempo_eval/annotations/references/hainsworth/jams").glob("*.jams")):
        bpm = json.loads(path.read_text())["annotations"][0]["data"][0]["value"]
        yield "hainsworth", folder / f"alltempo/repo/hainsworth/hainsworth/hainsworth_{path.stem}.wav", float(bpm), "test:hainsworth"


def groove(folder):
    for line in (folder / "groove/groove/info.csv").read_text().splitlines()[1:]:
        fields = line.split(",")
        drummer, bpm, signature, audio = fields[0], fields[4], fields[6], fields[8]
        if audio and signature == "4-4":
            yield "groove", folder / "groove/groove" / audio, float(bpm), "held" if share(drummer + audio.split("/")[1]) < 0.1 else "train:drums"


def midi(folder):
    for line in (folder / "lakh/tempos.tsv").read_text().splitlines():
        name, bpm = line.split("\t")[:2]
        yield "midi-tempo", folder / f"lakh/tempo-audio/{name}.ogg", float(bpm), "test:midi" if share(name) < 0.03 else "train:midi"


def fitted(length, bpm):
    """How a file of this length at this tempo is to be heard: the length to cut it to and whether to repeat that,
    or None if it is not to be used."""
    beats = length * bpm / 60.0
    over = beats - round(beats)

    # A whole number of beats, or a little over: an mp3's padding, which is cut off.
    if length < LOOPED and round(beats) >= 4 and -0.05 <= over <= 0.2:
        return min(length, round(beats) * 60.0 / bpm), True

    return (min(length, LONGEST), False) if length >= SHORTEST else None


def prepared(path, bpm, target):
    """Writes the file as it is to be heard (see `fitted`) to `target`, a mono WAV file. Says whether it did."""
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
    try:
        length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                      capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60).stdout or 0)
        fit = fitted(length, bpm) if length > 0 else None
        if fit is None:
            return False
        samples = int(round(fit[0] * RATE))
        chain = f"aresample={RATE},atrim=end_sample={samples}" + (f",aloop=loop=-1:size={samples}" if fit[1] else "")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path), "-af", chain, *(["-t", str(LOOPED)] if fit[1] else []),
                        "-ac", "1", str(target)], timeout=300, **quiet)
    except (subprocess.TimeoutExpired, ValueError):
        return False
    return target.exists() and target.stat().st_size > 1000


def features(job):
    path, bpm, out, dsp = job
    target = pathlib.Path(out) / f"{path.stem}.f32"

    if target.exists() and target.stat().st_size:
        return True

    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        heard = pathlib.Path(scratch) / f"{path.stem}.wav"
        if not prepared(path, bpm, heard):
            return False
        try:
            subprocess.run([dsp, "--mel-features", out, str(heard)], timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False

    return target.exists() and target.stat().st_size > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("dsp")
    parser.add_argument("out")
    parser.add_argument("name", nargs="?", default="tempo_songs")
    parser.add_argument("--jobs", type=int, default=28)
    options = parser.parse_args()

    folder, out = pathlib.Path(options.folder).expanduser().resolve(), pathlib.Path(options.out).expanduser().resolve()
    marks = {"midi": "lakh/tempos.tsv", "looperman": "looperman/metadata.jsonl", "loops": "fsl10k/audio/wav",
             "ballroom": "ballroom/BallroomData", "groove": "groove/groove/info.csv", "extended_ballroom": "extended-ballroom/overlap.tsv",
             "acm_mirum": "alltempo/repo/acm_mirum", "hainsworth": "alltempo/repo/hainsworth"}
    songs = [song for source in (mtg, giantsteps, gtzan, loops, looperman, ballroom, extended_ballroom, acm_mirum, hainsworth, groove, midi) if (folder / marks.get(source.__name__, "")).exists()
             for song in source(folder)]
    songs += [song for name in NAMED if (folder / name / "answers.tsv").exists() for song in named(folder, name)]
    songs = [song for song in songs if song[1].exists()]

    for kind in sorted({song[0] for song in songs}):
        (out / kind).mkdir(parents=True, exist_ok=True)

    with multiprocessing.Pool(options.jobs) as pool:
        made = pool.map(features, [(path, bpm, str(out / kind), options.dsp) for kind, path, bpm, _ in songs], chunksize=8)

    counts, at = {}, 0

    with open(out / f"{options.name}.tsv", "w") as listing, open(out / f"{options.name}.f16", "wb") as packed:
        for (kind, path, bpm, part), ok in zip(songs, made):
            file = out / kind / f"{path.stem}.f32"
            if not ok or file.stat().st_size % (BANDS * 4):
                counts[(kind, "not used")] = counts.get((kind, "not used"), 0) + 1
                continue
            rows = np.fromfile(file, dtype=np.float32).reshape(-1, BANDS)
            packed.write(rows.astype(np.float16).tobytes())
            listing.write(f"{kind}/{file.name}\t{bpm:g}\t{part}\t{at}\t{len(rows)}\n")
            at += len(rows)
            counts[(kind, part)] = counts.get((kind, part), 0) + 1

    for (kind, part), count in sorted(counts.items()):
        print(f"{kind:15s} {part:18s} {count}")
    print(f"{at} frames, {at * BANDS * 2 / 1e9:.1f} GB packed")


if __name__ == "__main__":
    main()
