#!/usr/bin/env python3
"""Finds the Extended Ballroom tracks that are recordings from the Ballroom set, so that they can be kept out of
training and Ballroom's test half stays unheard.

    training/ballroom_overlap.py FOLDER

Needs Chromaprint's fpcalc on the PATH. FOLDER is the datasets folder (training/tempo_dataset.py says how it is
laid out). Two files are counted as the same recording when they share fingerprint words: a track is listed when
at least 2% of its words are in one Ballroom recording's fingerprint. Different encodings of one recording share
far fewer words than the same file would, which is why the bar is low; unrelated tracks share almost none (3,766 of
4,180 share under 2%). Writes FOLDER/extended-ballroom/overlap.tsv: `extended id <tab> ballroom file <tab> share`.
"""

import collections
import concurrent.futures
import pathlib
import subprocess
import sys

folder = pathlib.Path(sys.argv[1]).expanduser().resolve()
extended = sorted((folder / "alltempo/repo/extended_ballroom/ballroom_extended_2016").rglob("*.mp3"))
original = sorted((folder / "ballroom/BallroomData").glob("*/*.wav"))


def words(path):
    out = subprocess.run(["fpcalc", "-raw", "-length", "30", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    line = [l for l in out.splitlines() if l.startswith("FINGERPRINT=")]
    return set(int(x) for x in line[0][12:].split(",")) if line else set()


with concurrent.futures.ThreadPoolExecutor(28) as pool:
    ext = list(pool.map(words, extended))
    org = list(pool.map(words, original))

index = collections.defaultdict(set)
for i, w in enumerate(org):
    for x in w:
        index[x].add(i)

rows = []
for path, w in zip(extended, ext):
    counts = collections.Counter(j for x in w for j in index.get(x, ()))
    if counts:
        j, n = counts.most_common(1)[0]
        share = n / max(1, min(len(w), len(org[j])))
        if share >= 0.02:
            rows.append(f"{path.stem}\t{original[j].stem}\t{share:.2f}\n")

(folder / "extended-ballroom").mkdir(exist_ok=True)
(folder / "extended-ballroom/overlap.tsv").write_text("".join(rows))
print(f"{len(extended)} Extended Ballroom tracks, {len(original)} Ballroom recordings: {len(rows)} share words with one")
