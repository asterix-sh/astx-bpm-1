"""prepare.py LISTING DATASETS: the test files as they are heard (loops repeated to thirty seconds), as WAV files
in audio/<part>/, and manifest.tsv: `part <tab> wav <tab> beats a minute`. At most 700 files a part. LISTING is
the .tsv training/tempo_dataset.py wrote, DATASETS the datasets folder it was given."""
import sys, pathlib, concurrent.futures
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))
import tempo_dataset as data
folder = pathlib.Path(sys.argv[2]).expanduser().resolve()
audio = {}
for source in (data.giantsteps, data.gtzan, data.loops, data.ballroom, data.midi):
    for kind, path, bpm, part in source(folder): audio[f"{kind}/{path.stem}.f32"] = path
for name in data.NAMED:
    for kind, path, bpm, part in data.named(folder, name): audio[f"{kind}/{path.stem}.f32"] = path
jobs, seen = [], {}
for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    file, bpm, part, _, _ = line.split("\t")
    if part.startswith("test:") and 50 <= float(bpm) <= 248:
        seen[part] = seen.get(part, 0) + 1
        if seen[part] <= 700:
            out = pathlib.Path(__file__).parent / "audio" / part[5:] / (pathlib.Path(file).stem + ".wav")
            out.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((part[5:], audio[file], float(bpm), out))
def make(job):
    part, path, bpm, out = job
    return job if out.exists() or data.prepared(path, bpm, out) else None
with concurrent.futures.ThreadPoolExecutor(20) as pool: made = [j for j in pool.map(make, jobs) if j]
(pathlib.Path(__file__).parent / "manifest.tsv").write_text("".join(f"{part}\t{out}\t{bpm:g}\n" for part, _, bpm, out in made))
print(len(made), "files")
