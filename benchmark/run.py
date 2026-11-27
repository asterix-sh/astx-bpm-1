"""run.py MODEL [MANIFEST]: one tempo model over the manifest; answers to answers/MODEL.tsv (`wav <tab> bpm`). Run
it with a Python that has the model: madmom wants Python 3.10 and NumPy under 1.24, essentia-* want
essentia-tensorflow and the two TempoCNN graphs in models/ (from essentia.upf.edu/models/tempo/tempocnn), librosa
and beatthis their own packages; any Python does for ours (build/astx_bpm; ASTX_BPM_WEIGHTS picks other weights)."""
import sys, os, pathlib, re, subprocess, multiprocessing
here = pathlib.Path(__file__).resolve().parent
model = sys.argv[1]
manifest = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else here / "manifest.tsv"
out = here / "answers" / f"{model}.tsv" if len(sys.argv) <= 3 else pathlib.Path(sys.argv[3])
files = [l.split("\t")[1] for l in manifest.read_text().splitlines()]
done = dict(l.split("\t") for l in out.read_text().splitlines()) if out.exists() else {}
todo = [f for f in files if f not in done]

def ours(path):
    text = subprocess.run([str(here.parent / "build/astx_bpm"), "--tempo", path], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    found = re.findall(r"s: ([0-9.]+) bpm", text)
    return float(found[-1]) if found else 0.0

def madmom_tempo(path):
    from madmom.features.beats import RNNBeatProcessor
    from madmom.features.tempo import TempoEstimationProcessor
    tempi = TempoEstimationProcessor(fps=100)(RNNBeatProcessor()(path))
    return float(tempi[0][0]) if len(tempi) else 0.0

def essentia_one(kind):
    def ask(path):
        import essentia; essentia.log.infoActive = False; essentia.log.warningActive = False
        import essentia.standard as es
        if kind == "multifeature":
            return float(es.RhythmExtractor2013(method="multifeature")(es.MonoLoader(filename=path, sampleRate=44100)())[0])
        if kind == "percival":
            return float(es.PercivalBpmEstimator()(es.MonoLoader(filename=path, sampleRate=44100)()))
        graph = str(here / "models" / ("deeptemp-k16-3.pb" if kind == "tempocnn" else "deepsquare-k16-3.pb"))
        return float(es.TempoCNN(graphFilename=graph)(es.MonoLoader(filename=path, sampleRate=11025)())[0])
    return ask

def librosa_tempo(path):
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    return float(librosa.feature.tempo(y=y, sr=sr)[0])

def safely(ask, path):
    try: return ask(path)
    except Exception as error:
        print(path, error, file=sys.stderr); return 0.0

if model == "beatthis":
    import numpy as np
    from beat_this.inference import File2Beats
    tracker = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)
    def ask(path):
        beats, _ = tracker(path)
        return float(60.0 / np.median(np.diff(beats))) if len(beats) > 2 else 0.0
    answers = [safely(ask, f) for f in todo]
else:
    ask = {"ours": ours, "madmom": madmom_tempo, "librosa": librosa_tempo,
           "essentia-multifeature": essentia_one("multifeature"), "essentia-percival": essentia_one("percival"),
           "essentia-tempocnn": essentia_one("tempocnn"), "essentia-tempocnn-deepsquare": essentia_one("deepsquare")}[model]
    def one(path): return safely(ask, path)
    with multiprocessing.Pool(int(os.environ.get("JOBS", "10"))) as pool: answers = pool.map(one, todo, chunksize=4)
done.update({f: f"{a:.3f}" for f, a in zip(todo, answers)})
out.parent.mkdir(exist_ok=True)
out.write_text("".join(f"{f}\t{b}\n" for f, b in done.items()))
print(model, len(todo), "answered")
