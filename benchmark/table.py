"""table.py: every model in answers/ against the manifest. Right is within 4%; `or a multiple` also counts twice,
three times, a half and a third."""
import pathlib, sys
here = pathlib.Path(__file__).resolve().parent
rows = [l.split("\t") for l in (here / "manifest.tsv").read_text().splitlines()]
close = lambda f, b, t=1: f > 0 and abs(f / (b * t) - 1) <= 0.04
models = {p.stem: {k: float(v) for k, v in (l.split("\t") for l in p.read_text().splitlines())} for p in sorted((here / "answers").glob("*.tsv"))}
parts = list(dict.fromkeys(r[0] for r in rows))
order = sorted(models, key=lambda m: -sum(close(models[m].get(w, 0), float(b)) for _, w, b in rows))
for multiple in (False, True):
    print("\n" + ("right or a multiple" if multiple else "right (within 4%)"))
    print("| Model | " + " | ".join(f"{p} ({sum(r[0] == p for r in rows)})" for p in parts) + " | all |")
    print("|" + " --- |" * (len(parts) + 2))
    for m in order:
        cells = []
        for p in parts + [None]:
            mine = [(models[m].get(w, 0.0), float(b)) for q, w, b in rows if p is None or q == p]
            ok = sum((any(close(f, b, t) for t in (1, 2, 3, .5, 1 / 3)) if multiple else close(f, b)) for f, b in mine)
            cells.append(f"{ok / len(mine):.1%}")
        print(f"| {m} | " + " | ".join(cells) + " |")
