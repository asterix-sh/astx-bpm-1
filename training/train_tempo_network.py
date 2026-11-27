#!/usr/bin/env python3
"""Trains the ASTX-BPM-1 tempo network.

    training/train_tempo_network.py --songs OUT/tempo_songs.tsv --mix train:edm=0.3,train:loops=0.4,... --out DIR

  --songs   the list training/tempo_dataset.py writes, beside the packed features it names: each file's tempo, and
            whether it is trained on (and as what: `--mix` says what share of the examples each part gives), held
            back, or only scored on
  --out     where the weights go: tempo_network.bin as src/PulseNetwork reads them (batch norms folded in),
            TempoReference.h, its scores for a made-up input, which `astx_bpm --check` holds the C++ arithmetic
            to, tempo_network.pt as PyTorch keeps them, and the tempo found for every held-back and
            test file (answers.tsv: `part <tab> tempo <tab> found`)

Needs PyTorch and NumPy. The features come from the C++ in src/ (src/MelFeatures). The network hears twelve
seconds at a time and has three steps:

  pulses   a few layers of convolutions turn the bands into `--pulses` signals, a number a frame each: whatever
           about the sound helps to mark its beats, which training decides
  echoes   how alike each signal is to itself moved later by every delay from a twentieth of a second to six
           seconds (its autocorrelation), read at delays evenly spaced on a log scale. A beat shows as a peak at
           its period and at every multiple of it. This step has nothing to train
  scores   convolutions along the delays give a score to each of 256 tempos from 50 to 250 beats a minute, as
           evenly spaced on the same log scale. Sliding along a log scale is the same as changing the tempo, so what
           it learns about one tempo it knows about all of them

Each training example is a stretch of a file played faster or slower by up to a quarter (its frames squeezed or
spread, its tempo moved with them), at a random loudness and tilt, with some bands blanked; three in ten start
with silence, as is heard live when the music has only just begun. A file's tempo is the
largest of the scores averaged over every twelve seconds of it, a second apart. The weights kept are an average of
where training has been, at the epoch that did best on the held-back files.
"""

import argparse
import copy
import math
import pathlib
import struct
import time

import numpy as np
import torch
from torch import nn

BANDS = 40
FRAMES_PER_SECOND = 11025 / 256
WINDOW = 512

# The tempos scored: SLOWEST * e^(STEP * class).
CLASSES, SLOWEST, FASTEST = 256, 50.0, 250.0
STEP = math.log(FASTEST / SLOWEST) / CLASSES

# The delays the echoes are read at, in frames, on the same log scale as the tempos, so that the tempo of class c
# has its beat's period at delay BELOW + CLASSES - 1 - c. They run from a quarter of the fastest beat to five beats
# of the slowest.
SHORTEST_DELAY, LONGEST_DELAY = 2.5, 260.0
FASTEST_PERIOD = 60.0 / (SLOWEST * math.exp(STEP * (CLASSES - 1))) * FRAMES_PER_SECOND
BELOW = round(math.log(FASTEST_PERIOD / SHORTEST_DELAY) / STEP)
DELAYS = BELOW + CLASSES + round(math.log(LONGEST_DELAY / (60.0 / SLOWEST * FRAMES_PER_SECOND)) / STEP)


def tempo_of(index):
    return SLOWEST * math.exp(STEP * index)


def class_of(bpm):
    return math.log(bpm / SLOWEST) / STEP


def load(listing):
    """The packed features, and the files in each part of the list: part -> [(where it starts, frames, tempo)]. A
    file whose tempo is outside the tempos scored is left out."""
    listing = pathlib.Path(listing)
    packed = np.memmap(listing.with_suffix(".f16"), dtype=np.float16, mode="r").reshape(-1, BANDS)
    parts = {}
    for line in listing.read_text().splitlines():
        _, bpm, part, at, frames = line.split("\t")
        if SLOWEST <= float(bpm) <= tempo_of(CLASSES - 1):
            parts.setdefault(part, []).append((int(at), int(frames), float(bpm)))
    return packed, parts


class TempoNet(nn.Module):
    def __init__(self, pulses=16, width=48, drop=0.1):
        super().__init__()
        self.pulses = nn.Sequential(
            nn.Conv2d(1, 16, (3, 5), padding=(1, 0)), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, (3, 5), padding=(1, 0)), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(32, 32, (3, 3), padding=(1, 0)), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(32, pulses, (BANDS // 8, 1)))

        delays = FASTEST_PERIOD * torch.exp(STEP * (torch.arange(DELAYS) - BELOW))
        self.register_buffer("low", delays.floor().long())
        self.register_buffer("part", delays - delays.floor())

        # Where on the scale a delay is, which the convolutions cannot tell: some tempos are likelier than others.
        self.place = nn.Parameter(torch.zeros(4, DELAYS))
        layers, maps = [], pulses + 4
        for spread in (1, 2, 4, 8, 16, 32, 64):
            layers += [nn.Conv1d(maps, width, 5, padding=2 * spread, dilation=spread), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(drop)]
            maps = width
        self.scores = nn.Sequential(*layers, nn.Conv1d(width, 1, 1))

    def echoes(self, signals):
        """[batch, pulses, frames] to how alike each signal is to itself at each delay: [batch, pulses, DELAYS]."""
        signals = signals.float()
        signals = signals - signals.mean(2, keepdim=True)
        frames = signals.shape[2]
        size = 1 << math.ceil(math.log2(frames + LONGEST_DELAY + 2))
        alike = torch.fft.irfft(torch.fft.rfft(signals, size).abs() ** 2, size)[:, :, :int(LONGEST_DELAY) + 3]
        # Fewer frames overlap at a longer delay: each delay is the average over the ones that do.
        alike = alike / (frames - torch.arange(alike.shape[2], device=alike.device))
        alike = alike / (alike[:, :, :1] + 1e-6)
        return (1 - self.part) * alike[:, :, self.low] + self.part * alike[:, :, self.low + 1]

    def forward(self, x):
        """[batch, frames, bands] to the scores for each tempo: [batch, CLASSES]."""
        signals = self.pulses(x.transpose(1, 2).unsqueeze(1)).squeeze(2)
        echoes = self.echoes(signals)
        scores = self.scores(torch.cat([echoes, self.place.expand(len(echoes), -1, -1)], 1)).squeeze(1)
        return scores[:, BELOW:BELOW + CLASSES].flip(1)


def view(packed, song, masks):
    """A stretch of a file played faster or slower, at a random loudness and tilt: the stretch, and its tempo's
    place among the classes."""
    at, frames, bpm = song
    # Faster by `speed`, and never out of the tempos scored.
    speed = math.exp(float(torch.empty(1).uniform_(max(math.log(0.8), math.log(SLOWEST / bpm)),
                                                   min(math.log(1.25), math.log(tempo_of(CLASSES - 1) / bpm)))))
    needed = int(WINDOW * speed) + 2
    start = int(torch.randint(0, max(1, frames - needed + 1), (1,)))
    piece = packed[at + start:at + min(frames, start + needed)].astype(np.float32)

    # A file that ends before the stretch does is followed by silence.
    if len(piece) < needed:
        piece = np.concatenate([piece, np.zeros((needed - len(piece), BANDS), np.float32)])

    places = np.arange(WINDOW) * speed
    low, part = places.astype(np.int64), (places - np.floor(places)).astype(np.float32)[:, None]
    piece = torch.from_numpy((1 - part) * piece[low] + part * piece[low + 1])

    gain = 10 ** ((float(torch.rand(1)) * 33 - 30) / 20)
    tilt = (float(torch.rand(1)) * 12 - 6) * torch.linspace(-0.5, 0.5, BANDS)
    piece = torch.log1p(torch.expm1(piece) * gain * 10 ** (tilt / 20))

    for _ in range(masks):
        band, bands = int(torch.randint(0, BANDS, (1,))), int(torch.randint(1, 9, (1,)))
        piece[:, band:band + bands] = 0.0

    # The music has only just begun: silence, then as little as four seconds of it.
    if float(torch.rand(1)) < 0.3:
        piece[:int(torch.randint(0, WINDOW * 2 // 3, (1,)))] = 0.0

    return piece, class_of(bpm * speed)


class Examples(torch.utils.data.Dataset):
    """Examples with their tempos: each from a pool picked by its share, and a file picked at random from it."""

    def __init__(self, packed, pools, shares, count, masks):
        self.packed, self.count, self.masks = packed, count, masks
        self.pools = [pools[name] for name in shares]
        self.shares = torch.tensor([shares[name] for name in shares], dtype=torch.float)

    def __len__(self):
        return self.count

    def __getitem__(self, _):
        pool = self.pools[int(torch.multinomial(self.shares, 1))]
        piece, place = view(self.packed, pool[int(torch.randint(0, len(pool), (1,)))], self.masks)
        return piece, torch.tensor(place, dtype=torch.float)


def targets(places, blur):
    """Each example's tempo as chances over the classes: a bell `blur` classes wide round its place."""
    classes = torch.arange(CLASSES, device=places.device)[None, :]
    return torch.softmax(-0.5 * ((classes - places[:, None]) / blur) ** 2, 1)


@torch.no_grad()
def found(model, packed, song, device, every=43):
    """The tempo found for a whole file: the peak of its scores averaged over every twelve seconds of it."""
    at, frames, _ = song
    rows = torch.from_numpy(packed[at:at + frames].astype(np.float32))
    if frames < WINDOW:
        rows = torch.cat([rows, torch.zeros(WINDOW - frames, BANDS)])
    windows = rows.unfold(0, WINDOW, every).transpose(1, 2).to(device)
    chances = torch.cat([torch.log_softmax(model(windows[i:i + 64]).float(), 1) for i in range(0, len(windows), 64)]).mean(0)
    peak = int(chances.argmax())
    # Between the classes: the top of the curve through the peak and its neighbours.
    if 0 < peak < CLASSES - 1:
        below, top, above = (float(chances[i]) for i in (peak - 1, peak, peak + 1))
        bend = below - 2 * top + above
        return tempo_of(peak + (0.5 * (below - above) / bend if bend < 0 else 0.0))
    return tempo_of(peak)


def close(found_bpm, bpm, times=1.0):
    return abs(found_bpm / (bpm * times) - 1) <= 0.04


def score(model, packed, songs, device):
    """How often the tempo found is within 4% of the file's, how often it is that or twice, three times, a half or
    a third of it, and the tempos found."""
    model.eval()
    answers = [found(model, packed, song, device) for song in songs]
    right = sum(close(answer, song[2]) for answer, song in zip(answers, songs))
    related = sum(any(close(answer, song[2], times) for times in (1, 2, 3, 1 / 2, 1 / 3)) for answer, song in zip(answers, songs))
    return right / len(songs), related / len(songs), answers


def folded(convolution, norm):
    """A convolution's weights and biases with the batch norm after it worked in."""
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    return convolution.weight * scale.reshape(-1, *[1] * (convolution.weight.dim() - 1)), (convolution.bias - norm.running_mean) * scale + norm.bias


def pack(model):
    """The weights as src/PulseNetwork reads them: the pulses' layers, each its kernels [out][in][frame][band] and
    biases, then the pulses' own [pulse][map][band] and biases; the places [4][delay]; the scores' layers, each
    [out][in][tap] and biases, and the last one's [map] and bias."""
    floats = []
    pulses, scores = list(model.pulses), list(model.scores)
    for i, module in enumerate(pulses[:-1]):
        if isinstance(module, nn.Conv2d):
            weight, bias = folded(module, pulses[i + 1])
            floats += [weight.permute(0, 1, 3, 2), bias]
    floats += [pulses[-1].weight.squeeze(3), pulses[-1].bias, model.place]
    for i, module in enumerate(scores[:-1]):
        if isinstance(module, nn.Conv1d):
            floats += folded(module, scores[i + 1])
    floats += [scores[-1].weight, scores[-1].bias]
    return torch.cat([f.detach().cpu().float().reshape(-1) for f in floats]).numpy()


def reference_input():
    """A made-up input any language can make again: src/main.cpp has the same formula."""
    t = np.arange(WINDOW, dtype=np.float64)[:, None]
    f = np.arange(BANDS, dtype=np.float64)[None, :]
    return (1.5 + np.sin(0.29 * t) * np.cos(0.017 * t * f + 0.5) + 0.8 * (t % 19 < 2) + 0.3 * np.sin(0.7 * f)).astype(np.float32)


def write_reference(model, path):
    with torch.no_grad():
        scores = model.cpu().eval()(torch.from_numpy(reference_input())[None])[0].numpy()
    lines = ["// Written by training/train_tempo_network.py: the tempo network's scores for the made-up input in",
             "// src/main.cpp (`referenceFrame`), as PyTorch works them out. Do not edit by hand.", "",
             "#pragma once", "", "namespace astx::reference", "{",
             f"inline constexpr int tempos = {len(scores)};", "", "inline constexpr float scores[tempos] = {"]
    lines += ["    " + ", ".join(f"{v:.5f}f" for v in scores[i:i + 8]) + "," for i in range(0, len(scores), 8)]
    lines += ["};", "}", ""]
    pathlib.Path(path).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--songs", required=True)
    parser.add_argument("--mix", required=True, help="what share of the examples comes from each part, as part=share,...")
    parser.add_argument("--out", required=True)
    parser.add_argument("--pulses", type=int, default=16)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=300, help="steps in an epoch")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--decay", type=float, default=1e-2)
    parser.add_argument("--drop", type=float, default=0.1)
    parser.add_argument("--blur", type=float, default=1.5, help="how many classes wide the bell round the right tempo is")
    parser.add_argument("--masks", type=int, default=1, help="stretches of bands blanked in each example")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args()

    torch.manual_seed(options.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    quick = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")

    packed, parts = load(options.songs)
    shares = {name: float(share) for name, share in (item.split("=") for item in options.mix.split(","))}
    validation = parts["held"]
    tests = {part.removeprefix("test:"): songs for part, songs in parts.items() if part.startswith("test:")}
    print(", ".join(f"{len(parts[name])} {name} at {share:g}" for name, share in shares.items()) + f"; {len(validation)} held back; "
          + ", ".join(f"{len(songs)} of {name}" for name, songs in tests.items()) + f" to score on; {device}", flush=True)

    model = TempoNet(options.pulses, options.width, options.drop).to(device)
    print(f"{sum(p.numel() for p in model.parameters() if p.requires_grad)} weights, {DELAYS} delays", flush=True)

    average = copy.deepcopy(model)
    longest, steps = 0.998, 0
    examples = torch.utils.data.DataLoader(Examples(packed, parts, shares, options.steps * options.batch, options.masks), batch_size=options.batch,
                                           drop_last=True, num_workers=options.workers, persistent_workers=options.workers > 0)
    optimiser = torch.optim.AdamW(model.parameters(), lr=options.rate, weight_decay=options.decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=options.rate, total_steps=options.epochs * options.steps)
    best, best_state, started = -1.0, None, time.time()

    for epoch in range(options.epochs):
        model.train()
        total = 0.0

        for pieces, places in examples:
            with quick:
                scores = model(pieces.to(device)).float()
            loss = -(targets(places.to(device), options.blur) * torch.log_softmax(scores, 1)).sum(1).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += float(loss.detach())

            # Early on the average follows closely, so that it is not held to where training started.
            steps += 1
            keep = min(longest, steps / (steps + 10))

            with torch.no_grad():
                for ours, theirs in zip(average.parameters(), model.parameters()):
                    ours.lerp_(theirs, 1 - keep)
                for ours, theirs in zip(average.buffers(), model.buffers()):
                    ours.copy_(theirs)

        if epoch % 5 == 4 or epoch == options.epochs - 1:
            with quick:
                right, related, _ = score(average, packed, validation, device)
            if right >= best:
                best, best_state = right, {k: v.detach().clone() for k, v in average.state_dict().items()}
            print(f"epoch {epoch + 1:3d}: loss {total / options.steps:.3f}, held back {right:.1%} right, {related:.1%} right or a multiple"
                  f" ({time.time() - started:.0f} s)", flush=True)

    model.load_state_dict(best_state)
    out = pathlib.Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"pulses": options.pulses, "width": options.width, "state": best_state}, out / "tempo_network.pt")

    with open(out / "answers.tsv", "w") as listing:
        for name, songs in [("held", validation)] + [(f"test:{name}", songs) for name, songs in tests.items()]:
            with quick:
                right, related, answers = score(model, packed, songs, device)
            print(f"scored on {name}: {right:.1%} right, {related:.1%} right or a multiple", flush=True)
            listing.writelines(f"{name}\t{song[2]:g}\t{answer:.2f}\n" for song, answer in zip(songs, answers))

    weights = pack(model)
    (out / "tempo_network.bin").write_bytes(struct.pack(f"<{len(weights)}f", *weights))
    write_reference(model, out / "TempoReference.h")
    print(f"packed {len(weights)} floats")


if __name__ == "__main__":
    main()
