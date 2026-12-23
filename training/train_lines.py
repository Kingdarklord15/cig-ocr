"""Fine-tune the 6-character CRNN into a sentence reader.

    python training/train_lines.py --corpus corpus --start best.pth --minutes 60
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr.model import CRNN, char2idx, greedy_decode, make_batch, steps_for_width  # noqa: E402
from training.synth import Generator  # noqa: E402

OLD_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


class Batches(IterableDataset):
    """Endless batches of lines with similar widths."""

    def __init__(self, corpus, seed, pixels=16 * 480):
        self.corpus, self.seed, self.pixels = corpus, seed, pixels

    def __iter__(self):
        gen = Generator(self.corpus, seed=self.seed)
        while True:
            pool = sorted((gen.training_line() for _ in range(400)), key=lambda s: s[0].shape[1])
            batches, cur = [], []
            for s in pool:
                if cur and (len(cur) + 1) * s[0].shape[1] > self.pixels:
                    batches.append(cur)
                    cur = []
                cur.append(s)
            batches.append(cur)
            gen.rng.shuffle(batches)
            for b in batches:
                yield make_batch([i for i, _ in b]), [i.shape[1] for i, _ in b], [t for _, t in b]


def start_from_old(model, path):
    """Copy every layer; map the 36 old classes onto the new, larger character set."""
    old = torch.load(path, map_location="cpu", weights_only=True)
    new = model.state_dict()
    for k, v in old.items():
        if not k.startswith("fc."):
            new[k] = v
    for part in ("fc.weight", "fc.bias"):
        new[part][0] = old[part][0]
        for i, c in enumerate(OLD_CHARS, 1):
            new[part][char2idx[c]] = old[part][i]
            if c.isalpha():
                new[part][char2idx[c.lower()]] = old[part][i] * 0.5
    model.load_state_dict(new)


@torch.no_grad()
def evaluate(model, samples):
    model.eval()
    wrong = total = 0
    for k in range(0, len(samples), 16):
        part = samples[k:k + 16]
        logits = model(make_batch([i for i, _ in part]))
        for (_, t), (p, _) in zip(part, greedy_decode(logits, [steps_for_width(i.shape[1]) for i, _ in part])):
            wrong += edit_distance(p, t)
            total += len(t)
    model.train()
    return wrong / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--start", help="weights of the original 6-character model")
    ap.add_argument("--resume", help="weights of a sentence model to keep training")
    ap.add_argument("--out", default="weights/crnn_lines.pth")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    model = CRNN()
    if a.resume:
        model.load_state_dict({k: v.float() if v.is_floating_point() else v
                               for k, v in torch.load(a.resume, weights_only=True).items()})
    elif a.start:
        start_from_old(model, a.start)
    held = Generator(a.corpus, held_out=True, seed=99)
    val = sorted((held.training_line() for _ in range(300)), key=lambda s: s[0].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    began, best, step, seen, run = time.time(), 9.0, 0, 0, None
    last_eval = began
    model.train()
    for x, widths, texts in DataLoader(Batches(a.corpus, a.seed), batch_size=None, num_workers=1, prefetch_factor=8):
        done = (time.time() - began) / 60 / a.minutes
        lr = a.lr * min(1, (step + 1) / 200) * max(0.01, 1 - done) ** 0.9  # warm up, then decay to zero
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cpu", torch.bfloat16):
            logits = model(x)
        target = torch.tensor([char2idx[c] for t in texts for c in t])
        loss = ctc(logits.float().log_softmax(2), target, torch.tensor([steps_for_width(w) for w in widths]),
                   torch.tensor([len(t) for t in texts]))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step, seen = step + 1, seen + len(texts)
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if time.time() - last_eval > 180 or done >= 1:
            cer = evaluate(model, val)
            print(f"{(time.time() - began) / 60:5.1f} min  step {step}  lines {seen}  loss {run:.3f}  "
                  f"CER on unseen fonts {cer:.4f}", flush=True)
            if cer < best:
                best = cer
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, a.out)
            last_eval = time.time()
        if done >= 1:
            break


if __name__ == "__main__":
    main()
