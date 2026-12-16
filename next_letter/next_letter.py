"""Next-letter predictor that knows whether you are at the beginning,
middle or end of a sentence (judged by length).

Train:    python next_letter.py train --data books/*.txt --test held_out/*.txt
Predict:  python next_letter.py predict "The cat sat on th"
Try it:   python next_letter.py interactive
"""
import argparse
import re
import time

import numpy as np
import torch
import torch.nn as nn

CHARS = "abcdefghijklmnopqrstuvwxyz ,'.?!"
PAD = len(CHARS)                  # "nothing typed yet"
IDX = {c: i for i, c in enumerate(CHARS)}
CONTEXT = 12                      # previous keys the model sees
STAGES = ["beginning", "middle", "end"]


def clean(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"\[[^\]]*\]", " ", text)               # editorial notes
    text = re.sub(r"\b(mr|mrs|ms|dr|st)\.", r"\1", text)  # not sentence ends
    text = re.sub(r"[;:]|--", ",", text)
    text = re.sub(r"[^a-z ,'.?!]", " ", text)
    return re.sub(r"\s+", " ", text)


def sentences(text):
    found = re.findall(r"[^.?!]+[.?!]", clean(text))
    return [s.strip(" ,'") for s in found if len(s.strip(" ,'")) > 1]


def load(paths):
    out = []
    for p in paths:
        with open(p, encoding="latin-1") as f:
            out += sentences(f.read())
    return out


def stage_of(typed, typical_len):
    """The full length of a sentence is unknown while it is being typed, so
    compare the characters typed so far with a typical sentence length."""
    progress = typed / typical_len
    return 0 if progress < 1 / 3 else (1 if progress < 2 / 3 else 2)


def make_examples(sents, typical_len):
    contexts, stages, targets = [], [], []
    for s in sents:
        ids = [PAD] * CONTEXT + [IDX[c] for c in s]
        for i in range(len(s)):
            contexts.append(ids[i:i + CONTEXT])
            stages.append(stage_of(i, typical_len))
            targets.append(ids[i + CONTEXT])
    return (torch.tensor(np.array(contexts, dtype=np.int64)),
            torch.tensor(stages), torch.tensor(targets))


class NextLetter(nn.Module):
    def __init__(self, use_stage=True):
        super().__init__()
        self.use_stage = use_stage
        self.char_emb = nn.Embedding(len(CHARS) + 1, 24)
        self.stage_emb = nn.Embedding(len(STAGES), 8)
        self.net = nn.Sequential(
            nn.Linear(CONTEXT * 24 + 8, 384), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(384, 384), nn.GELU(),
            nn.Linear(384, len(CHARS)))

    def forward(self, context, stage):
        s = self.stage_emb(stage)
        if not self.use_stage:
            s = s * 0
        return self.net(torch.cat([self.char_emb(context).flatten(1), s], 1))


def fit(model, data, epochs, batch=512):
    x, s, y = data
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    steps = epochs * (len(y) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        order, total, start = torch.randperm(len(y)), 0.0, time.time()
        for b in range(len(y) // batch):
            i = order[b * batch:(b + 1) * batch]
            loss = loss_fn(model(x[i], s[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"  epoch {epoch + 1}/{epochs}  loss {total / (b + 1):.3f}"
              f"  ({time.time() - start:.0f}s)", flush=True)


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    x, s, y = data
    top1, top3 = [], []
    for i in range(0, len(y), 4096):
        best = model(x[i:i + 4096], s[i:i + 4096]).topk(3).indices
        hit = best == y[i:i + 4096, None]
        top1.append(hit[:, 0])
        top3.append(hit.any(1))
    top1, top3 = torch.cat(top1), torch.cat(top3)
    result = {"all": (top1.float().mean().item(), top3.float().mean().item())}
    for k, name in enumerate(STAGES):
        m = s == k
        result[name] = (top1[m].float().mean().item(),
                        top3[m].float().mean().item())
    return result


@torch.no_grad()
def predict(model, typical_len, text, k=3):
    """Return the sentence stage and the k most likely next keys."""
    model.eval()
    current = re.split(r"[.?!]", clean(text))[-1].lstrip()
    context = ([PAD] * CONTEXT + [IDX[c] for c in current])[-CONTEXT:]
    stage = stage_of(len(current), typical_len)
    probs = model(torch.tensor([context]), torch.tensor([stage])).softmax(1)[0]
    top = probs.topk(k)
    return STAGES[stage], [(CHARS[i], p) for p, i in
                           zip(top.values.tolist(), top.indices.tolist())]


def show(model, typical_len, text):
    stage, guesses = predict(model, typical_len, text)
    names = {" ": "space"}
    print(f"[{stage}] " + "   ".join(
        f"{names.get(c, c)} {p:.0%}" for c, p in guesses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict", "interactive"])
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--data", nargs="+", help="training .txt files")
    ap.add_argument("--test", nargs="+", help="held-out .txt files")
    ap.add_argument("--model", default="next_letter.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--compare", action="store_true",
                    help="also train without the stage feature")
    args = ap.parse_args()

    if args.mode == "train":
        if not args.data:
            ap.error("train needs --data")
        torch.manual_seed(0)
        train_sents = load(args.data)
        typical_len = float(np.median([len(s) for s in train_sents]))
        train = make_examples(train_sents, typical_len)
        test = make_examples(load(args.test), typical_len) if args.test else None
        print(f"{len(train_sents):,} sentences, {len(train[2]):,} key presses,"
              f" typical length {typical_len:.0f} characters")
        variants = [True, False] if args.compare else [True]
        for use_stage in variants:
            label = "with stage" if use_stage else "without stage"
            print(f"Training {label}")
            torch.manual_seed(0)
            model = NextLetter(use_stage)
            fit(model, train, args.epochs)
            if test:
                for name, (a, b) in evaluate(model, test).items():
                    print(f"  {label:14s}{name:10s} top-1 {a:.2%}  top-3 {b:.2%}")
            if use_stage:
                torch.save({"state": model.state_dict(),
                            "typical_len": typical_len}, args.model)
        return

    saved = torch.load(args.model, weights_only=True)
    model = NextLetter()
    model.load_state_dict(saved["state"])
    if args.mode == "predict":
        show(model, saved["typical_len"], args.text)
    else:
        print("Type some text and press Enter. Blank line quits.")
        while text := input("> "):
            show(model, saved["typical_len"], text)


if __name__ == "__main__":
    main()
