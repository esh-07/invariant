"""Train the byte-level GPT on stdlib source for a fixed wall-clock budget.

Adapted from my fanout repo. Nothing in this repo needs a good model: the
invariance results hold for any weights. The checkpoint exists so that the
token-flip counts are measured on a model with realistic, peaked next-byte
distributions rather than the near-uniform ones of a random init.

The step count and the learning-rate schedule follow wall-clock time, so a
rerun takes a different number of steps and gives different weights. The
checkpoint behind the committed results is committed itself
(checkpoints/char-gpt.pt, 789 steps); retraining it changes every default-ops
number in results/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_OUT = ROOT / "checkpoints" / "char-gpt.pt"

from invariant.corpus import load_split  # noqa: E402
from invariant.model import GPT, ModelConfig  # noqa: E402


def batches(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator):
    while True:
        starts = rng.integers(0, len(data) - seq - 1, size=batch)
        x = np.stack([data[s : s + seq + 1] for s in starts]).astype(np.int64)
        t = torch.from_numpy(x)
        yield t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate(model: GPT, data: np.ndarray, seq: int, n: int = 16) -> float:
    rng = np.random.default_rng(1234)
    x, y = next(batches(data, n, seq, rng))
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    train, heldout = load_split("train"), load_split("heldout")
    cfg = ModelConfig()
    model = GPT(cfg)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    budget = args.minutes * 60
    warmup = 50
    rng = np.random.default_rng(0)
    log = []
    t0 = time.perf_counter()
    for step, (x, y) in enumerate(batches(train, args.batch, args.seq, rng)):
        elapsed = time.perf_counter() - t0
        if elapsed > budget:
            break
        frac = min(elapsed / budget, 1.0)  # cosine schedule over wall-clock, not steps
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            model.eval()
            val = evaluate(model, heldout, args.seq)
            model.train()
            log.append({"step": step, "seconds": round(elapsed, 1), "train": loss.item(), "heldout": val})
            print(json.dumps(log[-1]), flush=True)

    model.eval()
    params = sum(p.numel() for p in model.parameters())
    final = {
        "steps": step, "tokens": step * args.batch * args.seq, "params": params,
        "heldout_loss": evaluate(model, heldout, args.seq, 64),
    }
    print(json.dumps(final))
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "model": model.state_dict()}, out)
    # results/train_log.json describes the committed checkpoint; a run written
    # anywhere else logs next to its own checkpoint instead of overwriting it.
    log_path = ROOT / "results" / "train_log.json" if out == DEFAULT_OUT else out.with_name(out.stem + "_log.json")
    log_path.parent.mkdir(exist_ok=True)
    log_path.write_text(json.dumps({"log": log, "final": final}, indent=1))


if __name__ == "__main__":
    main()
