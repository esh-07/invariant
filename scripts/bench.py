"""What does invariance cost? Per-op microbenchmarks and end-to-end throughput.

Single thread. Each timing is the median of several repeats; the end-to-end
runs alternate default and invariant so slow drift on a shared machine hits
both. The machine these numbers came from was running other jobs, so treat
differences under ~10% as noise.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from invariant.corpus import sample_prompts  # noqa: E402
from invariant.engine import Engine, EngineConfig, Request  # noqa: E402
from invariant.model import load_model  # noqa: E402
from invariant.ops import DEFAULT, INVARIANT, pad_to_tiles, tile_attention, tiled_linear  # noqa: E402


def timeit(fn, reps: int, inner: int) -> float:
    """Median seconds per call."""
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        times.append((time.perf_counter() - t0) / inner)
    return statistics.median(times)


@torch.no_grad()
def micro(quick: bool) -> list[dict]:
    g = torch.Generator().manual_seed(0)
    rows = []
    reps = 3 if quick else 7
    for label, k, n in [("linear qkv [128->384]", 128, 384), ("linear fc_out [512->128]", 512, 128)]:
        w = torch.randn(n, k, generator=g) * 0.05
        for m in [1, 4, 16, 64, 256, 1024]:
            x = torch.randn(m, k, generator=g)
            inner = max(1, 2000 // m)
            a = timeit(lambda: F.linear(x, w), reps, inner)
            b = timeit(lambda: tiled_linear(x, w), reps, inner)
            c = timeit(lambda: tiled_linear(x, w, tile=64), reps, inner)
            rows.append({"op": label, "shape": f"{m} rows", "default_us": a * 1e6, "invariant_us": b * 1e6,
                         "invariant_tile64_us": c * 1e6})
    H, Dh, S = 4, 32, 192
    for B in [1, 16, 64, 256]:
        q = torch.randn(B, H, Dh, generator=g)
        k = torch.randn(B, S, H, Dh, generator=g)
        v = torch.randn(B, S, H, Dh, generator=g)
        lens = torch.randint(S // 2, S + 1, (B,), generator=g)
        mask = (torch.arange(S) < lens.unsqueeze(-1)).view(B, 1, 1, S)
        kt, vt = k.transpose(1, 2), v.transpose(1, 2)
        inner = max(1, 200 // B)
        a = timeit(lambda: F.scaled_dot_product_attention(q.unsqueeze(2), kt, vt, attn_mask=mask), reps, inner)
        b = timeit(lambda: tile_attention(q, k, v, torch.arange(B), lens - 1), reps, inner)
        rows.append({"op": "attention, decode", "shape": f"{B} queries, context <= {S}", "default_us": a * 1e6, "invariant_us": b * 1e6})
    q = torch.randn(S, H, Dh, generator=g)
    k = torch.randn(S, H, Dh, generator=g)
    v = torch.randn(S, H, Dh, generator=g)
    qh, kh, vh = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    a = timeit(lambda: F.scaled_dot_product_attention(qh, kh, vh, is_causal=True), reps, 5)
    b = timeit(lambda: tile_attention(q, pad_to_tiles(k[None]), pad_to_tiles(v[None]), torch.zeros(S, dtype=torch.long), torch.arange(S)), reps, 5)
    rows.append({"op": "attention, prefill", "shape": f"one {S}-token chunk", "default_us": a * 1e6, "invariant_us": b * 1e6})
    return rows


def end_to_end(model, quick: bool) -> list[dict]:
    n, max_tokens = (16, 16) if quick else (64, 64)
    rng = np.random.default_rng(7)
    prompts = sample_prompts(rng.integers(32, 129, size=n).tolist(), 7)
    reqs = lambda: [Request(i, list(p), max_tokens, seed=i) for i, p in enumerate(prompts)]  # noqa: E731
    reps = 2 if quick else 3
    rows = []
    for conc in [8, 64]:
        res = {"default": [], "invariant": []}
        for _ in range(reps):
            for name, ops in [("default", DEFAULT), ("invariant", INVARIANT)]:
                eng = Engine(model, ops, EngineConfig(max_num_seqs=conc, chunk_size=64))
                eng.run(reqs())
                res[name].append(eng.stats.generated_tokens / eng.stats.wall_seconds)
        rows.append({
            "what": f"engine, {n} requests x {max_tokens} tokens, {conc} concurrent", "unit": "generated tok/s",
            "default": statistics.median(res["default"]), "invariant": statistics.median(res["invariant"]),
            "default_runs": res["default"], "invariant_runs": res["invariant"],
        })
    T = 128 + max_tokens
    idx = torch.randint(0, 256, (n, T), generator=torch.Generator().manual_seed(0))
    res = {"default": [], "invariant": []}
    for _ in range(reps):
        for name, ops in [("default", DEFAULT), ("invariant", INVARIANT)]:
            t0 = time.perf_counter()
            logits = model(idx, ops)
            torch.log_softmax(logits, -1)[..., 0].sum().backward()
            res[name].append(n * T / (time.perf_counter() - t0))
            model.zero_grad(set_to_none=True)
    rows.append({
        "what": f"trainer forward + backward, padded batch {n} x {T}", "unit": "tokens/s",
        "default": statistics.median(res["default"]), "invariant": statistics.median(res["invariant"]),
        "default_runs": res["default"], "invariant_runs": res["invariant"],
    })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "char-gpt.pt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "bench.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.ckpt if Path(args.ckpt).exists() else None)
    t0 = time.perf_counter()
    micro_rows = micro(args.quick)
    for r in micro_rows:
        print(f"{r['op']:28s} {r['shape']:28s} {r['default_us']:10.1f} {r['invariant_us']:10.1f} {r['invariant_us'] / r['default_us']:6.2f}x", flush=True)
    e2e = end_to_end(model, args.quick)
    for r in e2e:
        print(f"{r['what']:60s} {r['default']:9.0f} {r['invariant']:9.0f} {r['default'] / r['invariant']:5.2f}x slower", flush=True)
    meta = {"threads": torch.get_num_threads(), "torch": torch.__version__, "quick": args.quick,
            "seconds": round(time.perf_counter() - t0, 1)}
    path = Path(args.out if not args.quick else args.out.replace(".json", "_quick.json"))
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "micro": micro_rows, "end_to_end": e2e}, indent=1))


if __name__ == "__main__":
    main()
