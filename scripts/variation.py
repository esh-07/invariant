"""Step 1 and 2 end to end: does the same request get the same logits, and the
same tokens, when its batch, chunking, KV paging or preemption changes?

32 target requests (held-out stdlib prompts of 32-128 bytes, 64 sampled bytes
each at temperature 1, one RNG seed per request) are run under each condition
and compared with the reference run, for four op configurations: all default,
invariant linear only, invariant attention only, all invariant.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from invariant.compare import compare_forced, compare_sequences  # noqa: E402
from invariant.corpus import sample_prompts  # noqa: E402
from invariant.engine import Engine, EngineConfig, Request  # noqa: E402
from invariant.model import load_model  # noqa: E402
from invariant.ops import ALL_OPS  # noqa: E402


def make_requests(n: int, seed: int, first_id: int, max_tokens: int) -> list[Request]:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(32, 129, size=n).tolist()
    prompts = sample_prompts(lengths, seed)
    return [Request(first_id + i, p, max_tokens, seed=seed * 100_000 + i, temperature=1.0) for i, p in enumerate(prompts)]


def fresh(reqs):
    return [Request(r.request_id, list(r.prompt), r.max_tokens, r.seed, r.temperature) for r in reqs]


def run(model, ops, reqs, **cfg):
    eng = Engine(model, ops, EngineConfig(record_logits=True, **cfg))
    fin = eng.run(fresh(reqs))
    st = eng.stats
    return fin, {"steps": st.steps, "max_decode_batch": st.max_decode_batch, "preemptions": st.preemptions,
                 "recomputed_tokens": st.recomputed_tokens, "seconds": round(st.wall_seconds, 2)}


@torch.no_grad()
def trainer_logits(model, ops, seqs: list, batched: bool) -> dict:
    """Teacher-forced logits at the generated positions, from the trainer's
    full-sequence forward: one sequence at a time, or all of them right-padded
    into one batch."""
    out = {}
    groups = [seqs] if batched else [[s] for s in seqs]
    for grp in groups:
        T = max(s.num_tokens for s in grp) - 1
        idx = torch.zeros(len(grp), T, dtype=torch.long)
        for i, s in enumerate(grp):
            idx[i, : s.num_tokens - 1] = torch.tensor(s.tokens[:-1])
        logits = model(idx, ops)
        for i, s in enumerate(grp):
            out[s.req.request_id] = logits[i, s.prompt_len - 1 : s.num_tokens - 1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "char-gpt.pt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "variation.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    ckpt = args.ckpt if Path(args.ckpt).exists() else None
    model = load_model(ckpt)

    n_targets, max_tokens = (8, 16) if args.quick else (32, 64)
    batches = [2, 8, 32] if args.quick else [2, 4, 8, 16, 32, 64, 128, 256]
    targets = make_requests(n_targets, seed=1, first_id=0, max_tokens=max_tokens)
    fillers = make_requests(max(batches) - n_targets, seed=2, first_id=10_000, max_tokens=max_tokens) if max(batches) > n_targets else []
    rids = [r.request_id for r in targets]

    rows = []
    t_all = time.perf_counter()
    for ops_name, ops in ALL_OPS.items():
        t0 = time.perf_counter()
        alone, info = run(model, ops, targets, max_num_seqs=1)

        def add(source, setting, cmp, info):
            rows.append({"ops": ops_name, "source": source, "setting": setting, **cmp, **info})

        for B in batches:
            reqs = targets + fillers[: max(0, B - n_targets)]
            fin, info = run(model, ops, reqs, max_num_seqs=B)
            add("batch composition", f"{B} concurrent", compare_sequences(alone, fin, rids), info)
        for c in [8, 32]:
            fin, info = run(model, ops, targets, max_num_seqs=1, chunk_size=c)
            add("chunked prefill", f"chunks of {c}", compare_sequences(alone, fin, rids), info)
        for page in [8, 32, 256]:
            fin, info = run(model, ops, targets, max_num_seqs=1, block_size=page, num_blocks=65536 // page)
            label = "one 256-slot page (contiguous)" if page == 256 else f"{page}-slot pages"
            add("KV paging", label, compare_sequences(alone, fin, rids), info)
        B = min(32, n_targets)
        ample, _ = run(model, ops, targets, max_num_seqs=B)
        tight, info = run(model, ops, targets, max_num_seqs=B, num_blocks=48 if args.quick else 160)
        add("preemption + recompute", f"{B} concurrent, small KV pool vs ample", compare_sequences(ample, tight, rids), info)
        for batched in [False, True]:
            lg = trainer_logits(model, ops, [alone[r] for r in rids], batched)
            setting = f"padded batch of {n_targets}" if batched else "one sequence at a time"
            add("trainer forward vs sampler", setting, compare_forced(alone, lg, rids), {})
        print(f"{ops_name}: {time.perf_counter() - t0:.1f}s", flush=True)

    meta = {
        "checkpoint": bool(ckpt), "targets": n_targets, "max_tokens": max_tokens, "temperature": 1.0,
        "prompt_lengths": "32-128 bytes, held-out stdlib", "seconds": round(time.perf_counter() - t_all, 1),
        "quick": args.quick, "reference": "each target alone (max_num_seqs=1), whole-prompt prefill, 16-slot pages",
    }
    out = Path(args.out if not args.quick else args.out.replace(".json", "_quick.json"))
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    for r in rows:
        print(f"{r['ops']:26s} {r['source']:28s} {r['setting']:40s} diff_pos={r['positions_differing']:5d}/{r['positions']:5d} "
              f"max={r['max_abs_logit_diff']:.2e} div={r['diverged']} flips/M={r['expected_flips_per_M']:.2f}")


if __name__ == "__main__":
    main()
