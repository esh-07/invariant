"""Step 1: which ops change a row's float32 result when its surroundings change?

Each op is run on the model's own shapes (and, for the linear layers, the
trained weights when a checkpoint exists) with one fixed "probe" row, while the
variation source changes: the number of rows in the call, extra masked keys,
prefill vs decode, where a chunked prefill splits, the KV page size. For each
op and source it records how many distinct results the probe row took and the
largest absolute difference from the first one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from invariant.model import load_model  # noqa: E402
from invariant.ops import KEY_TILE, pad_to_tiles, tile_attention, tiled_linear  # noqa: E402


def summarize(results: list[torch.Tensor]) -> dict:
    base = results[0]
    distinct = []
    for r in results:
        if not any(torch.equal(r.view(torch.int32), d.view(torch.int32)) for d in distinct):
            distinct.append(r)
    return {
        "variants": len(results),
        "distinct": len(distinct),
        "max_abs_diff": max((r - base).abs().max().item() for r in results),
    }


def groups(results: list[torch.Tensor], labels: list[int]) -> str:
    """Runs of consecutive labels that give the same bits, e.g. '1 | 2-5 | 6-256'."""
    out, start = [], 0
    for i in range(1, len(results) + 1):
        if i == len(results) or not torch.equal(results[i].view(torch.int32), results[start].view(torch.int32)):
            lo, hi = labels[start], labels[i - 1]
            out.append(f"{lo}" if lo == hi else f"{lo}-{hi}")
            start = i
    return " | ".join(out)


def sdpa(q, k, v, mask=None, causal=False):
    """q [n, H, Dh], k/v [S, H, Dh] for one sequence."""
    o = F.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
        attn_mask=None if mask is None else mask.view(1, 1, *mask.shape), is_causal=causal,
    )
    return o.squeeze(0).transpose(0, 1)


def manual(q, k, v, mask=None, causal=False):
    s = torch.einsum("nhd,shd->hns", q, k) / q.shape[-1] ** 0.5
    if causal:
        mask = torch.ones(q.shape[0], k.shape[0], dtype=torch.bool).tril(k.shape[0] - q.shape[0])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.einsum("hns,shd->nhd", torch.softmax(s, -1), v)


def tiled(q, k, v, start: int):
    """tile_attention for queries at positions start..start+n-1 of one sequence."""
    n = q.shape[0]
    return tile_attention(q, pad_to_tiles(k.unsqueeze(0)), pad_to_tiles(v.unsqueeze(0)),
                          torch.zeros(n, dtype=torch.long), start + torch.arange(n))


ATTN = {"SDPA": sdpa, "manual (matmul, softmax, matmul)": manual}


PAD_LENGTHS = [33, 57, 100, 150, 192]


def padding_variants(fn, q, k, v, L: int, g: torch.Generator) -> list[torch.Tensor]:
    """The query at position L-1 against its L keys followed by 0..63 masked garbage keys."""
    H, Dh = k.shape[1:]
    extra_k = torch.randn(64, H, Dh, generator=g)
    extra_v = torch.randn(64, H, Dh, generator=g)
    out = []
    for pad in range(64):
        kk = torch.cat([k[:L], extra_k[:pad]])
        vv = torch.cat([v[:L], extra_v[:pad]])
        mask = (torch.arange(L + pad) < L).view(1, -1)
        out.append(fn(q[L - 1 : L], kk, vv, mask=mask)[0])
    return out


def merge(per_length: list[list[torch.Tensor]]) -> dict:
    """Summaries over several context lengths. Each length probes a different
    query (the one at position L-1), so results are only comparable within one
    length: `variants` is the number of paddings per length, `distinct` the
    most distinct results at any one length, and `lengths_varying` how many
    lengths vary at all."""
    s = [summarize(r) for r in per_length]
    assert len({x["variants"] for x in s}) == 1
    return {
        "variants": s[0]["variants"],
        "distinct": max(x["distinct"] for x in s),
        "max_abs_diff": max(x["max_abs_diff"] for x in s),
        "lengths_varying": f"{sum(x['distinct'] > 1 for x in s)} of {len(s)}",
        "per_length_distinct": dict(zip(PAD_LENGTHS, [x["distinct"] for x in s])),
    }


def attention_rows(T: int, H: int, Dh: int, g: torch.Generator) -> list[dict]:
    q = torch.randn(T, H, Dh, generator=g)
    k = torch.randn(T, H, Dh, generator=g)
    v = torch.randn(T, H, Dh, generator=g)
    rows = []
    p = T - 1  # probe: the last position, which sees every key

    for name, fn in ATTN.items():
        # 1. other decode rows in the same call (equal context lengths)
        res = []
        for b in [1, 2, 4, 16, 64]:
            qs = torch.cat([q[p : p + 1], torch.randn(b - 1, H, Dh, generator=g)])
            if fn is sdpa:
                o = F.scaled_dot_product_attention(
                    qs.unsqueeze(2), k.transpose(0, 1).expand(b, H, T, Dh), v.transpose(0, 1).expand(b, H, T, Dh)
                )[:, :, 0]
            else:
                s = torch.einsum("bhd,shd->bhs", qs, k) / Dh**0.5
                o = torch.einsum("bhs,shd->bhd", torch.softmax(s, -1), v)
            res.append(o[0])
        rows.append({"op": name, "source": "decode rows in the call (1-64)", **summarize(res)})
        # 2. masked padding keys after the real context (a co-batched longer
        # sequence, or a partly filled last KV page). Several context lengths:
        # whether padding matters depends on where the real keys end relative
        # to the 16-float vector width, so one length is not enough.
        res_by_len = [padding_variants(fn, q, k, v, L, g) for L in PAD_LENGTHS if L <= T]
        rows.append({"op": name, "source": "masked padding keys (0-63)", **merge(res_by_len)})
        # 3. prefill vs decode, at every position
        full = fn(q, k, v, causal=True)
        res_pd = [(full[t], fn(q[t : t + 1], k[: t + 1], v[: t + 1])[0]) for t in range(T)]
        nd = sum(not torch.equal(a, b) for a, b in res_pd)
        rows.append({
            "op": name, "source": "prefill vs decode (each position)", "variants": T,
            "distinct": None, "positions_differing": nd,
            "max_abs_diff": max((a - b).abs().max().item() for a, b in res_pd),
        })
        # 4. chunked prefill split points
        res = [full]
        for c in [1, 7, 16, 33, 64, 100]:
            outs = []
            for s0 in range(0, T, c):
                n = min(c, T - s0)
                mask = torch.arange(s0 + n).unsqueeze(0) <= (s0 + torch.arange(n)).unsqueeze(1)
                outs.append(fn(q[s0 : s0 + n], k[: s0 + n], v[: s0 + n], mask=mask))
            res.append(torch.cat(outs))
        rows.append({"op": name, "source": "chunked prefill size (1-100 vs whole)", **summarize(res)})

    # the invariant op under the same four sources
    name = "tile_attention (invariant)"
    res = []
    for b in [1, 2, 4, 16, 64]:
        qs = torch.cat([q[p : p + 1], torch.randn(b - 1, H, Dh, generator=g)])
        o = tile_attention(qs, pad_to_tiles(k.unsqueeze(0)), pad_to_tiles(v.unsqueeze(0)),
                           torch.zeros(b, dtype=torch.long), torch.full((b,), p))
        res.append(o[0])
    rows.append({"op": name, "source": "decode rows in the call (1-64)", **summarize(res)})
    res_by_len = [padding_variants(lambda qq, kk, vv, mask: tiled(qq, kk, vv, L - 1), q, k, v, L, g) for L in PAD_LENGTHS if L <= T]
    rows.append({"op": name, "source": "masked padding keys (0-63)", **merge(res_by_len)})
    full = tiled(q, k, v, 0)
    res_pd = [(full[t], tiled(q[t : t + 1], k[: t + 1], v[: t + 1], t)[0]) for t in range(T)]
    rows.append({
        "op": name, "source": "prefill vs decode (each position)", "variants": T, "distinct": None,
        "positions_differing": sum(not torch.equal(a, b) for a, b in res_pd),
        "max_abs_diff": max((a - b).abs().max().item() for a, b in res_pd),
    })
    res = [full]
    for c in [1, 7, 16, 33, 64, 100]:
        res.append(torch.cat([tiled(q[s0 : s0 + c], k[: s0 + c], v[: s0 + c], s0) for s0 in range(0, T, c)]))
    rows.append({"op": name, "source": "chunked prefill size (1-100 vs whole)", **summarize(res)})

    # paged gather: write K into randomly placed pages, read it back
    res = []
    for page in [1, 4, 16, 64, 256]:
        nb = -(-T // page)
        flat = torch.cat([k, k.new_zeros(nb * page - T, H, Dh)])
        store = torch.randn(nb + 7, page, H, Dh, generator=g)
        ids = torch.randperm(nb + 7, generator=g)[:nb]
        store[ids] = flat.view(nb, page, H, Dh)
        res.append(store[ids].view(nb * page, H, Dh)[:T])
    rows.append({"op": "paged gather (index_select of pages)", "source": "page size (1-256)", **summarize(res)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "char-gpt.pt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "survey.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    ckpt = args.ckpt if Path(args.ckpt).exists() else None
    model = load_model(ckpt)
    cfg = model.cfg
    g = torch.Generator().manual_seed(0)
    max_rows = 64 if args.quick else 256
    Ms = list(range(1, max_rows + 1))
    rows = []

    x = torch.randn(max_rows, 4 * cfg.d_model, generator=g)
    blk = model.blocks[0]
    for label, w in [
        ("qkv", blk.qkv.weight), ("fc", blk.fc.weight), ("fc_out", blk.fc_out.weight), ("lm_head", model.wte.weight),
    ]:
        w = w.detach()
        xin = x[:, : w.shape[1]].contiguous()
        for opname, fn in [("F.linear", F.linear), ("tiled_linear (invariant)", tiled_linear)]:
            res = [fn(xin[:m], w)[0] for m in Ms]
            rows.append({
                "op": f"{opname} {label} [{w.shape[1]}->{w.shape[0]}]", "source": f"rows in the call (1-{max_rows})",
                **summarize(res), "groups": groups(res, Ms),
            })

    d = cfg.d_model
    xn = torch.randn(max_rows, d, generator=g) * 3 + 1
    ln = model.blocks[0].ln1
    xv = torch.randn(max_rows, cfg.vocab_size, generator=g) * 3
    for opname, fn, inp in [
        ("LayerNorm", lambda t: F.layer_norm(t, (d,), ln.weight.detach(), ln.bias.detach()), xn),
        ("RMSNorm (F.rms_norm)", lambda t: F.rms_norm(t, (d,)), xn),
        ("RMSNorm (x * rsqrt(mean(x^2)))", lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6), xn),
        ("softmax over the vocabulary", lambda t: torch.softmax(t, -1), xv),
        ("log_softmax over the vocabulary", lambda t: torch.log_softmax(t, -1), xv),
    ]:
        res = [fn(inp[:m])[0] for m in Ms]
        rows.append({"op": opname, "source": f"rows in the call (1-{max_rows})", **summarize(res), "groups": groups(res, Ms)})

    rows += attention_rows(T=96 if args.quick else 192, H=cfg.n_head, Dh=cfg.head_dim, g=g)
    meta = {"checkpoint": bool(ckpt), "threads": torch.get_num_threads(), "torch": torch.__version__,
            "key_tile": KEY_TILE, "quick": args.quick}
    out = Path(args.out if not args.quick else args.out.replace(".json", "_quick.json"))
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    for r in rows:
        print(f"{r['op']:45s} {r['source']:40s} distinct={r.get('distinct')} max={r['max_abs_diff']:.2e} {r.get('groups', '')} {r.get('positions_differing', '')}")


if __name__ == "__main__":
    main()
