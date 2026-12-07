"""Linear layers and attention, each in a default and a batch-invariant form.

The default forms are what a plain PyTorch model does: `F.linear` over however
many rows the step happens to have, and SDPA over whatever keys the step
gathered. On this CPU both change their floating-point reduction order with
the shape of the call (see README, "What varies").

The invariant forms compute every output row with the same sequence of
floating-point operations no matter how many other rows share the call, how a
sequence's prompt was chunked, whether the row is a prefill or a decode, or how
its KV cache is laid out in memory:

* `tiled_linear` pads the rows to a multiple of TILE_ROWS and runs every tile
  through its own `F.linear` call of exactly [TILE_ROWS, K] x [K, N]. MKL picks
  its kernel from the call shape; with the shape fixed, a row's result no
  longer depends on how many rows came with it.
* `tile_attention` cuts each query's context into tiles of KEY_TILE positions,
  counted from position 0 of the sequence (not from the KV page or the chunk),
  reduces inside a tile with fixed-shape elementwise ops, and adds the tiles
  up one at a time in position order. Tiles past a query's own position are
  skipped with `torch.where`, not added as zeros, so padding a batch to a
  longer context cannot change a row's result.

Norms and softmax are left alone: on this CPU they are already per-row
invariant, which tests/test_ops.py checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

TILE_ROWS = 16
KEY_TILE = 16
_ROW_CHUNK_TILES = 2048  # bounds the [rows, tiles, KEY_TILE, H, Dh] intermediate


@dataclass(frozen=True)
class Ops:
    """Which implementation the model uses for its matmuls and its attention."""

    linear: str = "default"  # "default" | "invariant"
    attention: str = "default"  # "default" | "invariant"

    @property
    def name(self) -> str:
        if self.linear == self.attention:
            return self.linear
        return f"linear={self.linear},attention={self.attention}"


DEFAULT = Ops("default", "default")
INVARIANT = Ops("invariant", "invariant")
ALL_OPS = {
    "default": DEFAULT,
    "invariant linear only": Ops("invariant", "default"),
    "invariant attention only": Ops("default", "invariant"),
    "invariant": INVARIANT,
}


def tiled_linear(x: torch.Tensor, w: torch.Tensor, tile: int = TILE_ROWS) -> torch.Tensor:
    """x @ w.T where each output row comes from a GEMM call of one fixed shape."""
    lead, k = x.shape[:-1], x.shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    m = x2.shape[0]
    if m == 0:
        return x.new_zeros(*lead, w.shape[0])
    pad = (-m) % tile
    if pad:
        x2 = torch.cat([x2, x2.new_zeros(pad, k)])
    out = torch.cat([F.linear(x2[i : i + tile], w) for i in range(0, m + pad, tile)])
    return out[:m].reshape(*lead, w.shape[0])


def linear(x: torch.Tensor, w: torch.Tensor, ops: Ops) -> torch.Tensor:
    if ops.linear == "invariant":
        return tiled_linear(x, w)
    return F.linear(x, w)


def pad_to_tiles(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Zero-pad `dim` up to a multiple of KEY_TILE."""
    pad = (-x.shape[dim]) % KEY_TILE
    if not pad:
        return x
    shape = list(x.shape)
    shape[dim] = pad
    return torch.cat([x, x.new_zeros(shape)], dim=dim)


def tile_attention(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    row_seq: torch.Tensor,
    pos: torch.Tensor,
) -> torch.Tensor:
    """Causal attention for a set of query rows, in a fixed reduction order.

    q: [R, H, Dh] queries. k_ctx, v_ctx: [N, S, H, Dh], the keys and values of
    N sequences in position order, S a multiple of KEY_TILE (anything past a
    query's position is ignored, so it may be stale cache contents or padding).
    row_seq: [R] which sequence each query belongs to. pos: [R] the query's
    position; it attends to keys 0..pos of its sequence.
    """
    R, H, Dh = q.shape
    N, S = k_ctx.shape[:2]
    assert S % KEY_TILE == 0, "pad the context with pad_to_tiles first"
    kt = k_ctx.view(N, S // KEY_TILE, KEY_TILE, H, Dh)
    vt = v_ctx.view(N, S // KEY_TILE, KEY_TILE, H, Dh)
    out = q.new_empty(R, H, Dh)
    # Rows come in runs from one sequence (a prefill chunk, a trainer sequence)
    # or alone (a decode). A run reads its sequence's keys as a broadcast view;
    # lone rows are batched with a gather. Either way each row goes through
    # _attend_rows, whose per-row arithmetic does not depend on the grouping.
    rs = row_seq.tolist()
    singles: list[int] = []
    i = 0
    while i < R:
        j = i + 1
        while j < R and rs[j] == rs[i]:
            j += 1
        if j - i == 1:
            singles.append(i)
        else:
            nt = int(pos[i:j].max()) // KEY_TILE + 1
            step = max(1, _ROW_CHUNK_TILES // nt)
            for r0 in range(i, j, step):
                r1 = min(j, r0 + step)
                out[r0:r1] = _attend_rows(q[r0:r1], kt[rs[i], :nt].unsqueeze(0), vt[rs[i], :nt].unsqueeze(0), pos[r0:r1])
        i = j
    if singles:
        idx = torch.tensor(singles)
        nt = int(pos[idx].max()) // KEY_TILE + 1
        step = max(1, _ROW_CHUNK_TILES // nt)
        for c0 in range(0, len(singles), step):
            ii = idx[c0 : c0 + step]
            ss = row_seq[ii]
            out[ii] = _attend_rows(q[ii], kt[ss, :nt], vt[ss, :nt], pos[ii])
    return out


def _attend_rows(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """q [r, H, Dh]; k, v [r or 1, nt, KEY_TILE, H, Dh] covering at least every
    row's own tiles; pos [r]. Tiles past a row's position contribute nothing."""
    r, H, Dh = q.shape
    nt = k.shape[1]
    key_pos = torch.arange(nt * KEY_TILE).view(1, nt, KEY_TILE, 1)
    s = (q.view(r, 1, 1, H, Dh) * k).sum(-1) * Dh**-0.5  # [r, nt, KEY_TILE, H]
    valid = key_pos <= pos.view(r, 1, 1, 1)
    s = s.masked_fill(~valid, float("-inf"))
    m = s.amax(dim=(1, 2), keepdim=True).detach()  # max is exact in any order
    p = torch.exp(s - m)  # exactly 0 where masked
    o_tiles = torch.where(valid.unsqueeze(-1), p.unsqueeze(-1) * v, 0.0).sum(2)  # [r, nt, H, Dh]
    l_tiles = p.sum(2)  # [r, nt, H]
    last = pos // KEY_TILE
    acc_o = q.new_zeros(r, H, Dh)
    acc_l = q.new_zeros(r, H)
    for t in range(nt):  # one tile at a time, in position order
        use = (last >= t).view(r, 1)
        acc_l = torch.where(use, acc_l + l_tiles[:, t], acc_l)
        acc_o = torch.where(use.unsqueeze(-1), acc_o + o_tiles[:, t], acc_o)
    return acc_o / acc_l.unsqueeze(-1)


def causal_attention_dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ops: Ops) -> torch.Tensor:
    """Full-sequence causal attention for a [B, T, H, Dh] batch (the trainer's path)."""
    B, T, H, Dh = q.shape
    if ops.attention == "invariant":
        row_seq = torch.arange(B).repeat_interleave(T)
        pos = torch.arange(T).repeat(B)
        out = tile_attention(q.reshape(B * T, H, Dh), pad_to_tiles(k), pad_to_tiles(v), row_seq, pos)
        return out.view(B, T, H, Dh)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
    return out.transpose(1, 2)
