"""Row-level properties of the invariant ops, and the per-row behaviour of the
default ops they rely on."""

import pytest
import torch
import torch.nn.functional as F

import invariant.ops as ops_mod
from invariant.ops import KEY_TILE, pad_to_tiles, tile_attention, tiled_linear

from conftest import bitwise_equal


@pytest.mark.parametrize("tile", [16, 64])
@pytest.mark.parametrize("k,n", [(64, 192), (128, 384), (512, 128), (128, 257)])
def test_tiled_linear_rows_do_not_depend_on_batch(k, n, tile):
    g = torch.Generator().manual_seed(k + n)
    w = torch.randn(n, k, generator=g) * 0.05
    x = torch.randn(300, k, generator=g)
    full = tiled_linear(x, w, tile)
    for m in [1, 2, 3, 5, 7, 15, 16, 17, 33, 64, 255]:
        assert bitwise_equal(tiled_linear(x[:m], w, tile), full[:m]), m
    perm = torch.randperm(300, generator=g)
    assert bitwise_equal(tiled_linear(x[perm], w, tile), full[perm])
    # the same row next to entirely different rows
    other = torch.randn(40, k, generator=g)
    mixed = torch.cat([other[:13], x[7:8], other[13:]])
    assert bitwise_equal(tiled_linear(mixed, w, tile)[13], full[7])


def test_tiled_linear_matches_float64():
    g = torch.Generator().manual_seed(1)
    w = torch.randn(384, 128, generator=g) * 0.05
    x = torch.randn(50, 128, generator=g)
    ref = (x.double() @ w.double().T).float()
    torch.testing.assert_close(tiled_linear(x, w), ref, atol=1e-5, rtol=1e-5)


def test_tiled_linear_keeps_leading_dims_and_grad():
    w = torch.randn(32, 16, requires_grad=True)
    x = torch.randn(3, 5, 16, requires_grad=True)
    y = tiled_linear(x, w)
    assert y.shape == (3, 5, 32)
    y.sum().backward()
    torch.testing.assert_close(x.grad, w.sum(0).expand(3, 5, 16).detach())


@pytest.mark.parametrize("d", [64, 128, 257, 512])
def test_rowwise_reductions_are_per_row_on_this_cpu(d):
    """The invariant engine keeps F.layer_norm, softmax and log_softmax as they
    are, because on this CPU they already reduce each row independently."""
    x = torch.randn(256, d, generator=torch.Generator().manual_seed(d)) * 3 + 1
    for fn in (
        lambda t: F.layer_norm(t, (d,)),
        lambda t: torch.softmax(t, -1),
        lambda t: torch.log_softmax(t, -1),
        lambda t: torch.softmax(t.double(), -1),
    ):
        full = fn(x)
        for m in [1, 2, 7, 16, 100]:
            assert torch.equal(fn(x[:m]), full[:m])


def _attn_case(seed, n_seq=5, max_len=70, H=4, Dh=16):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(1, max_len, (n_seq,), generator=g).tolist()
    S = -(-max(lens) // KEY_TILE) * KEY_TILE
    k = torch.randn(n_seq, S, H, Dh, generator=g)
    v = torch.randn(n_seq, S, H, Dh, generator=g)
    rows = [(i, p) for i, n in enumerate(lens) for p in range(n)]
    q = torch.randn(len(rows), H, Dh, generator=g)
    row_seq = torch.tensor([i for i, _ in rows])
    pos = torch.tensor([p for _, p in rows])
    return q, k, v, row_seq, pos


def test_tile_attention_matches_float64_reference():
    q, k, v, rs, pos = _attn_case(0)
    out = tile_attention(q, k, v, rs, pos)
    for r in range(q.shape[0]):
        p = pos[r].item()
        kk, vv = k[rs[r], : p + 1].double(), v[rs[r], : p + 1].double()
        s = torch.einsum("hd,shd->hs", q[r].double(), kk) / q.shape[-1] ** 0.5
        ref = torch.einsum("hs,shd->hd", torch.softmax(s, -1), vv)
        torch.testing.assert_close(out[r].double(), ref, atol=1e-6, rtol=1e-5)


def test_tile_attention_row_is_independent_of_everything_else(monkeypatch):
    q, k, v, rs, pos = _attn_case(1)
    full = tile_attention(q, k, v, rs, pos)
    # each row alone, with only its own sequence, padded to just its own tiles
    for r in range(0, q.shape[0], 7):
        p = pos[r].item()
        S = -(-(p + 1) // KEY_TILE) * KEY_TILE
        one = tile_attention(q[r : r + 1], k[rs[r] : rs[r] + 1, :S], v[rs[r] : rs[r] + 1, :S], torch.tensor([0]), pos[r : r + 1])
        assert bitwise_equal(one[0], full[r]), r
    # longer padding filled with garbage, rows reversed
    pad = 3 * KEY_TILE
    kg = torch.cat([k, torch.randn(k.shape[0], pad, *k.shape[2:]) * 50], 1)
    vg = torch.cat([v, torch.randn(v.shape[0], pad, *v.shape[2:]) * 50], 1)
    # garbage also in each sequence's own slots past its last position
    idx = torch.arange(q.shape[0]).flip(0)
    rev = tile_attention(q[idx], kg, vg, rs[idx], pos[idx])
    assert bitwise_equal(rev, full[idx])
    # a different row chunking inside the op
    monkeypatch.setattr(ops_mod, "_ROW_CHUNK_TILES", 7)
    assert bitwise_equal(tile_attention(q, k, v, rs, pos), full)


def test_tile_attention_ignores_keys_after_the_query():
    q, k, v, rs, pos = _attn_case(2)
    full = tile_attention(q, k, v, rs, pos)
    k2, v2 = k.clone(), v.clone()
    # overwrite every key/value past each sequence's last query position
    for i in range(k.shape[0]):
        last = pos[rs == i].max().item()
        k2[i, last + 1 :] = 1e3
        v2[i, last + 1 :] = -1e3
    assert bitwise_equal(tile_attention(q, k2, v2, rs, pos), full)


def test_pad_to_tiles():
    x = torch.randn(2, 17, 3)
    y = pad_to_tiles(x)
    assert y.shape == (2, 32, 3) and torch.equal(y[:, :17], x) and not y[:, 17:].any()
    assert pad_to_tiles(y) is y
