"""A small paged-KV engine: continuous batching, chunked prefill, preemption.

Adapted from my fanout repo, without group fork and prefix caching. What is
new is that the engine takes an `Ops` and has two attention paths:

* default: fanout's. Decode rows are gathered into one batch padded to the
  longest context and handed to SDPA with a mask; a prefill chunk at position
  0 uses SDPA with is_causal, a later chunk gathers its context and uses an
  offset mask. Linear layers see however many tokens the step has.
* invariant: every query row, decode or prefill, goes through
  `ops.tile_attention` over its own context read back from the cache, and the
  linear layers use `ops.tiled_linear`.

A step's K/V are written to the cache before any attention in that layer reads
it, so a prefill chunk reads its own keys back through the page table exactly
as a later decode will.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from invariant.model import GPT
from invariant.ops import DEFAULT, Ops, linear, pad_to_tiles, tile_attention
from invariant.sampler import sample


@dataclass
class Request:
    request_id: int
    prompt: list[int]
    max_tokens: int
    seed: int
    temperature: float = 1.0


class Sequence:
    """`num_computed` counts tokens whose K/V are in the cache. Prefill, chunked
    prefill, decode and recompute after preemption are all the same operation:
    run tokens[num_computed:] through the model."""

    def __init__(self, req: Request):
        self.req = req
        self.tokens: list[int] = list(req.prompt)
        self.prompt_len = len(req.prompt)
        self.num_computed = 0
        self.block_table: list[int] = []
        self.generator = torch.Generator().manual_seed(req.seed)
        self.preemptions = 0
        self.logits: list[torch.Tensor] = []
        self.logprobs: list[float] = []

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def done(self) -> bool:
        return self.num_tokens - self.prompt_len >= self.req.max_tokens


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks
        return self._free.pop()

    def free(self, b: int) -> None:
        self._free.append(b)


@dataclass(frozen=True)
class EngineConfig:
    num_blocks: int = 4096
    block_size: int = 16  # KV page size; independent of the attention's key tile
    max_num_seqs: int = 256
    max_batched_tokens: int = 1024  # token budget per step
    chunk_size: int = 1024  # most prefill tokens one sequence gets per step
    record_logits: bool = False


@dataclass
class Stats:
    steps: int = 0
    tokens_computed: int = 0
    generated_tokens: int = 0
    preemptions: int = 0
    recomputed_tokens: int = 0
    max_decode_batch: int = 0
    wall_seconds: float = 0.0
    decode_batch_hist: dict = field(default_factory=dict)


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class Engine:
    def __init__(self, model: GPT, ops: Ops = DEFAULT, cfg: EngineConfig = EngineConfig()):
        self.model, self.ops, self.cfg = model, ops, cfg
        mc = model.cfg
        shape = (mc.n_layer, cfg.num_blocks, cfg.block_size, mc.n_head, mc.head_dim)
        self.k = torch.zeros(shape)
        self.v = torch.zeros(shape)
        self.alloc = BlockAllocator(cfg.num_blocks)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.finished: dict[int, Sequence] = {}
        self.stats = Stats()

    # ---------------------------------------------------------------- schedule

    def add(self, req: Request) -> None:
        if len(req.prompt) + req.max_tokens > self.model.cfg.max_position:
            raise ValueError("sequence longer than the model's max_position")
        self.waiting.append(Sequence(req))

    def _ensure_blocks(self, seq: Sequence, upto: int) -> bool:
        need = cdiv(upto, self.cfg.block_size) - len(seq.block_table)
        if need > self.alloc.num_free:
            return False
        seq.block_table.extend(self.alloc.allocate() for _ in range(max(0, need)))
        return True

    def _release(self, seq: Sequence) -> None:
        for b in reversed(seq.block_table):
            self.alloc.free(b)
        seq.block_table = []

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self._release(seq)
        self.stats.recomputed_tokens += seq.num_computed
        seq.num_computed = 0
        seq.preemptions += 1
        self.stats.preemptions += 1
        self.waiting.appendleft(seq)

    def _schedule(self) -> list[tuple[Sequence, int]]:
        cfg = self.cfg
        out: list[tuple[Sequence, int]] = []
        n_decode = sum(1 for s in self.running if s.num_tokens - s.num_computed == 1)
        budget = max(cfg.max_batched_tokens - n_decode, 0)
        preempted = False
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            remaining = seq.num_tokens - seq.num_computed
            n = 1 if remaining == 1 else min(remaining, cfg.chunk_size, budget)
            if n == 0:
                i += 1
                continue
            while not self._ensure_blocks(seq, seq.num_computed + n):
                victim = self.running[-1]  # newest first
                self._preempt(victim)
                preempted = True
                if victim is seq:
                    break
            if seq not in self.running:
                break
            out.append((seq, n))
            if remaining > 1:
                budget -= n
            i += 1
        if preempted:
            return out
        while self.waiting and budget > 0 and len(self.running) < cfg.max_num_seqs:
            seq = self.waiting[0]
            n = min(seq.num_tokens, cfg.chunk_size, budget)
            # leave one block per running sequence so decodes don't immediately preempt
            if cdiv(n, cfg.block_size) + len(self.running) > self.alloc.num_free:
                break
            self._ensure_blocks(seq, n)
            self.waiting.popleft()
            self.running.append(seq)
            out.append((seq, n))
            budget -= n
        return out

    # ----------------------------------------------------------------- forward

    def _context(self, layer: int, tables: list[list[int]], lengths: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather each sequence's first `length` positions from its pages into
        [N, S, H, Dh], S = the longest length rounded up to whole pages."""
        bs = self.cfg.block_size
        width = max(cdiv(n, bs) for n in lengths)
        idx = torch.tensor([t[: cdiv(n, bs)] + [0] * (width - cdiv(n, bs)) for t, n in zip(tables, lengths)])
        N = idx.shape[0]
        H, Dh = self.k.shape[-2:]
        k = self.k[layer][idx].view(N, width * bs, H, Dh)
        v = self.v[layer][idx].view(N, width * bs, H, Dh)
        return k, v

    @torch.no_grad()
    def _forward(self, batch: list[tuple[Sequence, int]]) -> tuple[torch.Tensor, list[Sequence]]:
        bs = self.cfg.block_size
        m = self.model
        H, Dh = m.cfg.n_head, m.cfg.head_dim
        tok, pos, slot, row_seq = [], [], [], []
        logit_rows, sampled = [], []
        for j, (seq, n) in enumerate(batch):
            p0 = seq.num_computed
            for p in range(p0, p0 + n):
                tok.append(seq.tokens[p])
                pos.append(p)
                slot.append(seq.block_table[p // bs] * bs + p % bs)
                row_seq.append(j)
            if p0 + n == seq.num_tokens:
                logit_rows.append(len(tok) - 1)
                sampled.append(seq)
        T = len(tok)
        tok_t, pos_t, slot_t, rs_t = map(torch.tensor, (tok, pos, slot, row_seq))
        tables = [s.block_table for s, _ in batch]
        ctx_lens = [s.num_computed + n for s, n in batch]
        x = m.wte(tok_t)
        for li, blk in enumerate(m.blocks):
            q, k, v = linear(blk.ln1(x), blk.qkv.weight, self.ops).view(T, 3, H, Dh).unbind(1)
            q, k = m.rotary(q, pos_t), m.rotary(k, pos_t)
            self.k[li].view(-1, H, Dh).index_copy_(0, slot_t, k)
            self.v[li].view(-1, H, Dh).index_copy_(0, slot_t, v.contiguous())
            if self.ops.attention == "invariant":
                kc, vc = self._context(li, tables, ctx_lens)
                att = tile_attention(q, pad_to_tiles(kc), pad_to_tiles(vc), rs_t, pos_t)
            else:
                att = self._default_attention(li, batch, q, k, v.contiguous())
            x = x + linear(att.reshape(T, -1), blk.proj.weight, self.ops)
            x = x + blk.mlp(blk.ln2(x), self.ops)
        logits = m.lm_head(x[torch.tensor(logit_rows, dtype=torch.long)], self.ops)
        return logits, sampled

    def _default_attention(self, li, batch, q, k, v) -> torch.Tensor:
        """fanout's attention: batched, padded decode; per-chunk prefill."""
        att = torch.empty_like(q)
        offsets, o = [], 0
        for seq, n in batch:
            offsets.append(o)
            o += n
        dec = [j for j, (s, n) in enumerate(batch) if n == 1]
        if dec:
            lens = [batch[j][0].num_computed + 1 for j in dec]
            kc, vc = self._context(li, [batch[j][0].block_table for j in dec], lens)
            S = kc.shape[1]
            mask = (torch.arange(S) < torch.tensor(lens).unsqueeze(-1)).view(len(dec), 1, 1, S)
            rows = torch.tensor([offsets[j] for j in dec])
            out = F.scaled_dot_product_attention(
                q[rows].unsqueeze(2), kc.transpose(1, 2), vc.transpose(1, 2), attn_mask=mask
            )
            att[rows] = out.squeeze(2)
        for j, (seq, n) in enumerate(batch):
            if n == 1:
                continue
            lo, p0 = offsets[j], seq.num_computed
            qh = q[lo : lo + n].transpose(0, 1).unsqueeze(0)
            if p0 == 0:
                out = F.scaled_dot_product_attention(
                    qh, k[lo : lo + n].transpose(0, 1).unsqueeze(0), v[lo : lo + n].transpose(0, 1).unsqueeze(0),
                    is_causal=True,
                )
            else:
                kc, vc = self._context(li, [seq.block_table], [p0 + n])
                S = kc.shape[1]
                mask = torch.arange(S).unsqueeze(0) <= (p0 + torch.arange(n)).unsqueeze(1)
                out = F.scaled_dot_product_attention(
                    qh, kc.transpose(1, 2), vc.transpose(1, 2), attn_mask=mask.view(1, 1, n, S)
                )
            att[lo : lo + n] = out.squeeze(0).transpose(0, 1)
        return att

    # -------------------------------------------------------------------- step

    def step(self) -> None:
        batch = self._schedule()
        if not batch:
            if self.waiting and not self.running:
                raise RuntimeError("a waiting sequence can never be admitted (KV pool too small)")
            return
        st = self.stats
        st.steps += 1
        nd = sum(1 for _, n in batch if n == 1)
        st.max_decode_batch = max(st.max_decode_batch, nd)
        st.decode_batch_hist[nd] = st.decode_batch_hist.get(nd, 0) + 1
        logits, rows = self._forward(batch)
        for seq, n in batch:
            seq.num_computed += n
            st.tokens_computed += n
        if not rows:
            return
        toks = sample(logits, [s.req.temperature for s in rows], [s.generator for s in rows])
        logp = torch.log_softmax(logits, dim=-1)
        for r, (seq, tok) in enumerate(zip(rows, toks)):
            seq.tokens.append(tok)
            seq.logprobs.append(logp[r, tok].item())
            if self.cfg.record_logits:
                seq.logits.append(logits[r].clone())
            st.generated_tokens += 1
            if seq.done:
                self.running.remove(seq)
                self._release(seq)
                self.finished[seq.req.request_id] = seq

    def run(self, requests: list[Request]) -> dict[int, Sequence]:
        t0 = time.perf_counter()
        for r in requests:
            self.add(r)
        while self.waiting or self.running:
            self.step()
        self.stats.wall_seconds = time.perf_counter() - t0
        return self.finished
