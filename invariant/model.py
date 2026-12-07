"""A small byte-level GPT with rotary position embeddings.

Adapted from my fanout repo. The difference is that every matmul and every
attention goes through `invariant.ops`, so the same weights can be run with
default or batch-invariant kernels. `GPT.forward` is the trainer's path: a
full causal forward over a padded batch with no KV cache.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from invariant.ops import DEFAULT, Ops, causal_attention_dense, linear

EOS = 256
VOCAB_SIZE = 257  # 256 byte values + EOS


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    max_position: int = 1024
    rope_base: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class Rotary(nn.Module):
    """Precomputed RoPE tables (half-split / GPT-NeoX layout). Elementwise and
    indexed by absolute position, so it is exact per row by construction."""

    def __init__(self, head_dim: int, max_position: int, base: float):
        super().__init__()
        inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angles = torch.outer(torch.arange(max_position, dtype=torch.float64), inv_freq)
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [..., H, Dh]; positions: x.shape[:-2]."""
        cos = self.cos[positions].unsqueeze(-2).to(x.dtype)
        sin = self.sin[positions].unsqueeze(-2).to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.fc_out = nn.Linear(4 * d, d, bias=False)

    def mlp(self, x: torch.Tensor, ops: Ops) -> torch.Tensor:
        return linear(F.gelu(linear(x, self.fc.weight, ops)), self.fc_out.weight, ops)


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.rotary = Rotary(cfg.head_dim, cfg.max_position, cfg.rope_base)
        self.apply(self._init)
        for blk in self.blocks:
            nn.init.normal_(blk.proj.weight, std=0.02 / (2 * cfg.n_layer) ** 0.5)
            nn.init.normal_(blk.fc_out.weight, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def lm_head(self, h: torch.Tensor, ops: Ops) -> torch.Tensor:
        return linear(self.ln_f(h), self.wte.weight, ops)  # tied embeddings

    def forward(self, idx: torch.Tensor, ops: Ops = DEFAULT) -> torch.Tensor:
        """Full causal forward with no cache. idx: [B, T] -> logits [B, T, V].

        Right padding is harmless: position t only ever reads positions <= t.
        """
        B, T = idx.shape
        H, Dh = self.cfg.n_head, self.cfg.head_dim
        pos = torch.arange(T)
        x = self.wte(idx)
        for blk in self.blocks:
            q, k, v = linear(blk.ln1(x), blk.qkv.weight, ops).view(B, T, 3, H, Dh).unbind(2)
            q, k = self.rotary(q, pos.view(1, T)), self.rotary(k, pos.view(1, T))
            att = causal_attention_dense(q, k, v.contiguous(), ops)
            x = x + linear(att.reshape(B, T, -1), blk.proj.weight, ops)
            x = x + blk.mlp(blk.ln2(x), ops)
        return self.lm_head(x, ops)


def load_model(path: str | None, dtype: torch.dtype = torch.float32, seed: int = 0) -> GPT:
    """Load a checkpoint written by scripts/train.py, or a seeded random init."""
    if path is None:
        torch.manual_seed(seed)
        return GPT().to(dtype).eval()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    return model.to(dtype).eval()
