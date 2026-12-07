"""Temperature sampling with one RNG stream per sequence (from my fanout repo).

Each sampled token consumes exactly one uniform from its sequence's own
generator and all math is row-wise in float64, so given its logits a
sequence's token does not depend on what else is in the batch. Whether the
logits themselves depend on the batch is the question this repo is about.
"""

from __future__ import annotations

import torch


def sample(logits: torch.Tensor, temperatures: list[float], generators: list[torch.Generator]) -> list[int]:
    logits = logits.double()
    B, V = logits.shape
    out = [0] * B
    greedy = [i for i, t in enumerate(temperatures) if t == 0.0]
    stoch = [i for i, t in enumerate(temperatures) if t > 0.0]
    if greedy:
        for i, tok in zip(greedy, logits[greedy].argmax(-1).tolist()):
            out[i] = tok
    if stoch:
        temp = torch.tensor([temperatures[i] for i in stoch], dtype=torch.float64).unsqueeze(-1)
        cdf = torch.softmax(logits[stoch] / temp, dim=-1).cumsum(-1)
        u = torch.stack([torch.rand((), generator=generators[i], dtype=torch.float64) for i in stoch])
        pick = torch.searchsorted(cdf, (u * cdf[:, -1]).unsqueeze(-1), right=True).clamp_max(V - 1)
        for i, tok in zip(stoch, pick.squeeze(-1).tolist()):
            out[i] = tok
    return out
