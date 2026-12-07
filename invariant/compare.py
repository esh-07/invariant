"""Comparing two runs of the same requests: logit differences, divergence, and
the exact probability that a sampled token flips."""

from __future__ import annotations

import torch

from invariant.sampler import sample


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def flip_probability(a: torch.Tensor, b: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Per row, the probability that inverse-CDF sampling with one shared uniform
    picks different tokens from logits `a` and from logits `b` ([n, V] each).

    Token v is picked when u falls in [F(v-1), F(v)). The picks differ with
    probability sum_v (|a_v| - |a_v n b_v|), where a_v and b_v are those intervals
    under the two CDFs. Summing the per-token deficits (rather than computing
    1 - total overlap) makes identical logits give exactly 0 and keeps the
    result accurate to ~1e-15 when it is ~1e-6. Computed in float64, the same
    way `sampler.sample` builds its CDF.
    """
    fa = torch.softmax(a.double() / temperature, -1).cumsum(-1)
    fb = torch.softmax(b.double() / temperature, -1).cumsum(-1)
    fa, fb = fa / fa[:, -1:], fb / fb[:, -1:]
    zero = torch.zeros(fa.shape[0], 1, dtype=torch.float64)
    fa0, fb0 = torch.cat([zero, fa[:, :-1]], 1), torch.cat([zero, fb[:, :-1]], 1)
    overlap = (torch.minimum(fa, fb) - torch.maximum(fa0, fb0)).clamp_min(0)
    return ((fa - fa0) - overlap).clamp_min(0).sum(-1)


def resample(logits: torch.Tensor, seed: int, temperature: float = 1.0) -> list[int]:
    """The tokens the engine's sampler would draw from these per-position logits,
    replaying the sequence's own RNG stream (one uniform per token)."""
    g = torch.Generator().manual_seed(seed)
    return [sample(logits[t : t + 1], [temperature], [g])[0] for t in range(logits.shape[0])]


def compare_sequences(ref: dict, other: dict, rids: list[int]) -> dict:
    """Free-running comparison. Logits are compared at every generated position
    whose context is still identical in both runs (up to and including the
    first position where the sampled tokens differ)."""
    n_pos = n_diff = n_div = 0
    max_abs = 0.0
    flip_mass = 0.0
    first_div = []
    for rid in rids:
        a, b = ref[rid], other[rid]
        ga, gb = a.tokens[a.prompt_len :], b.tokens[b.prompt_len :]
        n = len(ga)
        for t in range(len(ga)):
            if ga[t] != gb[t]:
                n = t + 1
                n_div += 1
                first_div.append(t)
                break
        la, lb = torch.stack(a.logits[:n]), torch.stack(b.logits[:n])
        row_same = (la.view(torch.int32) == lb.view(torch.int32)).all(-1)
        n_pos += n
        n_diff += int((~row_same).sum())
        max_abs = max(max_abs, (la - lb).abs().max().item())
        flip_mass += flip_probability(la, lb, a.req.temperature).sum().item()
    return {
        "sequences": len(rids),
        "positions": n_pos,
        "positions_differing": n_diff,
        "max_abs_logit_diff": max_abs,
        "diverged": n_div,
        "first_divergence": first_div,
        "expected_flips": flip_mass,
        "expected_flips_per_M": 1e6 * flip_mass / max(n_pos, 1),
    }


def compare_forced(ref: dict, logits: dict, rids: list[int]) -> dict:
    """Teacher-forced comparison: `logits[rid]` was computed on ref's own tokens
    (e.g. by the trainer), so every position is comparable. A sequence counts
    as diverged if replaying its RNG on these logits draws a different token
    anywhere."""
    n_pos = n_diff = n_div = 0
    max_abs = 0.0
    flip_mass = 0.0
    first_div = []
    for rid in rids:
        a = ref[rid]
        la, lb = torch.stack(a.logits), logits[rid]
        row_same = (la.view(torch.int32) == lb.view(torch.int32)).all(-1)
        n_pos += la.shape[0]
        n_diff += int((~row_same).sum())
        max_abs = max(max_abs, (la - lb).abs().max().item())
        flip_mass += flip_probability(la, lb, a.req.temperature).sum().item()
        if not bool(row_same.all()):
            redrawn = resample(lb, a.req.seed, a.req.temperature)
            gen = a.tokens[a.prompt_len :]
            bad = [t for t in range(len(gen)) if redrawn[t] != gen[t]]
            if bad:
                n_div += 1
                first_div.append(bad[0])
    return {
        "sequences": len(rids),
        "positions": n_pos,
        "positions_differing": n_diff,
        "max_abs_logit_diff": max_abs,
        "diverged": n_div,
        "first_divergence": first_div,
        "expected_flips": flip_mass,
        "expected_flips_per_M": 1e6 * flip_mass / max(n_pos, 1),
    }
