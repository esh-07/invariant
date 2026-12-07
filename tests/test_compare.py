"""The exact flip probability used to turn 'no flips observed' into a rate."""

import torch

from invariant.compare import flip_probability, resample
from invariant.engine import Engine, EngineConfig
from invariant.ops import DEFAULT

from conftest import make_requests


def test_identical_logits_never_flip():
    x = torch.randn(50, 257, generator=torch.Generator().manual_seed(0)) * 3
    assert torch.equal(flip_probability(x, x.clone()), torch.zeros(50, dtype=torch.float64))


def test_matches_a_fine_grid_of_uniforms():
    """With V=5, count the fraction of a fine grid of u where inverse-CDF
    sampling picks different tokens from the two logit vectors."""
    g = torch.Generator().manual_seed(1)
    a = torch.randn(3, 5, generator=g)
    b = a + 0.05 * torch.randn(3, 5, generator=g)
    p = flip_probability(a, b)
    u = (torch.arange(200_000, dtype=torch.float64) + 0.5) / 200_000
    for i in range(3):
        fa = torch.softmax(a[i].double(), -1).cumsum(-1)
        fb = torch.softmax(b[i].double(), -1).cumsum(-1)
        ta = torch.searchsorted(fa / fa[-1], u, right=True)
        tb = torch.searchsorted(fb / fb[-1], u, right=True)
        assert abs((ta != tb).double().mean().item() - p[i].item()) < 2e-5


def test_small_perturbation_scales_linearly():
    g = torch.Generator().manual_seed(2)
    a = torch.randn(200, 257, generator=g) * 2
    d = torch.randn(200, 257, generator=g)
    p1 = flip_probability(a, a + 1e-6 * d).sum().item()
    p2 = flip_probability(a, a + 2e-6 * d).sum().item()
    assert p1 > 0 and abs(p2 / p1 - 2) < 0.05


def test_resample_replays_the_engine_rng(model):
    """compare_forced decides whether a trainer row diverged by replaying the
    sequence's RNG on the trainer's logits, so `resample` on the engine's own
    logits has to give back exactly the tokens the engine drew: batched
    sampling, mixed temperatures, chunked prefill and preemption included."""
    reqs = make_requests(seed=5, n=16, max_prompt=40, max_new=20)
    eng = Engine(model, DEFAULT, EngineConfig(record_logits=True, max_num_seqs=8, chunk_size=7,
                                              max_batched_tokens=32, num_blocks=10))
    fin = eng.run(reqs)
    assert eng.stats.max_decode_batch > 1 and eng.stats.preemptions > 0
    assert {r.temperature for r in reqs} == {0.0, 1.0}
    for s in fin.values():
        assert resample(torch.stack(s.logits), s.req.seed, s.req.temperature) == s.tokens[s.prompt_len :]
