"""Bitwise invariance of the engine's logits, and agreement with the trainer."""

import pytest
import torch

from invariant.engine import Engine, EngineConfig, Request
from invariant.ops import DEFAULT, INVARIANT

from conftest import bitwise_equal, fresh, make_requests

TARGETS = make_requests(seed=1, n=4, max_prompt=40, max_new=12)
FILLERS = make_requests(seed=2, n=40, max_prompt=70, max_new=20, first_id=100)


def run(model, ops, reqs, **cfg):
    eng = Engine(model, ops, EngineConfig(record_logits=True, **cfg))
    return eng.run(fresh(reqs)), eng.stats


def logits_of(fin, rid):
    return torch.stack(fin[rid].logits)


@pytest.fixture(scope="module")
def baseline(model):
    """Each target alone, whole prompt in one chunk, 16-slot pages."""
    out = {}
    for r in TARGETS:
        fin, _ = run(model, INVARIANT, [r])
        out[r.request_id] = fin[r.request_id]
    return out


def assert_same_as_baseline(fin, baseline):
    for rid, ref in baseline.items():
        assert fin[rid].tokens == ref.tokens
        assert bitwise_equal(logits_of(fin, rid), torch.stack(ref.logits)), rid
        assert fin[rid].logprobs == ref.logprobs


@pytest.mark.parametrize("n_fill", [1, 7, 40])
def test_invariant_across_batch_composition(model, baseline, n_fill):
    fin, st = run(model, INVARIANT, TARGETS + FILLERS[:n_fill])
    assert st.max_decode_batch > 1
    assert_same_as_baseline(fin, baseline)


@pytest.mark.parametrize("chunk", [1, 3, 16, 29])
def test_invariant_across_chunk_sizes(model, baseline, chunk):
    fin, _ = run(model, INVARIANT, TARGETS + FILLERS[:5], chunk_size=chunk, max_batched_tokens=48)
    assert_same_as_baseline(fin, baseline)


@pytest.mark.parametrize("page", [1, 4, 16, 48])
def test_invariant_across_page_sizes(model, baseline, page):
    fin, _ = run(model, INVARIANT, TARGETS + FILLERS[:5], block_size=page, num_blocks=8192 // page)
    assert_same_as_baseline(fin, baseline)


def test_invariant_under_preemption(model, baseline):
    fin, st = run(model, INVARIANT, TARGETS + FILLERS[:12], num_blocks=12, chunk_size=8)
    assert st.preemptions > 0 and st.recomputed_tokens > 0
    assert_same_as_baseline(fin, baseline)


def test_trainer_forward_equals_sampler_bitwise(model):
    """The trainer's padded full-sequence forward reproduces the sampler's logits
    and logprobs exactly, so the importance ratio is exactly 1."""
    fin, _ = run(model, INVARIANT, TARGETS + FILLERS[:20], chunk_size=7)
    seqs = sorted(fin.values(), key=lambda s: -s.num_tokens)
    T = max(s.num_tokens for s in seqs) - 1
    idx = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        idx[i, : s.num_tokens - 1] = torch.tensor(s.tokens[:-1])
    with torch.no_grad():
        logits = model(idx, INVARIANT)
    logp = torch.log_softmax(logits, -1)
    for i, s in enumerate(seqs):
        rows = slice(s.prompt_len - 1, s.num_tokens - 1)
        assert bitwise_equal(logits[i, rows], torch.stack(s.logits))
        target = torch.tensor(s.tokens[s.prompt_len :])
        assert logp[i, rows].gather(-1, target[:, None]).squeeze(-1).tolist() == s.logprobs


def test_trainer_forward_with_grad_is_the_same_function(model):
    s = TARGETS[0]
    idx = torch.tensor([s.prompt + [1, 2, 3]])
    with torch.no_grad():
        a = model(idx, INVARIANT)
    b = model(idx, INVARIANT)
    assert bitwise_equal(a, b.detach())
    b[0, -1].logsumexp(-1).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("ops", [DEFAULT, INVARIANT], ids=["default", "invariant"])
def test_close_to_float64_reference(model, ops):
    fin, _ = run(model, ops, TARGETS + FILLERS[:10], chunk_size=5)
    m64 = model.double()
    try:
        for rid in [r.request_id for r in TARGETS]:
            s = fin[rid]
            with torch.no_grad():
                ref = m64(torch.tensor([s.tokens[:-1]]))[0, s.prompt_len - 1 :]
            torch.testing.assert_close(logits_of(fin, rid).double(), ref, atol=2e-5, rtol=1e-4)
    finally:
        model.float()


@pytest.mark.parametrize("ops", [DEFAULT, INVARIANT], ids=["default", "invariant"])
def test_deterministic_given_seeds(model, ops):
    a, _ = run(model, ops, TARGETS + FILLERS[:10])
    b, _ = run(model, ops, TARGETS + FILLERS[:10])
    for rid in a:
        assert a[rid].tokens == b[rid].tokens
        assert bitwise_equal(logits_of(a, rid), logits_of(b, rid))


def test_default_engine_is_not_invariant_here(model, baseline):
    """Not a requirement, a check that the experiment has something to fix: with
    default ops the same request's logits move when its batch changes."""
    alone = run(model, DEFAULT, [TARGETS[0]])[0][TARGETS[0].request_id]
    mixed, _ = run(model, DEFAULT, TARGETS + FILLERS[:20], chunk_size=7)
    n = min(len(alone.logits), len(mixed[TARGETS[0].request_id].logits))
    a = torch.stack(alone.logits[:n])
    b = logits_of(mixed, TARGETS[0].request_id)[:n]
    if bitwise_equal(a, b):
        pytest.skip("default ops happened to be invariant for this case on this machine")
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_rejects_too_long():
    from invariant.model import GPT, ModelConfig

    m = GPT(ModelConfig(d_model=32, n_layer=1, n_head=2, max_position=16))
    with pytest.raises(ValueError):
        Engine(m).add(Request(0, [1] * 10, 10, seed=0))
