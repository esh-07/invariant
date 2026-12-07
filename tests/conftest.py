import random

import pytest
import torch

from invariant.engine import Request
from invariant.model import GPT, ModelConfig

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def model() -> GPT:
    torch.manual_seed(0)
    return GPT(ModelConfig(d_model=64, n_layer=2, n_head=4, max_position=256)).eval()


def make_requests(seed: int, n: int, max_prompt: int = 40, max_new: int = 12, first_id: int = 0) -> list[Request]:
    rng = random.Random(seed)
    return [
        Request(
            first_id + i,
            [rng.randrange(256) for _ in range(rng.randint(1, max_prompt))],
            max_tokens=rng.randint(1, max_new),
            seed=seed * 1000 + i,
            temperature=rng.choice([0.0, 1.0]),
        )
        for i in range(n)
    ]


def fresh(reqs: list[Request]) -> list[Request]:
    return [Request(r.request_id, list(r.prompt), r.max_tokens, r.seed, r.temperature) for r in reqs]


def bits(x: torch.Tensor) -> torch.Tensor:
    """The raw bit pattern, so -0.0 and 0.0 count as different."""
    return x.contiguous().view(torch.int32)


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(bits(a), bits(b))
