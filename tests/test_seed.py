import random

import numpy as np
import torch

from rlcore.seed import set_global_seeds


def test_reseeding_repeats_global_cpu_rng_draws():
    set_global_seeds(42)
    python_draw = random.random()
    numpy_draw = np.random.random(4)
    torch_draw = torch.rand(4, device="cpu")

    set_global_seeds(42)

    assert random.random() == python_draw
    np.testing.assert_array_equal(np.random.random(4), numpy_draw)
    torch.testing.assert_close(torch.rand(4, device="cpu"), torch_draw, rtol=0, atol=0)
