import numpy as np
import pytest

from geoval.transfer import transfer_range


@pytest.mark.parametrize("sd_region", [0.0, 0.5, 2.0])
def test_covers_new_block_in_new_region(sd_region):
    rng, hit = np.random.default_rng(5), []
    for _ in range(3000):
        n = rng.integers(3, 12, 12)
        g = np.repeat(np.arange(12), n)
        y = 0.4 + rng.normal(0, sd_region, 12)[g] + rng.normal(0, 0.5, g.size)
        r = transfer_range(y, g)
        hit.append(abs(0.4 + rng.normal(0, sd_region) + rng.normal(0, 0.5) - r["center"]) <= r["half_width"])
    assert 0.93 <= np.mean(hit) <= 0.98
