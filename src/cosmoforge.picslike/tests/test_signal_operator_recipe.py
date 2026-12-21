"""``A(β)`` on the signal: one run per β plus the Jacobian (ADR-0023)."""

import numpy as np
import pytest
import yaml
from test_almslike import _setup

from picslike import PICSLike


@pytest.mark.parametrize("basis", [False, "harmonic", "pixel"])
def test_likelihood_over_beta_matches_dense(config_resolver, basis):
    with open(config_resolver("tests/data/nside4/TQU/fast_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    ref = _setup(PICSLike, dict(cfg), basis=False)
    N, d = ref.noise_cov1.copy(), ref.maps1.copy()
    point = next(iter(ref.parameter_grid.grid_points))
    S = np.array(ref.compute_signal_matrix(point))
    pattern = np.random.default_rng(23).standard_normal(len(N))

    for beta in (0.0, 0.03, 0.06):
        gain = 1 + beta * pattern
        C = N + S * np.outer(gain, gain)
        dense = -0.5 * (
            np.sum(d * np.linalg.solve(C, d), axis=0) + np.linalg.slogdet(C)[1]
        )
        run = _setup(
            PICSLike,
            dict(cfg),
            basis=basis,
            noise_cov1=N / np.outer(gain, gain),
            maps1=d / gain[:, None],
        )
        _, lnl = run._compute_likelihood_point(point)
        jacobian = np.sum(np.log(np.abs(gain)))
        np.testing.assert_allclose(lnl - jacobian, dense, rtol=1e-8, atol=1e-5)
        # The Jacobian is well above the tolerance, so dropping it would fail.
        assert beta == 0 or abs(jacobian) > 1e-2
