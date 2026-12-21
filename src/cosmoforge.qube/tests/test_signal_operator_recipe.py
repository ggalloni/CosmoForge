"""Anisotropic operator on the signal through transformed inputs (ADR-0023).

``Fisher`` and ``Spectra`` run on ``A⁻¹ d`` and ``A⁻¹ N A⁻ᵀ`` must reproduce the
dense QML with ``A S Aᵀ`` in the covariance and ``A P_b Aᵀ`` as derivatives.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from cosmocore.signal_kernels import signal_matrix
from qube import Fisher, Spectra


def _operator(npix, rng):
    """Per-pixel gain, polarisation angle and T→Q/U leakage, on ``[T|Q|U]``."""
    gain = 1 + 0.05 * rng.standard_normal(npix)
    angle = 2 * np.radians(3.0) * rng.standard_normal(npix)
    leak_q, leak_u = 0.01 * rng.standard_normal((2, npix))
    c, s, zero = gain * np.cos(angle), gain * np.sin(angle), np.zeros(npix)
    return np.block(
        [
            [np.diag(gain), np.diag(zero), np.diag(zero)],
            [np.diag(leak_q), np.diag(c), np.diag(s)],
            [np.diag(leak_u), np.diag(-s), np.diag(c)],
        ]
    )


@pytest.mark.parametrize("basis", [False, "harmonic", "pixel"])
def test_transformed_inputs_match_the_dense_estimator(config_resolver, basis):
    config = config_resolver("tests/data/nside4/TQU/config.yaml")
    reference = Fisher(config, basis=False)
    reference.run()
    N = reference.reduced_noise_cov1
    S = signal_matrix(reference.collection, reference.lmax_signal)
    P = [
        reference.get_derivative(label, b)
        for label in reference.get_bandpower_slices()
        for b in range(reference.bins.nbins)
    ]
    rng = np.random.default_rng(23)
    A = _operator(len(N) // 3, rng)

    # Dense oracle, with A in the model and the data untouched.
    C = N + A @ S @ A.T
    maps = np.linalg.cholesky(C) @ rng.standard_normal((len(N), reference.params.nsims))
    C_inv = np.linalg.inv(C)
    dC = [A @ p @ A.T for p in P]
    CidC = [C_inv @ x for x in dC]
    F = 0.5 * np.array([[np.sum(a * b.T) for b in CidC] for a in CidC])
    z = C_inv @ maps
    noise = C_inv @ N @ C_inv
    y = np.array([0.5 * (np.sum(z * (x @ z), axis=0) - np.sum(noise * x)) for x in dC])

    A_inv = np.linalg.inv(A)
    N_t = A_inv @ N @ A_inv.T
    fisher = Fisher(config, basis=basis, noise_cov1=0.5 * (N_t + N_t.T))
    fisher.run()
    spectra = Spectra(config, fisher=fisher, maps1=A_inv @ maps)
    spectra.run()
    os.unlink(config)

    sigma = np.sqrt(np.diag(F))
    assert np.max(np.abs(fisher.fisher - F) / np.outer(sigma, sigma)) < 1e-9
    assert np.max(np.abs(spectra.qml_results.T - y) / sigma[:, None]) < 1e-9
    # A is not a no-op: the run without it has a visibly different Fisher.
    assert np.max(np.abs(reference.fisher - F) / np.outer(sigma, sigma)) > 1e-3
