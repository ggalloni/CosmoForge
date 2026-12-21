"""``signal_operator=`` on Fisher and Spectra (ADR-0023), on a cut sky.

The oracle is dense algebra built from an unmasked run, which holds ``S`` and
``P_b`` on every pixel: ``C = N + A S Aᵀ`` and derivatives ``A P_b Aᵀ``, with
``A`` either square on the active pixels or reading the whole sky.
"""

from __future__ import annotations

import os

import healpy as hp
import numpy as np
import pytest
import yaml

from cosmocore import active_pixel_index
from cosmocore.basis import _problem_dimensions
from cosmocore.filters import Filter
from cosmocore.signal_kernels import signal_matrix
from cosmocore.signal_operator import signal_map
from qube import Fisher, Spectra

NPIX = hp.nside2npix(4)
PATHS = [False, "harmonic", "pixel"]


def _operator(rng):
    """Gain, angle and T→Q/U leakage per pixel, plus a coupling to all pixels."""
    gain = 1 + 0.05 * rng.standard_normal(NPIX)
    angle = 2 * np.radians(3.0) * rng.standard_normal(NPIX)
    leak_q, leak_u = 0.01 * rng.standard_normal((2, NPIX))
    c, s, zero = gain * np.cos(angle), gain * np.sin(angle), np.zeros(NPIX)
    pointwise = np.block(
        [
            [np.diag(gain), np.diag(zero), np.diag(zero)],
            [np.diag(leak_q), np.diag(c), np.diag(s)],
            [np.diag(leak_u), np.diag(-s), np.diag(c)],
        ]
    )
    spread = np.zeros_like(pointwise)
    for i in range(3):
        block = slice(i * NPIX, (i + 1) * NPIX)
        spread[block, block] = 0.01 * rng.standard_normal((NPIX, NPIX))
    return pointwise + spread


@pytest.fixture(scope="module")
def sky():
    """Everything the oracle needs, from one unmasked traditional run."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cwd = os.getcwd()
    os.chdir(here)
    try:
        with open("tests/data/nside4/TQU/config.yaml") as f:
            cfg = {k: v for k, v in yaml.safe_load(f).items() if not k.startswith("out")}
        cfg |= {"nsims": 3, "feedback": 0}
        for root in (here, os.path.join(here, "..", "..")):
            if os.path.exists(os.path.join(root, cfg["beam_file"])):
                cfg["beam_file"] = os.path.join(root, cfg["beam_file"])
                break
        full = Fisher(cfg, basis=False)
        full.run()
        z = np.abs(hp.pix2vec(4, np.arange(NPIX))[2])
        mask = np.repeat((z > 0.3).astype(float)[:, None], 3, axis=1)
        active = active_pixel_index(mask)
        yield {
            "cfg": cfg,
            "mask": mask,
            "active": active,
            "N": full.reduced_noise_cov1[np.ix_(active, active)],
            "S": signal_matrix(full.collection, full.lmax_signal),
            "P": [
                full.get_derivative(label, b)
                for label in full.get_bandpower_slices()
                for b in range(full.bins.nbins)
            ],
        }
    finally:
        os.chdir(cwd)


def _oracle(sky, G, N, maps):
    """Fisher and noise-debiased ``y_b`` for a signal ``G s`` and noise ``N``."""
    C_inv = np.linalg.inv(N + G @ sky["S"] @ G.T)
    dC = [G @ p @ G.T for p in sky["P"]]
    CidC = [C_inv @ x for x in dC]
    F = 0.5 * np.array([[np.sum(a * b.T) for b in CidC] for a in CidC])
    z = C_inv @ maps
    bias = C_inv @ N @ C_inv
    y = np.array([0.5 * (np.sum(z * (x @ z), axis=0) - np.sum(bias * x)) for x in dC])
    return F, y


def _errors(fisher, spectra, F, y):
    sigma = np.sqrt(np.diag(F))
    return (
        np.max(np.abs(fisher.fisher - F) / np.outer(sigma, sigma)),
        np.max(np.abs(spectra.qml_results.T - y) / sigma[:, None]),
    )


def _run(sky, basis, maps, **kwargs):
    inputs = {"mask": sky["mask"], "noise_cov1": sky["N"].copy()}
    fisher = Fisher(sky["cfg"], basis=basis, **(inputs | kwargs))
    fisher.run()
    spectra = Spectra(sky["cfg"], fisher=fisher, maps1=maps)
    spectra.run()
    return fisher, spectra


@pytest.fixture(scope="module")
def case(sky):
    rng = np.random.default_rng(23)
    wide = _operator(rng)[sky["active"]]
    full_to_active = np.eye(3 * NPIX)[sky["active"]]
    C = sky["N"] + wide @ sky["S"] @ wide.T
    maps = np.linalg.cholesky(C) @ rng.standard_normal((len(C), 3))
    # (operator to pass, the same operator as a full-sky matrix)
    square = wide[:, sky["active"]]
    return {"wide": (wide, wide), "square": (square, square @ full_to_active)}, maps


@pytest.mark.parametrize("shape", ["square", "wide"])
@pytest.mark.parametrize("basis", PATHS)
def test_matches_the_dense_estimator(sky, case, basis, shape):
    operators, maps = case
    A, G = operators[shape]
    F, y = _oracle(sky, G, sky["N"], maps)
    fisher, spectra = _run(sky, basis, maps, signal_operator=A)
    assert max(_errors(fisher, spectra, F, y)) < 1e-8
    # Dropping the operator, or for the wide one what it reads outside the mask,
    # gives a visibly different Fisher.
    select = np.eye(3 * NPIX)[sky["active"]]
    simpler = operators["square"][1] if shape == "wide" else select
    other, _ = _oracle(sky, simpler, sky["N"], maps)
    sigma = np.sqrt(np.diag(F))
    assert np.max(np.abs(other - F) / np.outer(sigma, sigma)) > 1e-3


@pytest.mark.parametrize("basis", PATHS)
def test_filter_acts_after_the_operator(sky, case, basis):
    operators, maps = case
    A, G = operators["wide"]
    n = len(maps)
    T = np.random.default_rng(5).standard_normal((n, 10))
    f = Filter.from_deprojection(T)
    N_f = f.W.T @ sky["N"] @ f.W
    F, y = _oracle(sky, f.W.T @ G, N_f, f.W.T @ maps)
    fisher, spectra = _run(sky, basis, maps, signal_operator=A, pixel_filter=f)
    assert max(_errors(fisher, spectra, F, y)) < 1e-8


def test_a_finer_source_grid_agrees_across_paths(sky, case):
    """nside 8 source pixels, read by averaging the four children."""
    maps = case[1]
    parents = hp.nest2ring(4, hp.ring2nest(8, np.arange(4 * NPIX)) // 4)
    average = np.zeros((NPIX, 4 * NPIX))
    average[parents, np.arange(4 * NPIX)] = 0.25
    A = np.kron(np.eye(3), average)[sky["active"]]
    kernels, _ = _run(sky, False, maps, signal_operator=A)
    harmonic, _ = _run(sky, "harmonic", maps, signal_operator=A)
    sigma = np.sqrt(np.diag(kernels.fisher))
    error = np.abs(harmonic.fisher - kernels.fisher) / np.outer(sigma, sigma)
    assert np.max(error) < 1e-8


def test_inverse_operator_recipe_is_the_same_run(sky, case):
    """``A⁻¹ d`` with ``A⁻¹ N A⁻ᵀ`` replaces a square, invertible operator."""
    operators, maps = case
    A = operators["square"][0]
    A_inv = np.linalg.inv(A)
    N_t = A_inv @ sky["N"] @ A_inv.T
    F, y = _oracle(sky, operators["square"][1], sky["N"], maps)
    fisher, spectra = _run(sky, "harmonic", A_inv @ maps, noise_cov1=0.5 * (N_t + N_t.T))
    assert max(_errors(fisher, spectra, F, y)) < 1e-8


def test_the_operator_is_copied(sky, case):
    """Reusing the caller's buffer after the Fisher does not change the spectra."""
    operators, maps = case
    A = operators["wide"][0].copy()
    F, y = _oracle(sky, A.copy(), sky["N"], maps)
    fisher = Fisher(
        sky["cfg"],
        basis=False,
        mask=sky["mask"],
        noise_cov1=sky["N"].copy(),
        signal_operator=A,
    )
    fisher.run()
    A *= 2
    spectra = Spectra(sky["cfg"], fisher=fisher, maps1=maps)
    spectra.run()
    assert max(_errors(fisher, spectra, F, y)) < 1e-8


def test_cost_model_counts_the_source_pixels():
    """``auto`` must not price pixel-direct on the rows of a wide operator."""
    A = np.ones((10, 48))
    theta = np.zeros(48)
    assert _problem_dimensions(theta, None, 8, 8, signal_map(A))[0] == 48


def test_refusals(sky, case):
    A = case[0]["wide"][0]
    n = len(A)

    def run(basis="harmonic", **kwargs):
        Fisher(
            sky["cfg"],
            basis=basis,
            mask=sky["mask"],
            noise_cov1=sky["N"].copy(),
            **kwargs,
        ).run()

    with pytest.raises(ValueError, match="rows"):
        run(signal_operator=A[:-1])
    with pytest.raises(ValueError, match="columns"):
        run(signal_operator=A[:, :-1])
    with pytest.raises(ValueError, match="infs or NaNs"):
        run(signal_operator=np.full((n, n), np.nan))
    with pytest.raises(NotImplementedError, match="harmonic"):
        run({"method": "pixel", "mode_fraction": 0.9}, signal_operator=A)
    with pytest.raises(NotImplementedError, match="m-block"):
        run({"method": "harmonic", "compress": True}, signal_operator=A)

    fisher = Fisher(
        sky["cfg"], basis="harmonic", mask=sky["mask"], noise_cov1=sky["N"].copy()
    )
    fisher.run()
    with pytest.raises(ValueError, match="conflicts"):
        Spectra(sky["cfg"], fisher=fisher, signal_operator=A)
