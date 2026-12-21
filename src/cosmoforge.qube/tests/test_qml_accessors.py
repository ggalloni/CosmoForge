"""QML accessors on Fisher (ADR-0022).

Three checks, each path-independent in what it asserts:

- the accessors reproduce the Fisher matrix, ``2 tr(E_b K E_b' K) = F``;
- they reproduce Spectra's bandpowers, ``½ zᵀ P_b z`` with ``z`` from
  ``to_analysis_space``, with and without a pixel filter;
- the ADR's bias and sandwich-covariance recipe matches a Monte Carlo with an
  injected pattern and an injected random systematic.
"""

from __future__ import annotations

import os

import healpy as hp
import numpy as np
import pytest

from cosmocore import MapSet
from cosmocore.filters import harmonic_deprojection
from qube import Fisher, Spectra

PATHS = {
    "traditional": False,
    "harmonic": {"method": "harmonic"},
    "pixel-direct": {"method": "pixel"},
    "pixel-compressed": {"method": "pixel", "mode_fraction": 0.9},
}


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(a).max(), np.abs(b).max(), 1e-300))


def _mask(local_path, name, ncomponents):
    path = os.path.join(local_path, "tests", "data", "nside4", name, "mask.fits")
    m = np.asarray(hp.read_map(path), float)
    return np.repeat(m[:, None], ncomponents, axis=1)


def _kernels(fisher):
    """Every (E_b) in Fisher-axis order."""
    nbins = fisher.bins.nbins
    return [
        fisher.get_qml_kernel(label, b)
        for label in fisher.get_bandpower_slices()
        for b in range(nbins)
    ]


@pytest.fixture
def config(request, config_resolver):
    path = config_resolver(f"tests/data/nside4/{request.param}/config.yaml")
    yield path
    os.unlink(path)


@pytest.mark.parametrize("config", ["T", "TQU"], indirect=True)
@pytest.mark.parametrize("path", list(PATHS))
def test_kernels_reproduce_the_fisher_matrix(config, path):
    fisher = Fisher(config, basis=PATHS[path])
    fisher.run()
    K = fisher.get_model_covariance()
    EK = [E @ K for E in _kernels(fisher)]
    F = np.array([[2.0 * np.sum(a * b.T) for b in EK] for a in EK])
    assert _rel(F, fisher.get_fisher_matrix()) < 1e-8


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("path", list(PATHS))
def test_analysis_space_reproduces_spectra(local_path, config_resolver, path, filtered):
    config = config_resolver("tests/data/nside4/T/config.yaml")
    mask = _mask(local_path, "T", 1)
    pixel_filter = (
        harmonic_deprojection(mask=mask, spins=[0], ells=[2, 3], slot="T")
        if filtered
        else None
    )
    fisher = Fisher(config, basis=PATHS[path], mask=mask, pixel_filter=pixel_filter)
    fisher.run()
    rng = np.random.default_rng(1)
    n = fisher.collection.total_active_pixels
    maps = rng.standard_normal((n, fisher.params.nsims)) * 30.0
    spectra = Spectra(config, fisher=fisher, maps1=maps)
    spectra.run()
    os.unlink(config)

    raw = spectra.qml_results + spectra.qml_noise_bias  # remove_nb is on
    z = [fisher.to_analysis_space(maps[:, i]) for i in range(maps.shape[1])]
    ours = np.array([[zi @ E @ zi for E in _kernels(fisher)] for zi in z])
    assert _rel(ours, raw) < 1e-8


def test_matrix_and_vector_mapping_agree(config_resolver):
    """``Q X Qᵀ`` for ``X = t tᵀ`` is the outer product of ``Q t``."""
    config = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config, basis={"method": "harmonic"})
    fisher.run()
    os.unlink(config)
    t = np.random.default_rng(2).standard_normal(fisher.collection.total_active_pixels)
    tq = fisher.to_analysis_space(t)
    assert _rel(fisher.to_analysis_space(np.outer(t, t)), np.outer(tq, tq)) < 1e-10


def test_errors(config_resolver):
    config = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config, basis=False)
    with pytest.raises(RuntimeError, match="before this call"):
        fisher.get_model_covariance()
    fisher.run()
    os.unlink(config)
    with pytest.raises(KeyError, match="Unknown spectrum label"):
        fisher.get_derivative("EE", 0)
    with pytest.raises(IndexError):
        fisher.get_derivative("TT", fisher.bins.nbins)
    with pytest.raises(ValueError, match="active pixels"):
        fisher.to_analysis_space(np.zeros(3))


def test_m_block_compression_is_refused(config_resolver):
    config = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config, basis={"method": "harmonic", "compress": True})
    fisher.run()
    os.unlink(config)
    with pytest.raises(NotImplementedError, match="m-block"):
        fisher.get_model_covariance()


def test_cross_map_sets_weight_with_their_own_covariance(config_resolver, tmp_path):
    import yaml

    path = config_resolver("tests/data/nside4/T/config.yaml")
    plain = Fisher(path, basis=False)
    plain.run()
    N = plain.reduced_noise_cov1
    with open(path) as f:
        body = yaml.safe_load(f)
    os.unlink(path)
    body["do_cross"] = True
    cross_cfg = tmp_path / "config.yaml"
    cross_cfg.write_text(yaml.dump(body))
    fisher = Fisher(str(cross_cfg), noise_cov1=N, noise_cov2=4.0 * N)
    fisher.run()
    K1 = fisher.get_model_covariance(MapSet.ONE)
    K2 = fisher.get_model_covariance(MapSet.TWO)
    assert _rel(K1, K2) > 1e-3
    t = np.ones(fisher.collection.total_active_pixels)
    np.testing.assert_allclose(fisher.to_analysis_space(t, MapSet.ONE), K1 @ t)
    np.testing.assert_allclose(fisher.to_analysis_space(t, MapSet.TWO), K2 @ t)


def test_bias_and_sandwich_recipe_match_monte_carlo(config_resolver):
    """The ADR-0022 recipe against 20000 simulations with a systematic."""
    config = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config, basis=False)
    fisher.run()
    os.unlink(config)
    K = fisher.get_model_covariance()
    E = _kernels(fisher)
    n = K.shape[0]
    C = np.linalg.inv(K)
    rng = np.random.default_rng(3)

    # A fixed pattern and a rank-3 random systematic, both at the noise level.
    scale = np.sqrt(np.median(np.diag(C)))
    t = 0.5 * scale * rng.standard_normal(n)
    U = 0.5 * scale * rng.standard_normal((n, 3))
    dC = U @ U.T

    # Recipe, in analysis coordinates (traditional: Q = C⁻¹).
    tq = fisher.to_analysis_space(t)
    dK = fisher.to_analysis_space(dC)
    Kv = K + dK
    y_model = np.array([np.sum(Eb * K) for Eb in E])
    bias_y = np.array([tq @ Eb @ tq + np.sum(Eb * dK) for Eb in E])
    EKv = [Eb @ Kv for Eb in E]
    Et = [Eb @ tq for Eb in E]
    G = np.array(
        [
            [2.0 * np.sum(a * b.T) + 4.0 * Et[i] @ Kv @ Et[j] for j, b in enumerate(EKv)]
            for i, a in enumerate(EKv)
        ]
    )

    # Monte Carlo.
    nsims = 20000
    d = (
        np.linalg.cholesky(C) @ rng.standard_normal((n, nsims))
        + U @ rng.standard_normal((3, nsims))
        + t[:, None]
    )
    z = K @ d
    y = np.array([np.einsum("is,ij,js->s", z, Eb, z) for Eb in E])

    err_mean = y.std(axis=1) / np.sqrt(nsims)
    assert np.all(np.abs(y.mean(axis=1) - (y_model + bias_y)) < 5 * err_mean)
    # The systematic is visible: without it the mean would be off.
    assert np.max(np.abs(bias_y) / err_mean) > 20

    mc_cov = np.cov(y)
    assert np.max(np.abs(np.diag(mc_cov) / np.diag(G) - 1)) < 0.08
    # Sandwich vs the believed F: the analysis under-reports its variance.
    assert np.all(np.diag(G) > np.diag(fisher.get_fisher_matrix()))
