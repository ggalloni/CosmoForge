"""``signal_operator=`` on the likelihoods (ADR-0023), on a cut sky."""

import healpy as hp
import numpy as np
import pytest
import yaml
from astropy.io import fits
from test_almslike import _load, _setup

from cosmocore import active_pixel_index
from picslike import ALMSLike, PICSLike

NPIX = hp.nside2npix(4)


@pytest.fixture
def cut_sky(config_resolver):
    """Config, mask, reduced noise and maps, and ``S`` on every pixel."""
    with open(config_resolver("tests/data/nside4/TQU/fast_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    full = _setup(PICSLike, dict(cfg), basis=False)
    point = next(iter(full.parameter_grid.grid_points))
    S = np.array(full.compute_signal_matrix(point))
    z = np.abs(hp.pix2vec(4, np.arange(NPIX))[2])
    mask = np.repeat((z > 0.3).astype(float)[:, None], 3, axis=1)
    active = active_pixel_index(mask)
    inputs = {
        "mask": mask,
        "noise_cov1": full.noise_cov1[np.ix_(active, active)],
        "maps1": full.maps1[active],
    }
    return cfg, inputs, S, active, point


@pytest.mark.parametrize("basis", [False, "harmonic", "pixel"])
def test_scan_over_beta_needs_no_jacobian(cut_sky, basis):
    cfg, inputs, S, active, point = cut_sky
    rng = np.random.default_rng(23)
    coupling = rng.standard_normal((3 * NPIX, 3 * NPIX))[active] / 24
    select = np.eye(3 * NPIX)[active]
    N, d = inputs["noise_cov1"], inputs["maps1"]
    for beta in (0.0, 0.05, 0.1):
        A = select + beta * coupling
        C = N + A @ S @ A.T
        dense = -0.5 * (
            np.sum(d * np.linalg.solve(C, d), axis=0) + np.linalg.slogdet(C)[1]
        )
        run = _setup(
            PICSLike,
            dict(cfg),
            basis=basis,
            signal_operator=A,
            **(inputs | {"noise_cov1": N.copy()}),
        )
        _, lnl = run._compute_likelihood_point(point)
        np.testing.assert_allclose(lnl, dense, rtol=1e-7, atol=1e-5)


def test_almslike_matches_picslike(cut_sky):
    cfg, inputs, _, active, point = cut_sky
    A = np.eye(3 * NPIX)[active]
    A = A + np.random.default_rng(3).standard_normal(A.shape) / 240
    lnl = [
        _setup(
            cls,
            cfg | {"lmax": 8},
            basis="harmonic",
            signal_operator=A,
            **(inputs | {"noise_cov1": inputs["noise_cov1"].copy()}),
        )._compute_likelihood_point(point)[1]
        for cls in (PICSLike, ALMSLike)
    ]
    np.testing.assert_allclose(lnl[0], lnl[1], rtol=1e-8)


def test_saved_data_already_contain_the_operator(cut_sky, tmp_path):
    cfg, inputs, _, active, point = cut_sky
    cfg |= {"lmax": 8}
    A = 1.1 * np.eye(len(active))
    run = _setup(ALMSLike, cfg, signal_operator=A, **inputs)
    run.save_data(tmp_path / "alm.fits")
    loaded = _load(cfg, tmp_path / "alm.fits")
    np.testing.assert_allclose(
        loaded._compute_likelihood_point(point),
        run._compute_likelihood_point(point),
        rtol=1e-12,
    )
    loaded.save_data(tmp_path / "again.fits")
    for name in ("alm.fits", "again.fits"):
        assert fits.getval(tmp_path / name, "SIGNALOP") is True
    with pytest.raises(ValueError, match="alm_data"):
        _load(cfg, tmp_path / "alm.fits", signal_operator=A)
