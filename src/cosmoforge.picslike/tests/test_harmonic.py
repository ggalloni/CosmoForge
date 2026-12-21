"""HarmonicLike reproduces PICSLike's harmonic-basis likelihood through â."""

import numpy as np
import pytest
import yaml

from picslike import HarmonicLike, PICSLike


def _setup(cls, cfg, **kwargs):
    pl = cls(params=cfg, **kwargs)
    pl.setup_parameter_grid()
    pl.setup_fields()
    pl.setup_geometry()
    pl.setup_covariance_matrices()
    pl.setup_cls(lmax=pl.lmax_signal)
    pl.setup_beams(lmax=pl.lmax_signal)
    pl.setup_computation_basis(**pl._basis_setup_kwargs())
    pl.setup_maps()
    return pl


@pytest.fixture
def tqu_cfg(config_resolver):
    with open(config_resolver("tests/data/nside4/TQU/fast_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    # lmax 10 keeps n_modes (351) below the 576 active pixels; the signal still
    # runs to lmax_signal = 16, so the S_fixed split is exercised too.
    cfg["lmax"] = 10
    return cfg


@pytest.mark.parametrize("do_cross", [False, True])
def test_matches_picslike_harmonic(tqu_cfg, do_cross):
    ref = _setup(PICSLike, tqu_cfg, basis="harmonic")
    alm = _setup(HarmonicLike, tqu_cfg)
    if do_cross:
        rng = np.random.default_rng(20261221)
        maps2 = ref.maps1 + 0.01 * rng.standard_normal(ref.maps1.shape)
        for pl in (ref, alm):
            pl.params.do_cross = True
            pl.maps2 = maps2
            pl._invalidate_data_cache()

    for point in ref.parameter_grid.grid_points:
        chi2_ref, lnl_ref = ref._compute_likelihood_point(point)
        chi2, lnl = alm._compute_likelihood_point(point)
        np.testing.assert_allclose(chi2, chi2_ref, rtol=1e-9)
        np.testing.assert_allclose(lnl, lnl_ref, rtol=1e-9)

    n_modes = alm.basis_manager._V_Ninv_VT.shape[0]
    assert alm.get_alm().shape == (n_modes, ref.params.nsims)
    np.testing.assert_allclose(
        alm.get_N_h() @ alm.basis_manager._V_Ninv_VT, np.eye(n_modes), atol=1e-8
    )


def test_refuses_more_modes_than_pixels(tqu_cfg):
    tqu_cfg["lmax"] = 16
    alm = _setup(HarmonicLike, tqu_cfg)
    with pytest.raises(ValueError, match="n_modes"):
        alm.get_alm()


def test_refuses_non_harmonic_basis(tqu_cfg):
    with pytest.raises(ValueError, match="harmonic"):
        HarmonicLike(params=tqu_cfg, basis="pixel")
    with pytest.raises(ValueError, match="harmonic"):
        HarmonicLike(tqu_cfg, "pixel")


def test_run_refuses_before_scanning(tqu_cfg):
    tqu_cfg["lmax"] = 16
    with pytest.raises(ValueError, match="n_modes"):
        HarmonicLike(tqu_cfg, "harmonic").run()


def test_run_end_to_end(tqu_cfg):
    alm = HarmonicLike(params=tqu_cfg)
    alm.run()
    assert np.all(np.isfinite(alm.get_log_likelihood()))
    assert set(alm.get_best_fit()) == {"amplitude", "tilt"}


def test_matches_picslike_harmonic_temperature_only(config_resolver, tqu_cfg):
    with open(config_resolver("tests/data/nside4/T/fast_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["lmax"] = 8
    cfg["beam_file"] = tqu_cfg["beam_file"]  # T config's beam path is not resolved
    ref = _setup(PICSLike, cfg, basis="harmonic")
    alm = _setup(HarmonicLike, cfg)
    point = next(iter(ref.parameter_grid.grid_points))
    chi2_ref, lnl_ref = ref._compute_likelihood_point(point)
    chi2, lnl = alm._compute_likelihood_point(point)
    np.testing.assert_allclose(chi2, chi2_ref, rtol=1e-9)
    np.testing.assert_allclose(lnl, lnl_ref, rtol=1e-9)
