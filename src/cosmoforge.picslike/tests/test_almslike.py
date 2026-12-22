"""ALMSLike reproduces PICSLike's harmonic-basis likelihood through â."""

import numpy as np
import pytest
import yaml

from picslike import ALMSLike, PICSLike


def _setup(cls, cfg, lmax_signal=None, **kwargs):
    pl = cls(params=cfg, **kwargs)
    if lmax_signal is not None:
        pl._lmax_signal = lmax_signal
    pl.setup_parameter_grid()
    pl.setup_fields()
    pl.setup_geometry()
    pl.setup_covariance_matrices()
    pl.setup_cls(lmax=pl.lmax_signal)
    pl.setup_beams(lmax=pl.lmax_signal)
    if pl._basis_config is not None:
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
    alm = _setup(ALMSLike, tqu_cfg)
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
    alm = _setup(ALMSLike, tqu_cfg)
    with pytest.raises(ValueError, match="n_modes"):
        alm.get_alm()


def test_refuses_non_harmonic_basis(tqu_cfg):
    with pytest.raises(ValueError, match="harmonic"):
        ALMSLike(params=tqu_cfg, basis="pixel")
    with pytest.raises(ValueError, match="harmonic"):
        ALMSLike(tqu_cfg, "pixel")


def test_run_with_target_refuses_before_scanning(tqu_cfg):
    tqu_cfg["lmax"] = 16
    with pytest.raises(ValueError, match="without any data"):
        ALMSLike(tqu_cfg, "harmonic", target="B").run()


@pytest.mark.parametrize("do_cross", [False, True])
def test_singular_m_matches_the_pixel_likelihood(tqu_cfg, tmp_path, do_cross):
    """More modes than pixels: no â, but the full likelihood and its file hold."""
    tqu_cfg["lmax"] = 16
    alm = _setup(ALMSLike, tqu_cfg)
    ref = _setup(PICSLike, tqu_cfg, basis=False)
    if do_cross:
        rng = np.random.default_rng(20261221)
        maps2 = alm.maps1 + 0.01 * rng.standard_normal(alm.maps1.shape)
        for pl in (alm, ref):
            pl.params.do_cross = True
            pl.maps2 = maps2
            pl._invalidate_data_cache()
    alm.save_data(tmp_path / "alm.fits")
    loaded = _load(dict(tqu_cfg, do_cross=do_cross), tmp_path / "alm.fits")
    for point in ref.parameter_grid.grid_points:
        expected = ref._compute_likelihood_point(point)
        for pl in (alm, loaded):
            np.testing.assert_allclose(
                pl._compute_likelihood_point(point), expected, rtol=1e-8
            )
    with pytest.raises(ValueError, match="cannot be computed reliably"):
        loaded.get_N_h()


def test_zero_bb_is_a_valid_spectrum(tqu_cfg):
    """Λ may be singular (no B signal); only an indefinite Λ is refused."""
    alm = _setup(ALMSLike, tqu_cfg)
    Lambda = alm.basis_manager._build_lambda_matrix(
        alm._point_c_ell(alm.parameter_grid.grid_points[0])
    )
    b = alm.select_modes("B")
    Lambda[:, b] = Lambda[b, :] = 0.0
    a, _, N_h, chi2_off, logdet_off = alm._alm_data()
    C = Lambda + N_h
    chi2 = np.einsum("in,in->n", a, np.linalg.solve(C, a)) + chi2_off
    expected = -0.5 * (chi2 + np.linalg.slogdet(C)[1] + logdet_off)
    np.testing.assert_allclose(
        -0.5 * sum(alm._sector_point(Lambda, *alm._sector("full"))), expected, rtol=1e-9
    )
    Lambda[b, b] = -1.0
    with pytest.raises(np.linalg.LinAlgError, match="^dpotrf"):
        alm._sector_point(Lambda, *alm._sector("full"))


def test_run_refuses_a_bad_target_before_scanning(tqu_cfg):
    with pytest.raises(ValueError, match="exactly one"):
        ALMSLike(tqu_cfg, target="X").run()


def test_run_end_to_end(tqu_cfg):
    alm = ALMSLike(params=tqu_cfg)
    alm.run()
    assert np.all(np.isfinite(alm.get_log_likelihood()))
    assert set(alm.get_best_fit()) == {"amplitude", "tilt"}


def test_matches_picslike_harmonic_temperature_only(config_resolver, tqu_cfg):
    with open(config_resolver("tests/data/nside4/T/fast_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["lmax"] = 8
    cfg["beam_file"] = tqu_cfg["beam_file"]  # T config's beam path is not resolved
    ref = _setup(PICSLike, cfg, basis="harmonic")
    alm = _setup(ALMSLike, cfg)
    point = next(iter(ref.parameter_grid.grid_points))
    chi2_ref, lnl_ref = ref._compute_likelihood_point(point)
    chi2, lnl = alm._compute_likelihood_point(point)
    np.testing.assert_allclose(chi2, chi2_ref, rtol=1e-9)
    np.testing.assert_allclose(lnl, lnl_ref, rtol=1e-9)


def test_mode_table_labels_every_mode_once(tqu_cfg):
    alm = _setup(ALMSLike, tqu_cfg)
    table = alm.get_mode_table()
    assert len(table) == alm.basis_manager._V_Ninv_VT.shape[0]
    assert len(set(table.tolist())) == len(table)
    for label in ("T", "E", "B"):
        rows = table[table["label"] == label]
        assert set(rows["ell"]) == set(range(2, 11))
        assert np.all(np.abs(rows["m"]) <= rows["ell"])
    np.testing.assert_array_equal(
        alm.select_modes({"labels": "B", "ell": (2, 4)}),
        np.flatnonzero((table["label"] == "B") & (table["ell"] <= 4)),
    )


@pytest.mark.parametrize(
    "selector, match",
    [
        ("X", "exactly one"),
        ({"labels": "B", "ell": 40}, "no mode"),
        ({"lab": "B"}, "keys"),
        ([1.9], "integer"),
        ([[1, 2]], "integer"),
        ([-1], "lie in"),
    ],
)
def test_select_modes_refuses(tqu_cfg, selector, match):
    alm = _setup(ALMSLike, tqu_cfg)
    with pytest.raises(ValueError, match=match):
        alm.select_modes(selector)


def test_marginal_of_every_mode_is_the_full_likelihood(tqu_cfg):
    full = _setup(ALMSLike, tqu_cfg)
    every = _setup(ALMSLike, tqu_cfg, target=["T", "E", "B"])
    _, _, _, chi2_off, logdet_off = full._alm_data()
    point = next(iter(full.parameter_grid.grid_points))
    chi2, lnl = full._compute_likelihood_point(point)
    chi2_m, lnl_m = every._compute_likelihood_point(point)
    np.testing.assert_allclose(chi2_m, chi2 - chi2_off, rtol=1e-9)
    np.testing.assert_allclose(lnl_m, lnl + 0.5 * (chi2_off + logdet_off), rtol=1e-9)


def test_marginal_b_matches_pixel_likelihood_with_t_e_deprojected(tqu_cfg):
    # Integrating out a_T, a_E under a flat prior is deprojecting their pixel
    # templates (REML); with TB = EB = 0 it equals the alm marginal of B up to a
    # per-simulation constant. lmax_signal = lmax: both see one signal model.
    from cosmocore.filters import Filter

    tqu_cfg["lmax"] = 10
    alm = _setup(ALMSLike, tqu_cfg, lmax_signal=10, target="B")
    g = np.concatenate([alm.select_modes("T"), alm.select_modes("E")])
    deproject = Filter.from_deprojection(
        alm.basis_manager._V[g].T, template_epsilon=1e-10
    )
    pix = _setup(PICSLike, tqu_cfg, lmax_signal=10, basis=False, pixel_filter=deproject)
    lnl_alm, lnl_pix = (
        np.array(
            [pl._compute_likelihood_point(p)[1] for p in alm.parameter_grid.grid_points]
        )
        for pl in (alm, pix)
    )
    # Same shape across the grid, per simulation; the constant is θ-independent.
    # The filtered pixel ln L is ~1e6, so float64 cancellation sets the floor.
    np.testing.assert_allclose(
        lnl_alm - lnl_alm[:1],
        lnl_pix - lnl_pix[:1],
        rtol=0,
        atol=1e-9 * np.abs(lnl_pix).max(),
    )
    assert np.ptp(lnl_alm) > 1.0


def test_marginal_is_exact_where_n_h_is_not_computable(tqu_cfg):
    """A sky cut hides some modes from M's double precision, not from its root."""
    import healpy as hp

    from cosmocore.filters import Filter

    z = hp.pix2vec(4, np.arange(192))[2]
    mask = np.repeat((z > -0.3)[:, None], 3, axis=1).astype(float)
    tqu_cfg["lmax"] = 9
    alm = _setup(ALMSLike, tqu_cfg, lmax_signal=9, target="B", mask=mask)
    with pytest.raises(ValueError, match="cannot be computed reliably"):
        alm.get_N_h()
    g = np.concatenate([alm.select_modes("T"), alm.select_modes("E")])
    deproject = Filter.from_deprojection(
        alm.basis_manager._V[g].T, template_epsilon=1e-20
    )
    pix = _setup(
        PICSLike,
        tqu_cfg,
        lmax_signal=9,
        basis=False,
        pixel_filter=deproject,
        mask=mask,
    )
    lnl_alm, lnl_pix = (
        np.array(
            [pl._compute_likelihood_point(p)[1] for p in alm.parameter_grid.grid_points]
        )
        for pl in (alm, pix)
    )
    np.testing.assert_allclose(
        lnl_alm - lnl_alm[:1],
        lnl_pix - lnl_pix[:1],
        rtol=0,
        atol=1e-9 * np.abs(lnl_pix).max(),
    )
    assert np.ptp(lnl_alm) > 1.0


def _with_eb(like):
    """Give the model a nonzero EB (30% of sqrt(EE BB)) at every point."""
    point_c_ell = like._point_c_ell

    def patched(point):
        c_ell = point_c_ell(point)
        by_kind = {k.kind.name: k for k in c_ell}
        ee, bb = c_ell[by_kind["GG"]], c_ell[by_kind["CC"]]
        c_ell[by_kind["GC"]] = 0.3 * np.sqrt(ee * bb)
        return c_ell

    like._point_c_ell = patched
    return like


@pytest.mark.parametrize("do_cross", [False, True])
@pytest.mark.parametrize("eb", [False, True])
@pytest.mark.parametrize(
    "target, given",
    [
        ("B", "E"),  # T integrated out
        ({"labels": ["B"], "ell": (2, 6)}, {"labels": ["T", "E"], "ell": (4, 10)}),
        (np.arange(0, 351, 3), np.arange(1, 351, 3)),  # arbitrary partition
    ],
)
def test_conditional_times_marginal_is_the_joint(tqu_cfg, do_cross, eb, target, given):
    def build(**kwargs):
        like = _setup(ALMSLike, tqu_cfg, **kwargs)
        if do_cross:
            rng = np.random.default_rng(7)
            like.params.do_cross = True
            like.maps2 = like.maps1 + 0.01 * rng.standard_normal(like.maps1.shape)
            like._invalidate_data_cache()
        return _with_eb(like) if eb else like

    probe = build()
    t, g = probe.select_modes(target), probe.select_modes(given)
    joint = build(target=np.concatenate([t, g]))
    marginal = build(target=g)
    conditional = build(target=t, condition_on=g)
    for point in joint.parameter_grid.grid_points:
        chi2_j, lnl_j = joint._compute_likelihood_point(point)
        chi2_m, lnl_m = marginal._compute_likelihood_point(point)
        chi2_c, lnl_c = conditional._compute_likelihood_point(point)
        np.testing.assert_allclose(chi2_m + chi2_c, chi2_j, rtol=1e-9)
        np.testing.assert_allclose(lnl_m + lnl_c, lnl_j, rtol=1e-9)


def test_conditional_cache_reuses_only_unchanged_blocks(tqu_cfg):
    like = _setup(ALMSLike, tqu_cfg, target="B", condition_on="E")
    points = list(like.parameter_grid.grid_points)
    first = like._compute_likelihood_point(points[0])
    cache = like._cond_cache
    np.testing.assert_array_equal(like._compute_likelihood_point(points[0])[1], first[1])
    assert like._cond_cache is cache  # same E sector: reused

    like._compute_likelihood_point(points[-1])  # the grid moves EE: recomputed
    assert like._cond_cache is not cache
    fresh = _setup(ALMSLike, tqu_cfg, target="B", condition_on="E")
    np.testing.assert_allclose(
        like._compute_likelihood_point(points[0])[1],
        fresh._compute_likelihood_point(points[0])[1],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"condition_on": "E"}, "needs a target"),
        ({"target": "B", "condition_on": "B"}, "common"),
    ],
)
def test_conditional_refuses(tqu_cfg, kwargs, match):
    with pytest.raises(ValueError, match=match):
        like = _setup(ALMSLike, tqu_cfg, **kwargs)
        like._compute_likelihood_point(next(iter(like.parameter_grid.grid_points)))


def test_run_refuses_overlapping_conditioning_before_scanning(tqu_cfg):
    with pytest.raises(ValueError, match="common"):
        ALMSLike(tqu_cfg, target="B", condition_on=["E", "B"]).run()


def _load(cfg, path, **kwargs):
    """ALMSLike read from ``path``: only the theory side is set up."""
    like = ALMSLike(params=cfg, alm_data=path, **kwargs)
    like.setup_parameter_grid()
    like.setup_fields()
    like.setup_cls(lmax=like.lmax_signal)
    like.setup_beams(lmax=like.lmax_signal)
    return like


@pytest.mark.parametrize("eb", [False, True])
def test_lambda_from_saved_layout_matches_basis(tqu_cfg, tmp_path, eb):
    full = _setup(ALMSLike, tqu_cfg)
    full.save_data(tmp_path / "alm.fits")
    loaded = _load(tqu_cfg, tmp_path / "alm.fits")
    loaded._alm_data()
    if eb:
        _with_eb(full)
    for point in full.parameter_grid.grid_points:
        c_ell = full._point_c_ell(point)
        np.testing.assert_array_equal(
            loaded._lambda_builder()._build_lambda_matrix(c_ell),
            full.basis_manager._build_lambda_matrix(c_ell),
        )


def test_saved_data_refuse_a_different_nsims(tqu_cfg, tmp_path):
    _setup(ALMSLike, tqu_cfg).save_data(tmp_path / "alm.fits")
    with pytest.raises(ValueError, match="nsims"):
        _load(
            dict(tqu_cfg, nsims=tqu_cfg["nsims"] + 1), tmp_path / "alm.fits"
        )._alm_data()


@pytest.mark.parametrize("do_cross", [False, True])
@pytest.mark.parametrize(
    "kwargs", [{}, {"target": "B"}, {"target": "B", "condition_on": "E"}]
)
def test_saved_data_reproduce_the_likelihood(tqu_cfg, tmp_path, do_cross, kwargs):
    full = _setup(ALMSLike, tqu_cfg, **kwargs)
    if do_cross:
        rng = np.random.default_rng(20261221)
        full.params.do_cross = True
        full.maps2 = full.maps1 + 0.01 * rng.standard_normal(full.maps1.shape)
        full._invalidate_data_cache()
    full.save_data(tmp_path / "alm.fits")
    loaded = _load(dict(tqu_cfg, do_cross=do_cross), tmp_path / "alm.fits", **kwargs)
    np.testing.assert_array_equal(loaded.get_mode_table(), full.get_mode_table())
    for point in full.parameter_grid.grid_points:
        np.testing.assert_allclose(
            loaded._compute_likelihood_point(point),
            full._compute_likelihood_point(point),
            rtol=1e-12,
        )


def test_run_from_saved_data(tqu_cfg, tmp_path):
    full = ALMSLike(params=tqu_cfg)
    full.run()
    full.save_data(tmp_path / "alm.fits")
    loaded = ALMSLike(
        params=dict(tqu_cfg, maskfile="missing.fits"), alm_data=tmp_path / "alm.fits"
    )
    loaded.run()
    np.testing.assert_allclose(
        loaded.get_log_likelihood(), full.get_log_likelihood(), rtol=1e-12
    )


def test_saved_data_refuse_a_different_config(tqu_cfg, tmp_path):
    _setup(ALMSLike, tqu_cfg).save_data(tmp_path / "alm.fits")
    with pytest.raises(ValueError, match="do_cross"):
        _load(dict(tqu_cfg, do_cross=True), tmp_path / "alm.fits")._alm_data()


@pytest.mark.parametrize(
    "key, value, match", [("CFVERS", 99, "version"), ("LABELS", "T,E,X", "labels")]
)
def test_saved_data_refuse_a_different_file(tqu_cfg, tmp_path, key, value, match):
    from astropy.io import fits

    _setup(ALMSLike, tqu_cfg).save_data(tmp_path / "alm.fits")
    fits.setval(tmp_path / "alm.fits", key, value=value)
    with pytest.raises(ValueError, match=match):
        _load(tqu_cfg, tmp_path / "alm.fits")._alm_data()


def test_saved_temperature_only_data(config_resolver, tqu_cfg, tmp_path):
    with open(config_resolver("tests/data/nside4/T/fast_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["lmax"] = 8
    cfg["beam_file"] = tqu_cfg["beam_file"]  # T config's beam path is not resolved
    full = _setup(ALMSLike, cfg)
    full.save_data(tmp_path / "alm.fits")
    loaded = _load(cfg, tmp_path / "alm.fits")
    for point in full.parameter_grid.grid_points:
        np.testing.assert_allclose(
            loaded._compute_likelihood_point(point),
            full._compute_likelihood_point(point),
            rtol=1e-12,
        )


def test_healpy_accessors_round_trip(tqu_cfg):
    from cosmocore.basis import (
        healpy_complex_cov_to_real,
        healpy_cov_to_real,
        healpy_to_real_alm,
    )

    like = _setup(ALMSLike, tqu_cfg)
    table = like.get_mode_table()
    np.testing.assert_allclose(
        healpy_to_real_alm(like.get_healpy_alm(), table), like.get_alm(), atol=1e-12
    )
    cov_h, _ = like.get_healpy_N_h()
    np.testing.assert_allclose(
        healpy_cov_to_real(cov_h, table), like.get_N_h(), rtol=1e-12
    )
    C, P, _ = like.get_healpy_N_h(complex_pair=True)
    np.testing.assert_allclose(
        healpy_complex_cov_to_real(C, P, table),
        like.get_N_h(),
        atol=1e-12 * np.abs(like.get_N_h()).max(),
    )
