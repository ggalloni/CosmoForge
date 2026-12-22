"""Changing and iterating the fiducial spectra (ADR-0024).

Most tests use an ensemble of maps whose sample covariance is *exactly* that of
the model, so averages over it carry no Monte Carlo noise: the score is zero at
the true spectra and the iteration must return them, both to rounding.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest
from scipy.optimize import check_grad

from cosmocore import Bins
from qube import Fisher, OutputSmoothing, Spectra
from qube.fiducial import _reduce_crosses, _smoothing_cost

NSIDE, LMAX, LMAX_SIGNAL, NOISE = 4, 8, 12, 0.01
FIELDS = {
    "T": dict(spins=[0], labels=["T"], physical_labels=["T"]),
    "QU": dict(spins=[2], labels=["E", "B"], physical_labels=["Q", "U"]),
    "TQU": dict(spins=[0, 2], labels=["T", "E", "B"], physical_labels=["T", "Q", "U"]),
    "QU_T": dict(spins=[2, 0], labels=["E", "B", "T"], physical_labels=["Q", "U", "T"]),
    "TT": dict(spins=[0, 0], labels=["T1", "T2"], physical_labels=["T1", "T2"]),
    "QUQU": dict(
        spins=[2, 2],
        labels=["E1", "B1", "E2", "B2"],
        physical_labels=["Q1", "U1", "Q2", "U2"],
    ),
}
PATHS = {
    "traditional": False,
    "harmonic": {"method": "harmonic"},
    "pixel": {"method": "pixel"},
    "pixel-compressed": {"method": "pixel", "mode_fraction": 0.9},
}
AMPLITUDE = {"T": 1.0, "E": 0.3, "B": 0.1}


def _theory(name, tilt=0.0, scale=1.0, cross=0.5):
    """Power laws; slots of the same parity are correlated, the rest are not.

    The correlation changes sign with ell."""
    labels = FIELDS[name]["labels"]
    ell = np.arange(4 * NSIDE + 1.0)
    shape = np.where(ell >= 2, 1 / np.maximum(ell * (ell + 1), 1), 0.0)
    shape *= scale * (np.maximum(ell, 1) / 4) ** tilt
    out = {}
    for a in labels:
        for b in labels:
            if (a[0], b[0]) == ("B", "E") and a[1:] == b[1:]:
                continue  # one QU field has EB only
            odd = (a[0] == "B") != (b[0] == "B")
            c = 1.0 if a == b else 0.0 if odd else cross * np.cos(ell)
            out[a + b] = c * np.sqrt(AMPLITUDE[a[0]] * AMPLITUDE[b[0]]) * shape
    return out


def _run(
    name,
    cls,
    path="harmonic",
    maps=None,
    delta_ell=1,
    mode="SYMMETRIC",
    bins=None,
    signal_operator=None,
    **extra,
):
    """A completed Spectra on a 70% sky, white noise at a tenth of the TT signal."""
    fields = FIELDS[name]
    z = np.cos(hp.pix2ang(NSIDE, np.arange(12 * NSIDE**2))[0])
    mask = np.repeat(
        (np.abs(z) > 0.3).astype(float)[:, None], len(fields["labels"]), axis=1
    )
    npix = int(mask.sum())
    rng = np.random.default_rng(3)
    variance = NOISE * rng.uniform(0.5, 1.5, npix)
    if maps is None:
        maps = 0.3 * rng.standard_normal((npix, 2))
    params = {
        "nside": NSIDE, "lmax": LMAX, "lmax_signal": LMAX_SIGNAL, "do_cross": False,
        "nsims": maps.shape[1], "smoothing_type": "none", "apply_pixwin": False,
        "input_convention": "Cl", "remove_nb": True, "feedback": 0,
    } | fields | extra  # fmt: skip
    noise = np.diag(variance)
    second = {"noise_cov2": 0.8 * noise} if params["do_cross"] else {}
    fisher = Fisher(
        params,
        basis=PATHS[path],
        symmetry_mode=mode,
        mask=mask,
        noise_cov1=noise,
        cls_data=cls,
        fiducial_cls=cls,
        signal_operator=signal_operator,
        **second,
    )
    fisher.set_binning(bins or Bins.fromdeltal(2, LMAX, delta_ell))
    fisher.run()
    second = {"maps2": maps[:, ::-1]} if params["do_cross"] else {}
    spectra = Spectra(params, fisher=fisher, maps1=maps, **second)
    spectra.run()
    return spectra


def _exact_maps(name, lmax_signal=LMAX_SIGNAL, cls=None):
    """As many maps as pixels, with sample covariance S(_theory) + N exactly."""
    source = {"QU_T": "TQU", "T1=T2": "TT"}.get(name, name)
    cls = _theory(source) if cls is None else cls
    if name == "T1=T2":
        cls = dict.fromkeys(cls, cls["T1T1"])
    run = _run(source, cls, path="pixel", lmax_signal=lmax_signal)
    S = run.fisher_instance._signal_matrix(lmax_signal)
    if name == "QU_T":  # the pixel kernels leave TE out when spin 2 comes first
        S = np.roll(S, -(len(S) // 3), axis=(0, 1))
    N = np.diag(NOISE * np.random.default_rng(3).uniform(0.5, 1.5, len(S)))
    return np.linalg.cholesky(S + N) * np.sqrt(len(S))


def _in_window(name, inside, outside):
    """``inside`` in [2, LMAX], ``outside`` elsewhere: what set_fiducial keeps."""
    window = slice(2, LMAX + 1)
    out = {k: v.copy() for k, v in outside.items()}
    for k in out:
        out[k][window] = inside[k][window]
    return out


def _assert_same(a, b):
    for x, y in (
        (a.fisher_instance.fisher, b.fisher_instance.fisher),
        (a.qml_results, b.qml_results),
        (a.get_power_spectra(), b.get_power_spectra()),
        (a.get_error_bars(), b.get_error_bars()),
        (a.fisher_instance.expected_y, b.fisher_instance.expected_y),
    ):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12 * np.abs(y).max())


# --------------------------------------------------------------- set_fiducial


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", ["T", "QU", "TQU"])
def test_set_fiducial_equals_fresh_run(name, path):
    old, new = _theory(name), _theory(name, tilt=0.7, scale=2.0, cross=0.2)
    live = _run(name, old, path)
    live.set_fiducial({k: new[k] for k in live.fiducial_cls})
    _assert_same(live, _run(name, _in_window(name, new, old), path))


@pytest.mark.parametrize("extra", [{"do_cross": True}, {"smoothing_type": "gaussian"}])
def test_set_fiducial_equals_fresh_run_cross_and_beam(extra):
    extra = {"fwhmarcmin": 1200.0} | extra
    old, new = _theory("T"), _theory("T", tilt=0.7, scale=2.0)
    path = "traditional" if "do_cross" in extra else "harmonic"
    live = _run("T", old, path, delta_ell=2, output_convention="Dl", **extra)
    live.set_fiducial(new)
    fresh = _run(
        "T",
        _in_window("T", new, old),
        path,
        delta_ell=2,
        output_convention="Dl",
        **extra,
    )
    _assert_same(live, fresh)


def test_set_fiducial_partial_and_mirrored_labels():
    live = _run("TQU", _theory("TQU"))
    before = {k: v.copy() for k, v in live.fiducial_cls.items()}
    live.set_fiducial({"TE": 0.5 * before["TE"]})
    window = slice(2, LMAX + 1)
    for label in ("TE", "ET"):
        np.testing.assert_array_equal(
            live.fiducial_cls[label][window], 0.5 * before[label][window]
        )
    np.testing.assert_array_equal(live.fiducial_cls["EE"], before["EE"])


def test_set_fiducial_rejects_bad_input():
    live = _run("T", _theory("T"))
    with pytest.raises(KeyError, match="XX"):
        live.set_fiducial({"XX": np.ones(20)})
    with pytest.raises(ValueError, match="indexed by ell"):
        live.set_fiducial({"TT": np.ones(LMAX)})
    with pytest.raises(ValueError, match="non-finite"):
        live.set_fiducial({"TT": np.full(20, np.nan)})
    # Refused before anything changes, on the harmonic path too.
    fiducial, F = live.fiducial_cls, live.fisher_instance.fisher.copy()
    with pytest.raises(ValueError, match="not a valid covariance"):
        live.set_fiducial({"TT": -_theory("T")["TT"]})
    assert live.fiducial_cls is live.fisher_instance.fiducial_cls is fiducial
    np.testing.assert_array_equal(live.fisher_instance.fisher, F)


def test_set_fiducial_with_a_wide_signal_operator():
    """The pixel basis then builds the signal on full-sky pixels, not the active ones."""
    n = 12 * NSIDE**2
    z = np.cos(hp.pix2ang(NSIDE, np.arange(n))[0])
    wide = np.eye(n)[np.abs(z) > 0.3] + 0.01
    new = _theory("T", tilt=0.7, scale=2.0)
    live = _run("T", _theory("T"), "pixel", signal_operator=wide)
    live.set_fiducial(new)
    fresh = _in_window("T", new, _theory("T"))
    _assert_same(live, _run("T", fresh, "pixel", signal_operator=wide))


def test_lower_case_labels():
    FIELDS["t"] = {"spins": [0], "labels": ["t"], "physical_labels": ["T"]}
    try:
        fisher = _run("t", _theory("T")).fisher_instance
    finally:
        del FIELDS["t"]
    F = fisher.get_fisher_matrix_at({"TT": 10 * _theory("T")["TT"]})
    assert np.diag(F)[0] < 0.1 * fisher.fisher[0, 0]


def test_folded_label_sets_its_partner():
    run = _run("QUQU", _theory("QUQU"), lmax_signal=LMAX)
    run.set_fiducial({"E1B2": 0.01 * _theory("T")["TT"]})
    for label in ("B2E1", "B1E2", "E2B1"):
        np.testing.assert_array_equal(run.fiducial_cls[label], run.fiducial_cls["E1B2"])


# ------------------------------------------------------------------ the score


@pytest.mark.parametrize(
    "name,path,delta_ell",
    [("T", p, 1) for p in PATHS] + [("TQU", "harmonic", 1), ("TQU", "pixel", 3)],
)
def test_score_vanishes_at_the_true_spectra(name, path, delta_ell):
    """Needs the full trace: noise, and signal also beyond lmax."""
    run = _run(name, _theory(name), path, _exact_maps(name), delta_ell)
    sigma = np.sqrt(np.diag(run.fisher_instance.fisher))
    np.testing.assert_allclose(run.get_score().mean(axis=0) / sigma, 0.0, atol=1e-6)


def test_score_does_not_depend_on_remove_nb():
    a, b = (_run("T", _theory("T"), remove_nb=flag) for flag in (True, False))
    np.testing.assert_allclose(a.get_score(), b.get_score(), rtol=1e-9)


# ------------------------------------------------------------------ iteration


@pytest.mark.parametrize(
    "name,delta_ell", [("T", 1), ("QU", 3), ("TQU", 1), ("TT", 2), ("QU_T", 1)]
)
def test_true_fiducial_does_not_move(name, delta_ell):
    truth = _theory(name)
    top = LMAX if name == "QU_T" else LMAX_SIGNAL  # no pixel-kernel tail there
    run = _run(
        name, truth, maps=_exact_maps(name, top), delta_ell=delta_ell, lmax_signal=top
    )
    run.iterate_fiducial()
    for label, values in run.fiducial_cls.items():
        np.testing.assert_allclose(values, truth[label][: len(values)], atol=1e-7)


@pytest.mark.parametrize("name", ["T", "TQU", "TT"])
def test_wrong_fiducial_reaches_the_truth(name):
    """The start is off by a power law, which two functions of ln(ell) hold."""
    truth = _theory(name)
    start = _in_window(name, _theory(name, 0.7, 2.0), truth)
    run = _run(name, start, maps=_exact_maps(name))
    run.iterate_fiducial(tol=1e-3)
    ell = np.arange(2, LMAX + 1)
    for label in truth:
        a, b = label[: len(label) // 2], label[len(label) // 2 :]
        scale = np.sqrt(truth[a + a] * truth[b + b])[ell]
        off = (run.fiducial_cls[label][ell] - truth[label][ell]) / scale
        assert np.abs(off).max() < 0.03


def test_iteration_from_a_flat_start():
    truth = _theory("QU")
    flat = {
        k: np.full_like(v, 0.02 if k in ("EE", "BB") else 0.0) for k, v in truth.items()
    }
    start = _in_window("QU", flat, truth)
    run = _run("QU", start, maps=_exact_maps("QU"))
    run.iterate_fiducial(tol=1e-3)
    for label in ("EE", "BB"):
        np.testing.assert_allclose(
            run.fiducial_cls[label][2 : LMAX + 1], truth[label][2 : LMAX + 1], rtol=0.07
        )
    assert not run.fiducial_cls["EB"].any()


@pytest.mark.parametrize("mode", ["SYMMETRIC", "DIRECTIONAL"])
def test_two_polarization_maps_stay_a_valid_covariance(mode):
    """Noise maps far from the start: every step must keep C_ell positive."""
    run = _run("QUQU", _theory("QUQU"), mode=mode, lmax_signal=LMAX)
    run.iterate_fiducial(max_iter=30)
    labels, cls = FIELDS["QUQU"]["labels"], run.fiducial_cls
    C = np.array(
        [[cls.get(a + b, cls.get(b + a))[2 : LMAX + 1] for b in labels] for a in labels]
    )
    assert np.linalg.eigvalsh(C.transpose(2, 0, 1)).min() > 0
    # EB between the maps was zero and stays zero.
    assert np.abs(C[0, 3]).max() < 1e-12


def test_fiducial_cls_is_read_only():
    run = _run("T", _theory("T"))
    with pytest.raises(ValueError, match="read-only"):
        run.fiducial_cls["TT"] *= 2
    with pytest.raises(TypeError):
        run.fiducial_cls["TT"] = np.ones(20)


def test_custom_update_and_max_iter_warning():
    run = _run("T", _theory("T"))
    calls = []

    def halve(spectra):
        calls.append(spectra)
        return {"TT": 0.5 * spectra.fiducial_cls["TT"]}

    with pytest.warns(UserWarning, match="after 2 updates"):
        cls = run.iterate_fiducial(halve, max_iter=2)
    assert calls == [run, run]
    np.testing.assert_allclose(cls["TT"][2:9], 0.25 * _theory("T")["TT"][2:9])


def test_default_update_rejects_unusable_starts():
    zero = _theory("QU")
    zero["BB"] = np.zeros_like(zero["BB"])
    with pytest.raises(ValueError, match="BB is not positive"):
        _run("QU", zero).iterate_fiducial()
    broken = _theory("TT", cross=1.1)
    with pytest.raises(ValueError, match="not a valid covariance"):
        _run("TT", broken).iterate_fiducial()


@pytest.mark.parametrize("factor", [1e-6, 1e3])
def test_start_with_a_far_amplitude(factor):
    """A step on a tiny C_ell is tiny in sigma: it must not pass for converged."""
    truth = _theory("T")
    start = _in_window("T", {"TT": factor * truth["TT"]}, truth)
    run = _run("T", start, maps=_exact_maps("T"))
    run.iterate_fiducial(max_iter=20, tol=1e-3)
    np.testing.assert_allclose(run.fiducial_cls["TT"][2:9], truth["TT"][2:9], rtol=0.2)


def test_unbinned_multipoles_follow_the_last_bin():
    run = _run("T", _theory("T", 0.7, 2.0), bins=Bins([2, 4], [3, 5]))
    before = run.fiducial_cls["TT"]
    run.iterate_fiducial(max_iter=20)
    ratio = run.fiducial_cls["TT"][5 : LMAX + 1] / before[5 : LMAX + 1]
    np.testing.assert_allclose(ratio, ratio[0])
    assert abs(ratio[0] - 1) > 0.01


def test_folded_spectra_stay_a_valid_covariance():
    """Nearly the same sky in two maps, with EB: folding alone would break C_ell."""
    cls = _theory("QUQU")
    shape = cls["E1E1"] / AMPLITUDE["E"]
    for label in cls:
        (a, i), (b, j) = label[:2], label[2:]
        level = np.sqrt(AMPLITUDE[a] * AMPLITUDE[b])
        cls[label] = level * shape * (1 if a == b else 0.3) * (1 if i == j else 0.999)
    run = _run("QUQU", cls, lmax_signal=LMAX)
    run.iterate_fiducial(max_iter=15, tol=0.5)  # set_fiducial checks every step


def test_two_maps_of_the_same_sky():
    """Fully correlated maps: C_ell is singular and must still move."""
    truth = _theory("TT")
    one = truth["T1T1"]
    start = _in_window("TT", {k: 2 * one for k in truth}, {k: one for k in truth})
    run = _run("TT", start, maps=_exact_maps("T1=T2"))
    run.iterate_fiducial(tol=1e-3)
    for label in truth:
        np.testing.assert_allclose(run.fiducial_cls[label][2:9], one[2:9], rtol=0.03)


def test_shared_fisher_moved_by_another_spectra():
    one = _run("T", _theory("T"))
    two = Spectra(one.params, fisher=one.fisher_instance, maps1=one.maps1.copy())
    two.run()
    one.set_fiducial({"TT": 2 * one.fiducial_cls["TT"]})
    with pytest.raises(RuntimeError, match="shared Fisher"):
        two.get_score()
    expected = one.get_score()
    two.set_fiducial(one.fiducial_cls)
    np.testing.assert_allclose(two.get_score(), expected)


# ------------------------------------------------------------ output smoothing


def test_smoothing_cost_gradient():
    rng = np.random.default_rng(0)
    q, D, e = rng.normal(size=9), rng.normal(size=9), rng.uniform(0.5, 2, 9)
    w = np.linspace(0.5, 7, 8)
    assert (
        check_grad(*(lambda x, i=i: _smoothing_cost(x, D, e, w)[i] for i in (0, 1)), q)
        < 1e-5
    )


@pytest.mark.parametrize("convention", ["Cl", "Dl"])
@pytest.mark.parametrize("name,delta_ell", [("T", 1), ("QU", 3), ("TQU", 1), ("T", 7)])
def test_smoothing_reaches_the_truth(name, delta_ell, convention):
    """The autos are flat in D_l and the many maps leave little to smooth."""
    truth = _theory(name)
    start = _in_window(name, _theory(name, 0.7, 2.0), truth)
    maps = _exact_maps(name)
    run = _run(name, start, maps=maps, delta_ell=delta_ell, output_convention=convention)
    run.iterate_fiducial(OutputSmoothing())
    for slot in FIELDS[name]["labels"]:
        got, want = (
            c[2 * slot][2 : 2 + 7 // delta_ell * delta_ell]
            for c in (run.fiducial_cls, truth)
        )
        np.testing.assert_allclose(got, want, rtol=0.15)


def test_smoothing_follows_a_steep_spectrum():
    """D_l rising as l^2: the length of the curve must not win over the data."""
    truth = _theory("T", tilt=2.0)
    maps = _exact_maps("T", cls=truth)
    run = _run("T", truth, maps=maps)
    run.iterate_fiducial(OutputSmoothing())
    error = run.get_error_bars() / np.sqrt(maps.shape[1])
    off = np.abs(run.fiducial_cls["TT"][2 : LMAX + 1] - truth["TT"][2 : LMAX + 1])
    assert (off < 3.1 * error).all()


def test_a_noisy_slot_does_not_reduce_the_other_crosses():
    C = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.3], [0.0, 0.3, 0.01]])
    out = _reduce_crosses(C, np.array([10.0, 9.0, 0.02]))
    np.testing.assert_allclose(out[:2, :2], C[:2, :2])
    np.testing.assert_allclose(np.diag(out), np.diag(C))
    assert 0 < out[1, 2] < 0.3
    assert np.linalg.eigvalsh(out).min() > 0


def test_smoothing_strength():
    run = _run("T", _theory("T"))
    ell = np.arange(2, LMAX + 1)
    rough = [
        np.abs(np.diff(OutputSmoothing(k)(run)["TT"][ell] * ell * (ell + 1))).sum()
        for k in (0, 1, 100)
    ]
    assert rough[0] > rough[1] > rough[2]
    with pytest.raises(ValueError, match="strength"):
        OutputSmoothing(-1)


@pytest.mark.parametrize("name", ["TQU", "TT", "QUQU"])
@pytest.mark.parametrize("delta_ell", [1, 3])
def test_smoothing_stays_a_valid_covariance(name, delta_ell):
    """One map without signal: negative autos and |C_XY| > sqrt(C_XX C_YY)."""
    cls = _theory(name, cross=0.9)
    npix = len(_run(name, cls, lmax_signal=LMAX).maps1)
    maps = np.sqrt(NOISE / 2) * np.random.default_rng(1).standard_normal((npix, 1))
    run = _run(name, cls, maps=maps, delta_ell=delta_ell, lmax_signal=LMAX)
    assert run.get_power_spectra().min() < 0
    for _ in range(4):  # set_fiducial checks every step
        run.set_fiducial(OutputSmoothing()(run))
    if name != "TT":
        assert not run.fiducial_cls["EB" if name == "TQU" else "E1B1"].any()


# ------------------------------------------------------------- F at a theory


@pytest.mark.parametrize("name,delta_ell", [("T", 1), ("TQU", 1), ("TQU", 3)])
def test_fisher_at_another_theory(name, delta_ell):
    new = _theory(name, tilt=0.3, scale=1.3, cross=0.4)
    fisher = _run(name, _theory(name), delta_ell=delta_ell).fisher_instance
    here = fisher.get_fisher_matrix_at(fisher.fiducial_cls)
    np.testing.assert_allclose(here, fisher.fisher, atol=1e-9 * fisher.fisher.max())

    predicted = np.diag(fisher.get_fisher_matrix_at(new))
    old = np.diag(fisher.fisher)
    fisher.set_fiducial({k: new[k] for k in fisher.fiducial_cls})
    exact = np.diag(fisher.fisher)
    assert np.abs(old / exact - 1).max() > 0.3
    np.testing.assert_allclose(predicted, exact, rtol=0.1)


def test_fit_with_fisher_at_the_theory_is_unbiased():
    """F at the iterated fiducial biases a fit low; F at the fitted theory does not."""
    truth, maps, rng = _theory("TQU"), _exact_maps("TQU"), np.random.default_rng(1)
    white = rng.standard_normal((maps.shape[1], 12)) / np.sqrt(maps.shape[1])
    fits = []
    for sky in (maps @ white).T:
        run = _run("TQU", _theory("TQU", 0.7, 2.0), maps=sky[:, None])
        run.iterate_fiducial(max_iter=30)
        fisher, manager = run.fisher_instance, run.collection.spectra_manager
        t = np.concatenate(
            [truth[manager.label_for_key(k)][2 : LMAX + 1] for k in fisher.spectra_list]
        )
        q = run.get_power_spectra().ravel()
        naive = (t @ fisher.fisher @ q) / (t @ fisher.fisher @ t)
        amplitude = 1.0
        for _ in range(8):
            F = fisher.get_fisher_matrix_at({k: amplitude * v for k, v in truth.items()})
            amplitude = (t @ F @ q) / (t @ F @ t)
        fits.append((naive, amplitude))
    naive, amplitude = np.mean(fits, axis=0)
    assert naive < 0.8
    assert abs(amplitude - 1) < 0.1  # 3 standard errors


def test_fisher_at_refuses_do_cross():
    run = _run("T", _theory("T"), "traditional", do_cross=True)
    with pytest.raises(NotImplementedError, match="one noise covariance"):
        run.fisher_instance.get_fisher_matrix_at(run.fiducial_cls)
