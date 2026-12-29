"""Window columns outside the inference window (ADR-0009).

The reference is a second Fisher whose inference window is the whole signal
band: same covariance, so its per-ell F holds every column.
"""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from cosmocore import Bins
from cosmocore.basis import harmonic_operator
from cosmocore.filters import Filter
from qube import Fisher, Spectra

NSIDE, LMIN, LMAX, LMAX_SIGNAL = 4, 3, 7, 10
FIELDS = {
    "T": dict(spins=[0], labels=["T"], physical_labels=["T"]),
    "TQU": dict(spins=[0, 2], labels=["T", "E", "B"], physical_labels=["T", "Q", "U"]),
    "QU_T": dict(spins=[2, 0], labels=["E", "B", "T"], physical_labels=["Q", "U", "T"]),
    "TT": dict(spins=[0, 0], labels=["T1", "T2"], physical_labels=["T1", "T2"]),
}
COMPRESSED = {"method": "pixel", "mode_fraction": 0.9}
Z = np.cos(hp.pix2ang(NSIDE, np.arange(12 * NSIDE**2))[0])
ACTIVE = np.abs(Z) > 0.3


def _spectra(name, tilt=0.0):
    ell = np.arange(4 * NSIDE + 1.0)
    shape = np.where(ell >= 2, 1 / np.maximum(ell * (ell + 1), 1), 0) * (ell / 4) ** tilt
    amplitude = {"T": 1.0, "E": 0.3, "B": 0.1}
    labels, out = FIELDS[name]["labels"], {}
    for a in labels:
        for b in labels:
            if (a, b) == ("B", "E"):
                continue
            c = 1.0 if a == b else 0.5 if (a[0] == "B") == (b[0] == "B") else 0.2
            out[a + b] = c * np.sqrt(amplitude[a[0]] * amplitude[b[0]]) * shape
    return out


def _fisher(name, basis, window=(LMIN, LMAX), delta_ell=1, params=(), **kwargs):
    n_maps = len(FIELDS[name]["labels"])
    noise = np.diag(np.random.default_rng(3).uniform(0.005, 0.015, n_maps * ACTIVE.sum()))
    params = {
        "nside": NSIDE, "lmin": window[0], "lmax": window[1], "lmin_signal": 2,
        "lmax_signal": LMAX_SIGNAL, "do_cross": False, "nsims": 1,
        "smoothing_type": "gaussian", "fwhmarcmin": 1200.0, "apply_pixwin": False,
        "input_convention": "Cl", "remove_nb": True, "feedback": 0,
    } | FIELDS[name] | dict(params)  # fmt: skip
    if params["do_cross"]:
        kwargs["noise_cov2"] = 0.5 * noise
    cls = kwargs.pop("cls", _spectra(name))
    fisher = Fisher(
        params,
        basis=basis,
        mask=np.repeat(ACTIVE.astype(float)[:, None], n_maps, axis=1),
        noise_cov1=noise,
        cls_data=cls,
        fiducial_cls=cls,
        **kwargs,
    )
    fisher.set_binning(Bins.fromdeltal(*window, delta_ell))
    fisher.run()
    return fisher


def _gain(name):
    n = len(FIELDS[name]["labels"]) * ACTIVE.sum()
    return np.diag(1 + 0.1 * np.random.default_rng(5).standard_normal(n))


def _filter():
    """Remove two azimuthal modes from a temperature map."""
    theta, phi = hp.pix2ang(NSIDE, np.flatnonzero(ACTIVE))
    modes = harmonic_operator(theta, phi, spin=0, lmin=1, lmax=1)[:2].T
    q = np.linalg.qr(modes)[0]
    mask = ACTIVE.astype(float)[:, None]
    return Filter.from_operator(np.eye(len(q)) - q @ q.T, range_epsilon=0.5, mask=mask)


@pytest.mark.parametrize(
    "name,basis,kwargs",
    [
        ("T", False, {}),
        ("T", "harmonic", {}),
        ("T", False, {"params": {"do_cross": True}}),
        ("TQU", False, {"params": {"do_cross": True}}),
        ("TQU", False, {}),
        ("TQU", "harmonic", {}),
        ("TQU", "pixel", {}),
        ("TQU", "harmonic", {"params": {"output_convention": "Dl"}}),
        ("TQU", "harmonic", {"signal_operator": _gain("TQU")}),
        ("T", "harmonic", {"pixel_filter": _filter()}),
        ("QU_T", "harmonic", {}),
        ("TT", "harmonic", {}),
        ("TT", "harmonic", {"symmetry_mode": "DIRECTIONAL"}),
    ],
)
def test_columns_equal_those_of_a_wider_window(name, basis, kwargs):
    fisher = _fisher(name, basis, delta_ell=2, **kwargs)
    wide = _fisher(name, basis, (2, LMAX_SIGNAL), **kwargs)
    ns, nb = len(fisher.spectra_list), fisher.bins.nbins
    rows = np.zeros((nb, LMAX_SIGNAL + 1))
    for b, (lo, hi) in enumerate(zip(fisher.bins.lmins, fisher.bins.lmaxs)):
        rows[b, lo : hi + 1] = 1
    expected = np.linalg.solve(
        fisher.fisher, np.kron(np.eye(ns), rows[:, 2:]) @ wide.fisher
    )
    W = fisher.get_bandpower_window_function(signal_band=True)
    W = W.reshape(ns * nb, ns, LMAX_SIGNAL + 1)
    np.testing.assert_allclose(W[..., 2:].reshape(ns * nb, -1), expected, atol=1e-9)
    assert not W[..., :2].any()
    narrow = fisher.get_bandpower_window_function()
    np.testing.assert_array_equal(W[..., LMIN : LMAX + 1].reshape(narrow.shape), narrow)


@pytest.mark.parametrize("basis", [False, "harmonic", "pixel", COMPRESSED])
def test_theory_matches_the_mean_with_a_wrong_fiducial(basis):
    """Maps with the exact model covariance, so the mean has no scatter."""
    truth = _spectra("TQU")
    model = _fisher("TQU", False, cls=truth)
    noise = model.reduced_noise_cov1
    maps = np.linalg.cholesky(noise + model.signal_matrix) * np.sqrt(len(noise))
    fisher = _fisher("TQU", basis, delta_ell=2, cls=_spectra("TQU", tilt=1.0))
    spectra = Spectra(fisher.params, fisher=fisher, maps1=maps)
    spectra.params.nsims = maps.shape[1]
    spectra.run()
    mean, sigma = spectra.get_power_spectra().mean(axis=0), spectra.get_error_bars()

    full = spectra.convolve_theory_for_inference(truth)
    np.testing.assert_allclose(full / sigma, mean / sigma, atol=1e-8)
    short = {k: v[: LMAX + 1] for k, v in truth.items()}
    old = spectra.convolve_theory_for_inference(short)
    assert np.abs((old - mean) / sigma).max() > 0.02

    before = fisher.get_bandpower_window_function(signal_band=True)
    fisher.set_fiducial(truth)
    after = fisher.get_bandpower_window_function(signal_band=True)
    outside = slice(LMAX + 1, LMAX_SIGNAL + 1)
    assert not np.allclose(before[:, outside], after[:, outside], rtol=1e-3)


def test_a_second_run_with_other_bins_rebuilds_the_window():
    fisher = _fisher("T", "harmonic")
    fisher.get_bandpower_window_function(signal_band=True)
    fisher.set_binning(Bins.fromdeltal(LMIN, LMAX, 2))
    fisher.run()
    for band in (False, True):
        fresh = _fisher("T", "harmonic", delta_ell=2)
        np.testing.assert_allclose(
            fisher.get_bandpower_window_function(signal_band=band),
            fresh.get_bandpower_window_function(signal_band=band),
            atol=1e-10,
        )
