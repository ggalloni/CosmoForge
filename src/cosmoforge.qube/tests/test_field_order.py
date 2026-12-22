"""Declaring polarisation before temperature must not change the results."""

from __future__ import annotations

import healpy as hp
import numpy as np
import pytest

from cosmocore import Bins
from qube import Fisher, Spectra

NSIDE, LMAX = 4, 6
PATHS = {
    "traditional": False,
    "harmonic": {"method": "harmonic"},
    "pixel": {"method": "pixel"},
    "pixel-compressed": {"method": "pixel", "mode_fraction": 0.99},
}


def _inputs():
    """Per-component mask, noise variance, maps and spectra, in T, Q, U order.

    The T mask is larger, and TB differs from TE, so a swapped block shows."""
    npix = hp.nside2npix(NSIDE)
    z = np.cos(hp.pix2ang(NSIDE, np.arange(npix))[0])
    masks = [np.abs(z) > cut for cut in (0.1, 0.4, 0.4)]
    rng = np.random.default_rng(0)
    variance = [0.01 * rng.uniform(0.5, 1.5, m.sum()) for m in masks]
    maps = [0.3 * rng.standard_normal((m.sum(), 1)) for m in masks]
    ell = np.arange(4 * NSIDE + 1.0)
    shape = np.where(ell >= 2, 1 / np.maximum(ell * (ell + 1), 1), 0.0)
    level = dict(TT=1, EE=0.3, BB=0.1, TE=0.3, TB=-0.1, EB=0.02)
    cls = {a + b: v * shape for (a, b), v in level.items()}
    cls |= {b + a: v * shape for (a, b), v in level.items()}
    return masks, variance, maps, cls


def _run(order, path):
    masks, variance, maps, cls = _inputs()
    pick = ["TQU".index(c) for c in order]
    params = {
        "nside": NSIDE, "lmax": LMAX, "lmax_signal": 2 * NSIDE, "do_cross": False,
        "spins": [0, 2] if order[0] == "T" else [2, 0], "nsims": 1,
        "labels": ["T", "E", "B"] if order[0] == "T" else ["E", "B", "T"],
        "physical_labels": list(order), "smoothing_type": "none",
        "apply_pixwin": False, "input_convention": "Cl", "remove_nb": True,
        "feedback": 0,
    }  # fmt: skip
    fisher = Fisher(
        params,
        basis=PATHS[path],
        mask=np.column_stack([masks[i] for i in pick]).astype(float),
        noise_cov1=np.diag(np.concatenate([variance[i] for i in pick])),
        cls_data=cls,
        fiducial_cls=cls,
    )
    fisher.set_binning(Bins.fromdeltal(2, LMAX, 1))
    fisher.run()
    spectra = Spectra(
        params, fisher=fisher, maps1=np.concatenate([maps[i] for i in pick])
    )
    spectra.run()
    manager, n = spectra.collection.spectra_manager, fisher.bins.nbins
    names = ["".join(sorted(manager.label_for_key(k))) for k in fisher.spectra_list]
    order = np.concatenate([np.arange(n) + n * names.index(k) for k in sorted(names)])
    return fisher.fisher[np.ix_(order, order)], spectra.qml_results[:, order]


@pytest.mark.parametrize("path", PATHS)
def test_field_order_does_not_change_the_results(path):
    F, y = _run("TQU", path)
    F_swapped, y_swapped = _run("QUT", path)
    np.testing.assert_allclose(F_swapped, F, atol=1e-9 * F.max())
    np.testing.assert_allclose(y_swapped, y, atol=1e-9 * np.abs(y).max())
