"""Real-basis alm and covariances against healpy's complex a_ℓm."""

import healpy as hp
import numpy as np
import pytest

from cosmocore.basis import (
    harmonic_operator,
    healpy_complex_cov_to_real,
    healpy_cov_to_real,
    healpy_to_real_alm,
    mode_table,
    real_alm_to_healpy,
    real_cov_to_healpy,
    real_cov_to_healpy_complex,
)

NSIDE, LMAX = 8, 6


@pytest.fixture
def tqu():
    """Full-sky T + QU block V, its mode table, and a random real alm."""
    theta, phi = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    V0 = harmonic_operator(theta, phi, spin=0, lmin=1, lmax=LMAX)
    V2 = harmonic_operator(theta, phi, spin=2, lmin=2, lmax=LMAX)
    table = mode_table([["T"], ["E", "B"]], [0, 2], [1, 2], LMAX)
    assert len(table) == V0.shape[0] + V2.shape[0]
    rng = np.random.default_rng(7)
    return V0, V2, table, rng


def test_alm_matches_healpy_synthesis(tqu):
    V0, V2, table, rng = tqu
    r = rng.standard_normal((len(table), 2))
    n0 = V0.shape[0]
    T, QU = V0.T @ r[:n0], V2.T @ r[n0:]
    alms = real_alm_to_healpy(r, table)
    for k in range(2):
        t, q, u = hp.alm2map([alms[x][k] for x in "TEB"], NSIDE, lmax=LMAX, pol=True)
        np.testing.assert_allclose(t, T[:, k], atol=1e-12)
        np.testing.assert_allclose(np.concatenate([q, u]), QU[:, k], atol=1e-12)
    np.testing.assert_allclose(healpy_to_real_alm(alms, table), r, atol=1e-14)


def test_covariances_follow_the_alm_conversion(tqu):
    """Each covariance form is F cov F^T for the linear map the alm conversion
    applies (already pinned against healpy above), and each round-trips."""
    _, _, table, rng = tqu
    L = rng.standard_normal((len(table), len(table)))
    cov = L @ L.T
    alms = real_alm_to_healpy(np.eye(len(table)), table)  # column i: image of row i

    C, P, layout_c = real_cov_to_healpy_complex(cov, table)
    G = np.array([alms[lab][:, hp.Alm.getidx(LMAX, e, m)] for lab, e, m in layout_c])
    np.testing.assert_allclose(C, G @ cov @ G.conj().T, atol=1e-10)
    np.testing.assert_allclose(P, G @ cov @ G.T, atol=1e-10)
    np.testing.assert_allclose(healpy_complex_cov_to_real(C, P, table), cov, atol=1e-10)

    cov_h, layout = real_cov_to_healpy(cov, table)
    F = np.array(
        [
            getattr(
                alms[lab][:, hp.Alm.getidx(LMAX, e, m)],
                "real" if part == "re" else "imag",
            )
            for lab, e, m, part in layout
        ]
    )
    assert not np.any((layout["m"] == 0) & (layout["part"] == "im"))
    np.testing.assert_allclose(cov_h, F @ cov @ F.T, atol=1e-10)
    np.testing.assert_allclose(healpy_cov_to_real(cov_h, table), cov, atol=1e-10)
