"""
ALMSLike: Alm-based Lossless Masked-Sky Likelihood.

The harmonic-space (alm) form of the Gaussian likelihood.

The pixel likelihood with ``C = N + Vᵀ Λ V`` is rewritten on the harmonic
modes kept by the computation basis. With ``M = V N⁻¹ Vᵀ`` and
``b = V N⁻¹ d``, the generalised-least-squares harmonic estimate

    â = N_h b,      N_h = M⁻¹

is Gaussian with covariance ``Λ + N_h``, and

    dᵀ C⁻¹ d + ln|C| = âᵀ (Λ + N_h)⁻¹ â + ln|Λ + N_h|
                       + [dᵀ N⁻¹ d − bᵀ N_h b + ln|N| + ln|M|].

The bracket does not depend on the spectra. :class:`ALMSLike` adds it
back, so its ``χ²`` and ``ln L`` equal :class:`picslike.PICSLike`'s on the
same harmonic basis.
``N`` is the basis's effective noise (it includes ``S_fixed`` when the basis
splits the multipole range).

The estimate exists only when ``M`` is positive definite: at most as many
modes as active pixels, and no mode removed by a mask or ``pixel_filter``.
"""

from __future__ import annotations

import numpy as np

from cosmocore import cholesky_factor, cholesky_solve

from .base import BaseLikelihood


class ALMSLike(BaseLikelihood):
    """
    ALMSLike: Alm-based Lossless Masked-Sky Likelihood.

    The Gaussian likelihood evaluated on harmonic coefficients. Lossless: it
    equals the pixel likelihood exactly on a masked sky.

    Takes the same arguments as :class:`picslike.PICSLike`; ``basis`` must
    select the harmonic method (the default here). After setup,
    :meth:`get_alm` and :meth:`get_N_h` return the compressed data and their
    noise covariance.
    """

    def __init__(self, params=None, basis=None, *args, **kwargs) -> None:
        if basis is None:
            basis = "harmonic"
        super().__init__(params, basis, *args, **kwargs)
        if (self._basis_config or {}).get("method") != "harmonic":
            raise ValueError(f"ALMSLike needs basis method 'harmonic'; got {basis!r}.")

    def _invalidate_data_cache(self) -> None:
        self._alm_cache = None

    def _alm_data(self) -> tuple:
        """Return ``(â1, â2, N_h, chi2_offset, logdet_offset)``, cached."""
        if getattr(self, "_alm_cache", None) is not None:
            return self._alm_cache
        bm = self.basis_manager
        if bm._V_Ninv_VT.shape[0] > self.maps1.shape[0]:
            raise ValueError(
                f"ALMSLike needs n_modes ({bm._V_Ninv_VT.shape[0]}) <= "
                f"n_pix ({self.maps1.shape[0]}); lower lmax or widen the mask."
            )
        try:
            M_chol = cholesky_factor(bm._V_Ninv_VT)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "V N^-1 V^T is not positive definite: the mask or pixel_filter "
                "removes harmonic modes the basis keeps, so the alm estimate "
                "does not exist. Lower lmax or use PICSLike."
            ) from exc
        N_h = cholesky_solve(M_chol, np.eye(M_chol[0].shape[0]))
        log_det_M = 2.0 * float(np.sum(np.log(np.diag(M_chol[0]))))

        d1 = self.maps1
        d2 = self.maps2 if self.params.do_cross else d1
        b1 = bm._V_N_inv @ d1
        b2 = bm._V_N_inv @ d2 if self.params.do_cross else b1
        alm1 = cholesky_solve(M_chol, b1)
        alm2 = cholesky_solve(M_chol, b2) if self.params.do_cross else alm1

        d_Ninv_d = np.einsum("in,in->n", d1, cholesky_solve(bm._N_chol, d2))
        b_Nh_b = np.einsum("in,in->n", b1, alm2)
        chi2_offset = d_Ninv_d - b_Nh_b
        logdet_offset = bm._log_det_N + log_det_M

        self._alm_cache = (alm1, alm2, N_h, chi2_offset, logdet_offset)
        return self._alm_cache

    def compute(self) -> None:
        # Validate and build â on every rank first: a rank with no grid points
        # would otherwise skip the check and wait in compute()'s collectives.
        self._alm_data()
        super().compute()

    def get_alm(self) -> np.ndarray:
        """GLS harmonic estimate ``â = N_h V N⁻¹ d``, shape (n_modes, n_sims)."""
        return self._alm_data()[0]

    def get_N_h(self) -> np.ndarray:
        """Harmonic noise covariance ``N_h = (V N⁻¹ Vᵀ)⁻¹``."""
        return self._alm_data()[2]

    def _compute_likelihood_point(self, param_point: tuple) -> tuple:
        """Pixel ``χ²`` and ``ln L``, evaluated through ``â`` and ``Λ + N_h``."""
        alm1, alm2, N_h, chi2_offset, logdet_offset = self._alm_data()
        Lambda = self.basis_manager._build_lambda_matrix(self._point_c_ell(param_point))
        C_chol = cholesky_factor(np.asfortranarray(Lambda + N_h), overwrite_a=True)
        logdet = 2.0 * float(np.sum(np.log(np.diag(C_chol[0]))))
        chi_squared = (
            np.einsum("in,in->n", alm1, cholesky_solve(C_chol, alm2)) + chi2_offset
        )
        log_likelihood = -0.5 * (chi_squared + logdet + logdet_offset)
        return chi_squared, log_likelihood
