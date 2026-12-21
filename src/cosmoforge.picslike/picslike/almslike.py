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
from cosmocore.basis import ell_mode_index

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

    ``target`` turns it into the **marginal** likelihood of a subset of modes:
    every other mode is integrated out, which for a Gaussian means keeping the
    ``target`` block of ``â`` and of ``Λ + N_h``. Adding ``condition_on`` gives
    the **conditional** likelihood of ``target`` given the observed
    ``condition_on`` modes (anything in neither set is integrated out), so
    ``ln L(t, g) = ln L_marginal(g) + ln L_conditional(t | g)``. Values are then
    on their own scale, not PICSLike's. See :meth:`select_modes` for the
    selector forms and :meth:`get_mode_table` for what each mode is.
    """

    def __init__(
        self, params=None, basis=None, *args, target=None, condition_on=None, **kwargs
    ) -> None:
        if basis is None:
            basis = "harmonic"
        if condition_on is not None and target is None:
            raise ValueError("condition_on needs a target to condition.")
        self._target = target
        self._condition_on = condition_on
        super().__init__(params, basis, *args, **kwargs)
        if (self._basis_config or {}).get("method") != "harmonic":
            raise ValueError(f"ALMSLike needs basis method 'harmonic'; got {basis!r}.")

    def _invalidate_data_cache(self) -> None:
        self._alm_cache = None
        self._target_idx = None
        self._given_idx = None
        self._cond_cache = None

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

    def get_mode_table(self) -> np.ndarray:
        """One record per row of ``â``: its config ``label``, ``ell`` and ``m``.

        ``m < 0`` marks the sine row of ``|m|``. Labels are the config's
        ``labels`` (``"T"``, or ``"E"`` and ``"B"`` for a spin-2 field).
        """
        bm = self.basis_manager
        width = max(len(lab) for f in self.collection.fields for lab in f.labels)
        table = np.zeros(
            bm._mode_offsets[-1], dtype=[("label", f"U{width}"), ("ell", int), ("m", int)]
        )
        for i, field in enumerate(self.collection.fields):
            lmin = max(bm._lmin_smw, bm._lmin_signal[i])
            n_base = (bm._lmax_smw + 1) ** 2 - lmin**2
            for half, label in enumerate(field.labels):
                start = bm._mode_offsets[i] + half * n_base
                for ell, rows in ell_mode_index(lmin, bm._lmax_smw).items():
                    ms = [0] + [s * m for m in range(1, ell + 1) for s in (1, -1)]
                    table[start + np.asarray(rows)] = [(label, ell, m) for m in ms]
        return table

    def select_modes(self, selector) -> np.ndarray:
        """Row indices of ``â`` picked by ``selector``.

        ``selector`` is a config label (``"B"``), a list of labels, a dict
        ``{"labels": [...], "ell": int | (lmin, lmax)}`` (either key may be
        left out), or an array of row indices.
        """
        table = self.get_mode_table()
        if isinstance(selector, str):
            selector = {"labels": [selector]}
        elif isinstance(selector, (list, tuple)) and all(
            isinstance(x, str) for x in selector
        ):
            selector = {"labels": list(selector)}
        if not isinstance(selector, dict):
            idx = np.asarray(selector)
            if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
                raise ValueError("Mode indices must be a 1-D integer array.")
            idx = np.unique(idx)
            if idx.size == 0 or idx[0] < 0 or idx[-1] >= len(table):
                raise ValueError(f"Mode indices must lie in [0, {len(table)}).")
            return idx

        unknown = set(selector) - {"labels", "ell"}
        if unknown:
            raise ValueError(f"Unknown selector keys {sorted(unknown)}.")
        keep = np.ones(len(table), dtype=bool)
        if "labels" in selector:
            labels = (
                [selector["labels"]]
                if isinstance(selector["labels"], str)
                else selector["labels"]
            )
            declared = [lab for f in self.collection.fields for lab in f.labels]
            for lab in labels:
                if declared.count(lab) != 1:
                    raise ValueError(
                        f"Label {lab!r} must name exactly one declared component; "
                        f"declared labels are {declared}."
                    )
            keep &= np.isin(table["label"], labels)
        if "ell" in selector:
            ell = selector["ell"]
            lo, hi = (ell, ell) if np.isscalar(ell) else ell
            keep &= (table["ell"] >= lo) & (table["ell"] <= hi)
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            raise ValueError(
                f"Selector {selector} picks no mode; the basis keeps "
                f"ell in [{table['ell'].min()}, {table['ell'].max()}]."
            )
        return idx

    def compute(self) -> None:
        # Validate and build â on every rank first: a rank with no grid points
        # would otherwise skip the check and wait in compute()'s collectives.
        self._alm_data()
        if self._target is not None:
            self._target_idx = self.select_modes(self._target)
        if self._condition_on is not None:
            self._given_idx = self._select_given(self._target_idx)
        super().compute()

    def _select_given(self, t: np.ndarray) -> np.ndarray:
        """Modes of ``condition_on``, refused when they overlap the target ``t``."""
        g = self.select_modes(self._condition_on)
        if np.intersect1d(t, g).size:
            raise ValueError("target and condition_on select common modes.")
        return g

    def get_alm(self) -> np.ndarray:
        """GLS harmonic estimate ``â = N_h V N⁻¹ d``, shape (n_modes, n_sims)."""
        return self._alm_data()[0]

    def get_N_h(self) -> np.ndarray:
        """Harmonic noise covariance ``N_h = (V N⁻¹ Vᵀ)⁻¹``."""
        return self._alm_data()[2]

    def _compute_likelihood_point(self, param_point: tuple) -> tuple:
        """``χ²`` and ``ln L`` through ``â`` and ``Λ + N_h``: pixel scale, or marginal."""
        alm1, alm2, N_h, chi2_offset, logdet_offset = self._alm_data()
        Lambda = self.basis_manager._build_lambda_matrix(self._point_c_ell(param_point))
        if self._target is not None:
            if getattr(self, "_target_idx", None) is None:
                self._target_idx = self.select_modes(self._target)
            t = self._target_idx
            chi2_offset = logdet_offset = 0.0
            if self._condition_on is not None:
                return self._conditional_point(Lambda, N_h, alm1, alm2, t)
            # shortcut: builds the full Λ to slice it, fine until n_modes² hurts.
            Lambda, N_h = Lambda[np.ix_(t, t)], N_h[np.ix_(t, t)]
            alm1, alm2 = alm1[t], alm2[t]
        C_chol = cholesky_factor(np.asfortranarray(Lambda + N_h), overwrite_a=True)
        logdet = 2.0 * float(np.sum(np.log(np.diag(C_chol[0]))))
        chi_squared = (
            np.einsum("in,in->n", alm1, cholesky_solve(C_chol, alm2)) + chi2_offset
        )
        log_likelihood = -0.5 * (chi_squared + logdet + logdet_offset)
        return chi_squared, log_likelihood

    def _conditional_point(self, Lambda, N_h, alm1, alm2, t) -> tuple:
        """``χ²`` and ``ln L`` of ``â_t | â_g`` through the Schur complement.

        Everything but ``Λ_tt`` depends on ``Λ_gg`` and ``Λ_tg`` only, so it
        is cached and reused while the grid leaves those blocks unchanged.
        """
        if getattr(self, "_given_idx", None) is None:
            self._given_idx = self._select_given(t)
        g = self._given_idx
        L_gg, L_tg = Lambda[np.ix_(g, g)], Lambda[np.ix_(t, g)]
        cache = getattr(self, "_cond_cache", None)
        if (
            cache is None
            or not np.array_equal(L_gg, cache[0])
            or not np.array_equal(L_tg, cache[1])
        ):
            C_gg = cholesky_factor(L_gg + N_h[np.ix_(g, g)])
            C_tg = L_tg + N_h[np.ix_(t, g)]
            K = cholesky_solve(C_gg, C_tg.T).T  # C_tg C_gg⁻¹
            R = N_h[np.ix_(t, t)] - K @ C_tg.T  # Σ − Λ_tt
            r1 = alm1[t] - K @ alm1[g]
            r2 = alm2[t] - K @ alm2[g] if alm2 is not alm1 else r1
            cache = self._cond_cache = (L_gg, L_tg, R, r1, r2)
        _, _, R, r1, r2 = cache
        S_chol = cholesky_factor(np.asfortranarray(Lambda[np.ix_(t, t)] + R))
        logdet = 2.0 * float(np.sum(np.log(np.diag(S_chol[0]))))
        chi_squared = np.einsum("in,in->n", r1, cholesky_solve(S_chol, r2))
        return chi_squared, -0.5 * (chi_squared + logdet)
