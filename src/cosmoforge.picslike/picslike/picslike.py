"""
Pixel-based likelihood for cosmological parameter inference.

This module implements the PICSLike class for computing likelihoods directly in
pixel space, providing an alternative to harmonic-space methods. The approach
is particularly useful for handling incomplete sky coverage, non-Gaussian features,
and scenarios where pixel-space analysis offers computational or methodological
advantages.

The pixel-based likelihood function is computed as:

ln L(θ) = -1/2 * (d - s(θ))^T * C^(-1) * (d - s(θ))

where d is the observed data vector, s(θ) is the theoretical signal prediction
for parameters θ, and C is the total covariance matrix including signal and noise
contributions.

Classes
-------
PICSLike
    Pixel-space likelihood; the shared grid and MPI workflow is in BaseLikelihood.

Notes
-----
The pixel-based approach offers several advantages:
1. Natural handling of masked regions without harmonic complications
2. Direct treatment of non-Gaussian signals and systematics
3. Efficient cross-correlation analysis between different maps
4. Computational efficiency for certain analysis configurations

The implementation supports MPI parallelization for efficient computation across
parameter grids and handles memory optimization for large-scale analyses.

References
----------
.. [1] Wandelt, B.D., Larson, D.L. & Lakshminarayanan, A. "Global, exact cosmic
   microwave background data analysis using Gibbs sampling"
   Phys. Rev. D 70, 083511 (2004)
.. [2] Jewell, J., Levin, S. & Anderson, C.H. "Application of Monte Carlo algorithms
   to the Bayesian analysis of the cosmic microwave background"
   Astrophys. J. 609, 1-14 (2004)
.. [3] Chu, M. et al. "Cosmological parameter constraints as derived from the Wilkinson
   Microwave Anisotropy Probe data via Gibbs sampling and the Blackwell-Rao estimator"
   Phys. Rev. D 71, 103002 (2005)
.. [4] Eriksen, H.K. et al. "Power Spectrum Estimation from High-Resolution Maps by
   Gibbs Sampling" Astrophys. J. Suppl. 155, 227-241 (2004)
.. [5] Hinshaw, G. et al. "First-Year Wilkinson Microwave Anisotropy Probe (WMAP)
   Observations: Angular Power Spectrum" Astrophys. J. Suppl. 148, 135-159 (2003)
.. [6] Planck Collaboration "Planck 2018 results. V. CMB power spectra and likelihoods"
   Astron. Astrophys. 641, A5 (2020)
.. [7] Tegmark, M. "How to measure CMB power spectra without losing information"
   Phys. Rev. D 55, 5895 (1997) - For connection between pixel-based and QML methods
"""

from __future__ import annotations

import time

import numpy as np

from cosmocore import (
    SpectrumKey,
    cholesky_solve,
    matrix_inverse_symm,
    matrix_slogdet_symm,
    signal_matrix,
)

from .base import BaseLikelihood


class PICSLike(BaseLikelihood):
    """
    Pixel-based likelihood computation for cosmological parameter inference.

    This class implements pixel-space likelihood analysis for CMB observations,
    providing an alternative to harmonic-space methods. It inherits the
    parameter grid, map loading and MPI scan from :class:`BaseLikelihood` and
    adds the pixel-space signal covariance and likelihood evaluation.

    The likelihood function computed is:

    ln L(θ) = -1/2 * (d - s(θ))^T * C^(-1) * (d - s(θ))

    where the total covariance matrix C includes both signal and noise contributions
    and is recomputed for each parameter point θ in the grid.

    Parameters
    ----------
    params : InputParams, str or dict, optional
        Analysis configuration: an ``InputParams``, a path to a YAML parameter
        file, or a dict of parameter values. All three go to
        :meth:`cosmocore.Core.read_params`.
    params_file : InputParams, str or dict, optional
        Deprecated alias for ``params`` (ADR-0018).
    **kwargs : dict
        Additional keyword arguments passed to the Core parent class.

    Attributes
    ----------
    comm : MPI.Comm
        MPI communicator for parallel computation.
    rank : int
        MPI process rank (0 for master process).
    size : int
        Total number of MPI processes.
    maps : FieldCollection
        Collection of observed data maps.
    parameter_grid : ParameterGrid
        Grid of parameter values and corresponding theoretical spectra.
    likelihood_result : LikelihoodResult
        Container for computed likelihood values and statistics.
    data_vector : numpy.ndarray
        Flattened data vector from observed maps.
    noise_covariance : numpy.ndarray
        Noise covariance matrix.

    Examples
    --------
    Basic pixel-based likelihood analysis:

    >>> from picslike import PICSLike
    >>> picslike = PICSLike("config/pixel_analysis.yaml")
    >>> picslike.setup_parameter_grid(param_ranges, theoretical_spectra)
    >>> picslike.compute_likelihood_grid()
    >>> chi2_values = picslike.get_chi_squared()
    >>> best_fit = picslike.get_best_fit()

    MPI parallel execution:

    >>> # Run with: mpirun -n 4 python pixel_analysis.py
    >>> picslike = PICSLike("config/pixel_config.yaml")
    >>> picslike.compute_likelihood_grid()  # Distributed across processes

    Notes
    -----
    The pixel-based likelihood computation is parallelized using MPI, with each
    process handling a subset of parameter grid points. The method scales well
    with the number of parameter points but can be memory-intensive for large
    maps due to covariance matrix storage and inversion.

    For analyses with many parameters or high-resolution maps, consider using
    appropriate computational resources and memory optimization strategies.

    See Also
    --------
    cosmocore.Core : Base class providing fundamental analysis infrastructure
    ParameterGrid : Helper class for parameter space management
    LikelihoodResult : Container for likelihood computation results
    """

    def _invalidate_data_cache(self) -> None:
        self._smw_data_cache = None

    def compute_signal_matrix(self, param_point: tuple) -> np.ndarray:
        """
        Compute signal covariance matrix for a given parameter point.

        Uses the beam set by :meth:`setup_beams`, which must have been called
        with ``lmax=self.lmax_signal``.

        Returns
        -------
        np.ndarray
            Signal covariance matrix S, shape (n_active_pixels, n_active_pixels).

        Raises
        ------
        ValueError
            If noise covariance matrices not set up, or if the beams are not
            set up or are shorter than ``lmax_signal``.
        """
        if self.noise_cov1 is None:
            raise ValueError("Covariance matrices must be set up first")

        start_time = time.time() if self.rank == 0 else None

        self._set_point_spectra(param_point)

        self.signal_matrix = signal_matrix(
            self.collection, self.lmax_signal, pixel_filter=self.pixel_filter
        )

        if self.rank == 0 and start_time is not None:
            elapsed = time.time() - start_time
            self.log(f"Signal matrix computed in {elapsed:.2f} seconds", level=3)
            self.log(f"Signal matrix shape: {self.signal_matrix.shape}", level=4)
            self.log(f"Signal matrix first row: {self.signal_matrix[0, :10]}", level=4)

        return self.signal_matrix

    def prepare_covariance_matrix(self):
        """
        Prepare total covariance C = S + N and compute its inverse.

        Modifies self.signal_matrix in-place to form total covariance, then inverts it.
        """
        # Add noise to signal IN-PLACE to form total covariance.
        # This avoids allocating a separate array (saves n_pix^2 memory).
        # Safe because self.signal_matrix is recreated fresh for each parameter point.
        self.signal_matrix += self.noise_cov1
        self.signal_matrix = np.asfortranarray(self.signal_matrix)

        # Alias for clarity in downstream code (e.g., slogdet).
        # This is just a reference, no memory copy.
        self.total_cov = self.signal_matrix
        self.log(f"Combined covariance matrix shape: {self.total_cov.shape}", level=4)

        self.inv_cov = matrix_inverse_symm(self.total_cov)
        self.log("Computed inverse of primary covariance matrix", level=4)

    def _compute_likelihood_point(self, param_point: tuple) -> tuple[float, float]:
        """
        Compute chi-squared and log-likelihood for a single parameter point.

        ln L = -0.5 * (d^T C^{-1} d + ln|C|)

        When a computation basis is enabled, uses SMW formula in harmonic
        space — O(n_modes³) instead of O(n_pix³). Quadratic forms are
        batched across simulations for efficiency.
        """
        use_basis = hasattr(self, "basis_manager") and self.basis_manager is not None

        if use_basis:
            bm = self.basis_manager
            self._set_point_spectra(param_point)

            has_spin2 = any(f.spin == 2 for f in self.collection.fields)
            is_multi_field = len(self.collection.fields) > 1 or has_spin2

            if is_multi_field:
                C_ell_dict = self._build_c_ell_dict()
                C_ell_input = C_ell_dict
            else:
                C_ell_input = self.collection.spectra_manager.get_cls(0, 0, 0)

            self.log(f"C_ell set for parameters: {param_point}", level=3)

            C_ell_arg = C_ell_dict if is_multi_field else {(0, 0, 0): C_ell_input}

            if bm.method == "harmonic":
                # SMW fast path reaches into HarmonicBasis-private state
                # (``_V_N_inv``, ``_N_chol``); ``term1`` / ``projected_i``
                # depend on N and the data only, so cache once per parameter
                # scan.
                if getattr(self, "_smw_data_cache", None) is None:
                    projected1 = bm._V_N_inv @ self.maps1
                    if self.params.do_cross:
                        projected2 = bm._V_N_inv @ self.maps2
                        ninv_maps2 = cholesky_solve(bm._N_chol, self.maps2)
                        term1 = np.einsum("in,in->n", self.maps1, ninv_maps2)
                    else:
                        projected2 = projected1
                        ninv_maps1 = cholesky_solve(bm._N_chol, self.maps1)
                        term1 = np.einsum("in,in->n", self.maps1, ninv_maps1)
                    self._smw_data_cache = (projected1, projected2, term1)
                projected1, projected2, term1 = self._smw_data_cache

                # SMW identity: d1^T C^{-1} d2 = d1^T N^{-1} d2 − y1^T K^{-1} y2
                # with y_i = V N^{-1} d_i. Auto case (d1 = d2) is the
                # symmetric specialisation. ``logdet`` from prepare_for_basis
                # is the exact full pixel-space log determinant on harmonic.
                K_chol, logdet = bm.prepare_for_basis(C_ell_arg)
                kernel_inv_y2 = cholesky_solve((K_chol, True), projected2)
                term2 = np.einsum("in,in->n", projected1, kernel_inv_y2)
                chi_squared = term1 - term2
            else:
                # Polymorphic basis-space path. ``chi_squared`` and ``logdet``
                # are both basis-space, so the log-likelihood is internally
                # consistent. On pixel-direct (U = I) it equals the full
                # Gaussian; on truncated compressed pixel it is the
                # basis-space approximation admitted by the kept subspace.
                C_basis_inv = bm.get_inverse(C_ell_arg)
                d1_basis = bm.to_basis(self.maps1)
                if self.params.do_cross:
                    d2_basis = bm.to_basis(self.maps2)
                    chi_squared = np.einsum(
                        "in,ij,jn->n", d1_basis, C_basis_inv, d2_basis
                    )
                else:
                    chi_squared = np.einsum(
                        "in,ij,jn->n", d1_basis, C_basis_inv, d1_basis
                    )
                logdet = bm.get_logdet(C_ell_arg)

            self.log(f"Log-determinant: {logdet:.2f}", level=3)
        else:
            self.compute_signal_matrix(param_point)
            self.log(f"Signal matrix computed for parameters: {param_point}", level=3)
            self.prepare_covariance_matrix()
            self.log("Total covariance matrix prepared and inverted", level=3)

            if self.params.do_cross:
                chi_squared = np.einsum(
                    "in,ij,jn->n", self.maps1, self.inv_cov, self.maps2
                )
            else:
                chi_squared = np.einsum(
                    "in,ij,jn->n", self.maps1, self.inv_cov, self.maps1
                )

            logdet = matrix_slogdet_symm(self.total_cov)[1]
            self.log(f"Log-determinant: {logdet:.2f}", level=3)

        # ln L = -0.5 * (χ² + ln|C|)
        log_likelihood = -0.5 * (chi_squared + logdet)

        return chi_squared, log_likelihood

    def _build_c_ell_dict(self) -> dict[SpectrumKey, np.ndarray]:
        """Build C_ell_dict from spectra_manager for compressed operations."""
        C_ell_dict, _ = self.collection.spectra_manager.build_inputs()
        return C_ell_dict
