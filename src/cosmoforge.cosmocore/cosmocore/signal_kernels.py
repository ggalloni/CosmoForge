"""
Pixel-space signal-matrix kernels for cosmological analysis.

Renamed from ``cosmocore.pixel`` (2026-05); see ADR-0002 follow-up
(architecture backlog #5) for the rename rationale.

This module provides optimized functions for pixel-space computations in
cosmological data analysis, including signal matrix calculations, pointing
vector computations, and pixel masking operations. Many functions are
optimized with Numba for performance.

Functions
---------
count_nonzero_mask
    Count non-zero pixels in a mask (deprecated, use ``active_pixels``).
compute_pointings
    Compute 3D pointing vectors for HEALPix pixels.
compute_00_contribution
    Compute spin-0 x spin-0 field contributions to signal matrix.
compute_22_contribution
    Compute spin-2 x spin-2 field contributions to signal matrix.
compute_02_contribution
    Compute spin-0 x spin-2 field contributions to signal matrix.
compute_signal_matrix
    Build the full signal covariance matrix.
signal_matrix
    Allocate and fill the signal covariance, optionally restricted to a filter.
derivative_step_00
    Derivative computation for spin-0 x spin-0 correlations.
derivative_step_02
    Derivative computation for spin-0 x spin-2 correlations.
derivative_step_22
    Derivative computation for spin-2 x spin-2 correlations.
do_derivative_step
    Execute derivative step for Fisher matrix calculations.

Notes
-----
This module heavily uses Numba's @njit decorator for performance optimization.
The signal matrix calculations implement the full pixel-space likelihood for
CMB analysis with proper handling of spin-0 (temperature) and spin-2
(polarization) fields.

References
----------
.. [1] Gorski, K.M. et al. "HEALPix: A Framework for High-Resolution Discretization
   and Fast Analysis of Data Distributed on the Sphere"
   Astrophys. J. 622, 759-771 (2005)
.. [2] Kamionkowski, M., Kosowsky, A. & Stebbins, A. "Statistics of cosmic microwave
   background polarization" Phys. Rev. D 55, 7368 (1997)
.. [3] Zaldarriaga, M. & Seljak, U. "All-sky analysis of polarization in the microwave
   background" Phys. Rev. D 55, 1830 (1997)
.. [4] Ng, K.-W. & Liu, G.-C. "Correlation Functions of CMB Anisotropy and Polarization"
   Int. J. Mod. Phys. D 8, 61-83 (1999)
.. [5] Challinor, A. et al. "All-sky convolution for polarimetry experiments"
   Phys. Rev. D 62, 123002 (2000)
"""

import warnings

import healpy as hp
import numpy as np
from numba import njit, prange

from .basics import (
    get_rotation_angle,
    legendre_00,
    legendre_02,
    legendre_22,
    restrict,
)
from .basics.linalg import _copy_lower_to_upper
from .fields import FieldCollection


def count_nonzero_mask(mask):
    """
    Count non-zero pixels in a 1D mask array.

    .. deprecated:: 1.3.0
        Removed in 1.4.0. Use ``len(cosmocore.active_pixels(mask)[0])``. The two
        differ on masks with negative entries: this function counts
        ``abs(mask) > 0.5``, ``active_pixels`` refuses negatives other than
        ``healpy.UNSEEN``.

    Parameters
    ----------
    mask : numpy.ndarray
        1D array representing pixel mask values.

    Returns
    -------
    int
        Number of pixels with absolute value > 0.5.
    """
    warnings.warn(
        "count_nonzero_mask is deprecated and will be removed in 1.4.0; use "
        "len(cosmocore.active_pixels(mask)[0]). Note it counts abs(mask) > 0.5, "
        "so the two differ on masks with negative entries.",
        DeprecationWarning,
        stacklevel=2,
    )
    npix = mask.shape[0]
    npixs = 0
    ntemp = 0
    for j in range(npix):
        if abs(mask[j]) > 0.5:
            ntemp += 1
    npixs = ntemp
    return npixs


def compute_pointings(nside, active, ordering):
    """
    Compute 3D pointing vectors for active HEALPix pixels.

    Parameters
    ----------
    nside : int
        HEALPix resolution parameter.
    active : sequence of numpy.ndarray
        Active pixel indices for each field (one array per field, not per
        component: a spin-2 field has a single pixel set shared by Q and U).
    ordering : str
        HEALPix pixel ordering: ``"RING"`` or ``"NESTED"``.

    Returns
    -------
    point_vectors : tuple of numpy.ndarray
        One ``(n_active, 3)`` array of unit vectors per field.
    theta_vectors, phi_vectors : tuple of numpy.ndarray
        One ``(n_active,)`` array of colatitudes / longitudes per field.
    """
    nest = ordering == "NESTED"
    point_vectors, theta_vectors, phi_vectors = [], [], []
    for pixels in active:
        theta, phi = hp.pix2ang(nside, np.asarray(pixels), nest=nest)
        point_vectors.append(_unit_vectors(theta, phi))
        theta_vectors.append(theta)
        phi_vectors.append(phi)
    return tuple(point_vectors), tuple(theta_vectors), tuple(phi_vectors)


@njit
def _unit_vectors(theta, phi):
    # ponytail: this is hp.ang2vec, kept as a scalar loop on purpose. numpy's
    # array trig takes a SIMD path that differs from the scalar libm call by one
    # ulp in about a quarter of the entries. The scalar path reproduces the
    # pre-1.3.0 pointings bit for bit at nside <= 8, so the reference data do
    # not move. While get_rotation_angle took an arccos, that one ulp moved the
    # nside-4 QU Fisher references by 1e-5 relative; with atan2 it moves a QU
    # Fisher by about 2e-13 of sqrt(F_ii F_jj). Switch to hp.ang2vec when the
    # reference data are regenerated.
    out = np.empty((theta.shape[0], 3))
    for i in range(theta.shape[0]):
        x = np.sin(theta[i]) * np.cos(phi[i])
        y = np.sin(theta[i]) * np.sin(phi[i])
        z = np.cos(theta[i])
        norm = np.sqrt(x**2 + y**2 + z**2)
        out[i, 0] = x / norm
        out[i, 1] = y / norm
        out[i, 2] = z / norm
    return out


@njit
def compute_00_contribution(cl, S_slice, vec1, vec2, legendre, mode):
    """
    Compute spin-0 x spin-0 field contribution to signal matrix.

    Parameters
    ----------
    cl : numpy.ndarray
        Power spectrum coefficients for the field correlation.
    S_slice : numpy.ndarray
        2D array slice of signal matrix to fill.
    vec1, vec2 : numpy.ndarray
        3D pointing vectors for the two fields, shape (npix, 3).
    legendre : numpy.ndarray
        Temporary array for Legendre polynomial computation.
    mode : int
        Computation mode (0 for symmetric, 1 for general).

    Notes
    -----
    Implements the pixel-space covariance for scalar fields (e.g., temperature).
    Uses Legendre polynomials to compute angular correlations.

    The outer pixel loop uses prange for thread-level parallelism.
    """
    npix = S_slice.shape[0]
    if mode == 0:
        legendre_00(1.0, legendre)
        # cl and legendre are ℓ-indexed (length lmax_signal+1). Loop from
        # ℓ=0 so foreground/dipole components (lmin_signal=0/1) contribute;
        # default CMB usage zero-pads cl below lmin_signal so this is a no-op.
        entry = np.float64(0.0)
        for ell in range(len(cl)):
            entry += cl[ell] * legendre[ell]
        for i in range(npix):
            S_slice[i, i] = entry

        _compute_00_symmetric(cl, S_slice, vec1, vec2, npix)

    elif mode == 1:
        _compute_00_general(cl, S_slice, vec1, vec2, npix)


@njit(parallel=True)
def _compute_00_symmetric(cl, S_slice, vec1, vec2, npix):
    """Parallel pixel-pair loop for symmetric spin-0 signal matrix."""
    n_ell = len(cl)
    for i in prange(npix):
        leg = np.empty(n_ell, dtype=np.float64)
        for j in range(i + 1, npix):
            x = (
                vec1[j, 0] * vec2[i, 0]
                + vec1[j, 1] * vec2[i, 1]
                + vec1[j, 2] * vec2[i, 2]
            )
            legendre_00(x, leg)
            val = np.float64(0.0)
            for ell in range(n_ell):
                val += cl[ell] * leg[ell]
            S_slice[j, i] = val


@njit(parallel=True)
def _compute_00_general(cl, S_slice, vec1, vec2, npix):
    """Parallel pixel loop for general spin-0 signal matrix."""
    n_ell = len(cl)
    for i in prange(npix):
        leg = np.empty(n_ell, dtype=np.float64)
        for j in range(npix):
            x = (
                vec1[j, 0] * vec2[i, 0]
                + vec1[j, 1] * vec2[i, 1]
                + vec1[j, 2] * vec2[i, 2]
            )
            legendre_00(x, leg)
            val = np.float64(0.0)
            for ell in range(n_ell):
                val += cl[ell] * leg[ell]
            S_slice[j, i] = val


@njit
def compute_22_contribution(cl11, cl22, cl12, S_slice, vec1, vec2, legendre, f1, f2):
    """
    Compute spin-2 x spin-2 field contribution to signal matrix.

    Parameters
    ----------
    cl11, cl22, cl12 : numpy.ndarray
        Power spectra for EE, BB, and EB correlations respectively.
    S_slice : numpy.ndarray
        2D array slice of signal matrix to fill.
    vec1, vec2 : numpy.ndarray
        3D pointing vectors for the two fields, shape (npix, 3).
    legendre : numpy.ndarray
        Temporary array for Legendre polynomial computation.
    f1, f2 : numpy.ndarray
        Temporary arrays for spin-2 harmonic functions.

    Notes
    -----
    Implements the pixel-space covariance for polarization fields with proper
    rotation handling. The outer pixel loop uses prange for parallelism.
    """
    npix = S_slice.shape[0] // 2

    legendre_22(1.0, legendre, f1, f2)

    # cl11/cl22/cl12 and f1/f2 are ℓ-indexed (length lmax+1); spin-2 entries at
    # ℓ ∈ {0, 1} are zero by physics.
    qq = np.float64(0.0)
    uu = np.float64(0.0)
    qu = np.float64(0.0)
    for ell in range(2, len(cl11)):
        qq += cl11[ell] * f1[ell] - cl22[ell] * f2[ell]
        uu += cl22[ell] * f1[ell] - cl11[ell] * f2[ell]
        qu += (f1[ell] + f2[ell]) * cl12[ell]

    for i in range(npix):
        S_slice[i, i] = qq
        S_slice[i + npix, i] = qu
    for i in range(npix, npix * 2):
        S_slice[i, i] = uu

    _compute_22_symmetric(cl11, cl22, cl12, S_slice, vec1, vec2, npix)


@njit(parallel=True)
def _compute_22_symmetric(cl11, cl22, cl12, S_slice, vec1, vec2, npix):
    """Parallel pixel-pair loop for symmetric spin-2 signal matrix."""
    n_ell = len(cl11)
    for i in prange(npix):
        leg = np.empty(n_ell, dtype=np.float64)
        _f1 = np.empty(n_ell, dtype=np.float64)
        _f2 = np.empty(n_ell, dtype=np.float64)
        for j in range(i + 1, npix):
            x = (
                vec1[j, 0] * vec2[i, 0]
                + vec1[j, 1] * vec2[i, 1]
                + vec1[j, 2] * vec2[i, 2]
            )
            legendre_22(x, leg, _f1, _f2)

            qq = np.float64(0.0)
            uu = np.float64(0.0)
            qu = np.float64(0.0)
            for ell in range(2, n_ell):
                qq += cl11[ell] * _f1[ell] - cl22[ell] * _f2[ell]
                uu += cl22[ell] * _f1[ell] - cl11[ell] * _f2[ell]
                qu += (_f1[ell] + _f2[ell]) * cl12[ell]

            ang1, ang2 = get_rotation_angle(vec1[j], vec2[i])
            cos1 = np.cos(ang1)
            cos2 = np.cos(ang2)
            sin1 = -np.sin(ang1)
            sin2 = -np.sin(ang2)
            cos1cos2 = cos1 * cos2
            sin1sin2 = sin1 * sin2
            cos1sin2 = cos1 * sin2
            sin1cos2 = sin1 * cos2
            S_slice[j, i] = qq * cos1cos2 + uu * sin1sin2 + qu * (cos1sin2 + sin1cos2)
            S_slice[j + npix, i + npix] = (
                qq * sin1sin2 + uu * cos1cos2 - qu * (cos1sin2 + sin1cos2)
            )
            S_slice[j + npix, i] = (
                -qq * sin1cos2 + uu * cos1sin2 + qu * (cos1cos2 - sin1sin2)
            )
            S_slice[i + npix, j] = (
                -qq * cos1sin2 + uu * sin1cos2 + qu * (cos1cos2 - sin1sin2)
            )


@njit
def compute_02_contribution(cl12, cl13, S_slice, vec0, vec2, legendre):
    """
    Compute spin-0 x spin-2 field contribution to signal matrix.

    Parameters
    ----------
    cl12, cl13 : numpy.ndarray
        Cross-power spectra for T-Q and T-U correlations respectively.
    S_slice : numpy.ndarray
        2D array slice of signal matrix to fill.
    vec0 : numpy.ndarray
        3D pointing vectors for spin-0 field, shape (npix, 3).
    vec2 : numpy.ndarray
        3D pointing vectors for spin-2 field, shape (npix, 3).
    legendre : numpy.ndarray
        Temporary array for Legendre polynomial computation.

    Notes
    -----
    Implements cross-correlations between temperature (spin-0) and polarization
    (spin-2) fields. The outer pixel loop uses prange for parallelism.
    """
    npix_spin0 = vec0.shape[0]
    npix_spin2 = vec2.shape[0]

    _compute_02_parallel(cl12, cl13, S_slice, vec0, vec2, npix_spin0, npix_spin2)


@njit(parallel=True)
def _compute_02_parallel(cl12, cl13, S_slice, vec0, vec2, npix_spin0, npix_spin2):
    """Parallel pixel loop for spin-0 x spin-2 signal matrix."""
    n_ell = len(cl12)
    for i in prange(npix_spin0):
        leg = np.empty(n_ell, dtype=np.float64)
        for j in range(npix_spin2):
            x = (
                vec2[j, 0] * vec0[i, 0]
                + vec2[j, 1] * vec0[i, 1]
                + vec2[j, 2] * vec0[i, 2]
            )
            legendre_02(x, leg)
            tq = np.float64(0.0)
            tu = np.float64(0.0)
            for ell in range(2, n_ell):
                tq -= cl12[ell] * leg[ell]
                tu -= cl13[ell] * leg[ell]
            ang1, _ = get_rotation_angle(vec2[j], vec0[i])
            cos1 = np.cos(ang1)
            sin1 = np.sin(ang1)
            S_slice[j, i] = tq * cos1 - tu * sin1
            S_slice[j + npix_spin2, i] = tq * sin1 + tu * cos1


def compute_signal_matrix(
    S,
    lmax,
    fields: FieldCollection,
):
    """
    Build the full signal covariance matrix for cosmological fields.

    Parameters
    ----------
    S : numpy.ndarray
        2D array to store the signal covariance matrix.
    lmax : int
        Maximum multipole for power spectrum computations.
    fields : FieldCollection
        Collection of cosmological fields with power spectra and pointing vectors.

    Notes
    -----
    Constructs the complete pixel-space signal covariance matrix by combining
    contributions from all field pairs. Handles different spin combinations:
    - Spin-0 x Spin-0: Temperature-like correlations
    - Spin-2 x Spin-2: Polarization-like correlations
    - Spin-0 x Spin-2: Temperature-polarization cross-correlations

    The matrix structure accounts for proper field ordering and spin weights.
    Cross-correlations between different spin-2 fields are not yet implemented.

    Raises
    ------
    NotImplementedError
        If cross-correlation between different spin-2 fields is requested.
    """
    spins = fields.spin
    npixs = [field.n_active[0] for field in fields.fields]  # per field, like spins

    row_offset = 0
    for i, (npix_i, spin_i) in enumerate(zip(npixs, spins)):
        lf_i = fields.fields[i]
        nrow = 2 * npix_i if spin_i == 2 else npix_i
        col_offset = 0
        for j, (npix_j, spin_j) in enumerate(zip(npixs, spins)):
            ncol = 2 * npix_j if spin_j == 2 else npix_j
            if j < i:
                col_offset += ncol
                continue
            lf_j = fields.fields[j]
            legendre = np.empty(lmax + 1, dtype=np.float64)
            if spin_i == 0 and spin_j == 0:
                if i == j:
                    compute_00_contribution(
                        fields.get_cls(i, j, 0),
                        S[row_offset : row_offset + nrow, col_offset : col_offset + ncol],
                        lf_i.point_vectors[:, :],
                        lf_j.point_vectors[:, :],
                        legendre,
                        mode=0,
                    )
                else:
                    compute_00_contribution(
                        fields.get_cls(i, j, 0),
                        S[col_offset : col_offset + ncol, row_offset : row_offset + nrow],
                        lf_j.point_vectors[:, :],
                        lf_i.point_vectors[:, :],
                        legendre,
                        mode=1,
                    )
            elif spin_i == 2 and spin_j == 2:
                if i == j:
                    cl11 = fields.get_cls(i, i, 0)
                    cl22 = fields.get_cls(i, i, 1)
                    cl12 = fields.get_cls(i, i, 2)
                else:
                    raise NotImplementedError(
                        "Cross-correlation for spin-2 fields not implemented yet."
                    )
                f1 = np.empty(lmax + 1, dtype=np.float64)
                f2 = np.empty(lmax + 1, dtype=np.float64)
                compute_22_contribution(
                    cl11,
                    cl22,
                    cl12,
                    S[col_offset : col_offset + ncol, row_offset : row_offset + nrow],
                    lf_i.point_vectors[:, :],
                    lf_j.point_vectors[:, :],
                    legendre,
                    f1,
                    f2,
                )
            elif (spin_i, spin_j) in ((0, 2), (2, 0)):
                cl12 = fields.get_cls(min(i, j), max(i, j), 0)
                cl13 = fields.get_cls(min(i, j), max(i, j), 1)
                if spin_i == 0:
                    compute_02_contribution(
                        cl12,
                        cl13,
                        S[col_offset : col_offset + ncol, row_offset : row_offset + nrow],
                        lf_i.point_vectors[:, :],
                        lf_j.point_vectors[:, :],
                        legendre,
                    )
                else:
                    # The kernel fills (spin 2, spin 0); only the lower block,
                    # its transpose here, survives _copy_lower_to_upper.
                    compute_02_contribution(
                        cl12,
                        cl13,
                        S[
                            col_offset : col_offset + ncol, row_offset : row_offset + nrow
                        ].T,
                        lf_j.point_vectors[:, :],
                        lf_i.point_vectors[:, :],
                        legendre,
                    )
            col_offset += ncol
        row_offset += nrow
    _copy_lower_to_upper(S)


def signal_matrix(fields: FieldCollection, lmax, pixel_filter=None):
    """
    Allocate and fill the pixel-space signal covariance, optionally restricted.

    The one place that sizes ``S``. Callers used to allocate with
    ``zeros_like(noise_cov1)``, which is the restricted ``(r, r)`` buffer under
    a filter while :func:`compute_signal_matrix` fills ``(n, n)`` by field pixel
    counts and hands the slices to a bounds-unchecked kernel.

    Parameters
    ----------
    fields : FieldCollection
        Fields carrying the pointings and the currently-set spectra. Sizes the
        matrix through ``fields.total_active_pixels``.
    lmax : int
        Maximum multipole of the signal sum.
    pixel_filter : Filter or None
        When given, the filled matrix is returned restricted to the filter's
        range, ``Σ Wᵀ S W Σ``, shape ``(rank, rank)``. Same name and same
        object as the ``pixel_filter=`` kwarg on ``Fisher``, ``Spectra`` and
        ``PICSLike``.

    Returns
    -------
    numpy.ndarray
        Fortran-ordered symmetric matrix, ``(n, n)`` or ``(rank, rank)``.
    """
    n = fields.total_active_pixels
    S = np.asfortranarray(np.zeros((n, n), dtype=np.float64))
    compute_signal_matrix(S=S, lmax=lmax, fields=fields)
    if pixel_filter is None:
        return S
    return restrict(S, pixel_filter.W, pixel_filter.scaling)


@njit(cache=True)
def derivative_step_00(S_slice, vec1, vec2, current_ell, legendre, mode):
    """
    Compute derivative step for spin-0 x spin-0 field correlations.

    Parameters
    ----------
    S_slice : numpy.ndarray
        2D array slice to store derivative contributions.
    vec1, vec2 : numpy.ndarray
        3D pointing vectors for the two fields.
    current_ell : int
        Current multipole moment for the derivative calculation.
    legendre : numpy.ndarray
        Temporary array for Legendre polynomial computation.
    mode : int
        Computation mode (0 for symmetric, 1 for general).

    Notes
    -----
    Computes the derivative of the signal matrix with respect to power spectrum
    parameters for scalar field correlations. Used in Fisher matrix calculations.
    """
    npix = S_slice.shape[0]
    if mode == 0:
        legendre_00(1.0, legendre)
        for i in range(npix):
            S_slice[i, i] = legendre[current_ell]

        for i in range(npix):
            for j in range(i + 1, npix):
                legendre_00(vec1[j] @ vec2[i].T, legendre)
                S_slice[j, i] = legendre[current_ell]

        for i in range(S_slice.shape[0]):
            for j in range(i + 1, S_slice.shape[0]):
                S_slice[i, j] = S_slice[j, i]

    elif mode == 1:
        for i in range(npix):
            for j in range(npix):
                legendre_00(vec1[j] @ vec2[i].T, legendre)
                S_slice[j, i] = legendre[current_ell]


@njit(cache=True)
def derivative_step_02(S_slice, vec0, vec2, current_ell, mode, legendre):
    """
    Compute derivative step for spin-0 x spin-2 field correlations.

    Parameters
    ----------
    S_slice : numpy.ndarray
        2D array slice to store derivative contributions.
    vec0 : numpy.ndarray
        3D pointing vectors for the spin-0 field.
    vec2 : numpy.ndarray
        3D pointing vectors for the spin-2 field.
    current_ell : int
        Current multipole moment for the derivative calculation.
    mode : int
        Computation mode (0 for T-Q, 1 for T-U correlations).
    legendre : numpy.ndarray
        Temporary array for Legendre polynomial computation.

    Notes
    -----
    Computes derivatives for temperature-polarization cross-correlations.
    Handles coordinate rotations and mode-dependent sign conventions.
    Used in Fisher matrix calculations for cross-spectrum parameters.
    """
    npix_spin0 = vec0.shape[0]
    npix_spin2 = vec2.shape[0]

    for i in range(npix_spin0):
        for j in range(npix_spin2):
            legendre_02(vec2[j] @ vec0[i].T, legendre)

            ang1, _ = get_rotation_angle(vec2[j], vec0[i])
            cos1 = np.cos(ang1)
            sin1 = np.sin(ang1)

            if mode == 0:
                S_slice[j, i] = -legendre[current_ell] * cos1
                S_slice[j + npix_spin2, i] = -legendre[current_ell] * sin1
            else:
                S_slice[j, i] = legendre[current_ell] * sin1
                S_slice[j + npix_spin2, i] = -legendre[current_ell] * cos1


@njit(cache=True)
def derivative_step_22(S_slice, vec1, vec2, current_ell, mode, legendre, f1, f2):
    """
    Compute derivative step for spin-2 x spin-2 field correlations.

    Parameters
    ----------
    S_slice : numpy.ndarray
        2D array slice to store derivative contributions.
    vec1, vec2 : numpy.ndarray
        3D pointing vectors for the two spin-2 fields.
    current_ell : int
        Current multipole moment for the derivative calculation.
    mode : int
        Polarization mode (0 for EE, 1 for BB, 2 for EB).
    legendre : numpy.ndarray
        Temporary array for Legendre polynomial computation.
    f1, f2 : numpy.ndarray
        Temporary arrays for spin-2 harmonic functions.

    Notes
    -----
    Computes derivatives for polarization-polarization correlations including
    proper E/B mode decomposition and coordinate rotations. Handles the three
    independent polarization power spectra: EE, BB, and EB.
    """
    npix = S_slice.shape[0] // 2

    legendre_22(1.0, legendre, f1, f2)

    if mode == 0:  # such as EE
        qq = f1[current_ell]
        uu = -f2[current_ell]
        qu = 0.0
    elif mode == 1:  # such as BB
        qq = -f2[current_ell]
        uu = f1[current_ell]
        qu = 0.0
    elif mode == 2:  # such as EB
        qq = 0.0
        uu = 0.0
        qu = f1[current_ell] + f2[current_ell]

    for i in range(npix):
        S_slice[i, i] = qq
        S_slice[i + npix, i] = qu
    for i in range(npix, npix * 2):
        S_slice[i, i] = uu

    for i in range(npix):
        for j in range(i + 1, npix):
            legendre_22(vec1[j] @ vec2[i].T, legendre, f1, f2)
            if mode == 0:  # such as EE
                qq = f1[current_ell]
                uu = -f2[current_ell]
                qu = 0.0
            elif mode == 1:  # such as BB
                qq = -f2[current_ell]
                uu = f1[current_ell]
                qu = 0.0
            elif mode == 2:  # such as EB
                qq = 0.0
                uu = 0.0
                qu = f1[current_ell] + f2[current_ell]

            ang1, ang2 = get_rotation_angle(vec1[j], vec2[i])
            c1 = np.cos(ang1)
            c2 = np.cos(ang2)
            s1 = -np.sin(ang1)
            s2 = -np.sin(ang2)
            c1c2 = c1 * c2
            s1s2 = s1 * s2
            c1s2 = c1 * s2
            s1c2 = s1 * c2

            S_slice[j, i] = qq * c1c2 + uu * s1s2 + qu * (c1s2 + s1c2)
            S_slice[j + npix, i + npix] = qq * s1s2 + uu * c1c2 - qu * (c1s2 + s1c2)
            S_slice[j + npix, i] = -qq * s1c2 + uu * c1s2 + qu * (c1c2 - s1s2)
            S_slice[i + npix, j] = -qq * c1s2 + uu * s1c2 + qu * (c1c2 - s1s2)

    for i in range(S_slice.shape[0]):
        for j in range(i + 1, S_slice.shape[0]):
            S_slice[i, j] = S_slice[j, i]


def do_derivative_step(S, spectrum, current_ell, fields: FieldCollection):
    """
    Execute derivative step for Fisher matrix calculations.

    Parameters
    ----------
    S : numpy.ndarray
        2D signal matrix to fill with derivative contributions.
    spectrum : int
        Index of the power spectrum being differentiated.
    current_ell : int
        Current multipole moment for the derivative calculation.
    fields : FieldCollection
        Collection of cosmological fields with power spectra and metadata.

    Notes
    -----
    Orchestrates the computation of signal matrix derivatives with respect to
    power spectrum parameters. Determines the appropriate field combinations
    and calls the corresponding derivative functions based on spin values.

    Used in Fisher matrix calculations to compute parameter sensitivities.
    The function handles different field types and cross-correlations automatically.

    The legacy signature was ``(S, spectrum, npixs, spins, current_ell, fields)``.
    ``npixs`` and ``spins`` were always overwritten from ``fields`` on entry, so
    they never affected the result; they are **removed, not deprecated**. A stale
    call raises ``TypeError`` naming the arity — the language delivers the
    no-silent-breakage policy for free (ADR-0018).
    """
    spins = fields.spin
    npixs = [field.n_active[0] for field in fields.fields]  # per field, like spins
    label = fields.spectra_labels[spectrum]

    S.fill(0.0)

    for idx, field in enumerate(fields.fields):
        if label[0] in field.maps_label:
            idx_i = idx
            spin_i = field.spin
            npix_i = field.n_active[0]
            point_vectors_i = field.point_vectors
            break
    for idx, field in enumerate(fields.fields):
        if label[1] in field.maps_label:
            idx_j = idx
            spin_j = field.spin
            npix_j = field.n_active[0]
            point_vectors_j = field.point_vectors
            break

    if spin_i == 0 and spin_j == 0:
        if idx_i == idx_j:
            mode = 0
        else:
            mode = 1
    elif spin_i == 2 and spin_j == 2:
        if label[0] == label[1]:
            mode = np.where(np.array(fields.fields[idx_j].maps_label) == label[0])[0][0]
        else:
            mode = 2
    elif (spin_i, spin_j) in [(0, 2), (2, 0)]:
        combined_labels = [
            a + b
            for a in fields.fields[idx_i].maps_label
            for b in fields.fields[idx_j].maps_label
        ]
        mode = np.where(np.array(combined_labels) == label)[0][0]

    row_offset = sum(2 * n if s == 2 else n for n, s in zip(npixs[:idx_i], spins[:idx_i]))
    col_offset = sum(2 * n if s == 2 else n for n, s in zip(npixs[:idx_j], spins[:idx_j]))
    nrow = 2 * npix_i if spin_i == 2 else npix_i
    ncol = 2 * npix_j if spin_j == 2 else npix_j

    block = S[col_offset : col_offset + ncol, row_offset : row_offset + nrow]
    legendre = np.empty(current_ell + 1)

    if spin_i == 0 and spin_j == 0:
        derivative_step_00(
            block,
            point_vectors_i,
            point_vectors_j,
            current_ell,
            legendre,
            mode,
        )
        if mode == 1:
            S[row_offset : row_offset + nrow, col_offset : col_offset + ncol] = S[
                col_offset : col_offset + ncol, row_offset : row_offset + nrow
            ].T
    elif (spin_i, spin_j) in [(0, 2), (2, 0)]:
        # The kernel fills (spin 2, spin 0).
        derivative_step_02(
            block if spin_i == 0 else block.T,
            point_vectors_i if spin_i == 0 else point_vectors_j,
            point_vectors_j if spin_i == 0 else point_vectors_i,
            current_ell,
            mode,
            legendre,
        )
        S[row_offset : row_offset + nrow, col_offset : col_offset + ncol] = S[
            col_offset : col_offset + ncol, row_offset : row_offset + nrow
        ].T
    elif spin_i == 2 and spin_j == 2:
        f1 = np.empty(current_ell + 1)
        f2 = np.empty(current_ell + 1)
        derivative_step_22(
            block,
            point_vectors_i,
            point_vectors_j,
            current_ell,
            mode,
            legendre,
            f1,
            f2,
        )
