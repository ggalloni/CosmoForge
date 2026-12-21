"""
Computation basis methods for CMB Fisher matrix computation.

This module provides two computation basis approaches:

1. **HarmonicBasis** (Tegmark-like): Direct transformation to harmonic space
   (n_pix → n_modes). Fast and efficient when n_modes << n_pix.

2. **PixelBasis** (Gjerløw-like): Pixel-space projector with
   eigenvalue truncation (n_pix → dim). More flexible, handles systematics
   through custom projectors.

Use **create_computation_basis** factory function to create basis instances.

Available eigenvalue bases for PixelBasis:

- **harmonic**: P_h = V^T V (pure harmonic projector)
- **noise_weighted**: P_h N^{-1} P_h (inverse noise weighting)
- **total_covariance**: P_h C^{-1} P_h where C = N + S
- **snr**: S^{1/2} N^{-1} S^{1/2} (signal-to-noise ratio)

References
----------
.. [1] Tegmark, M. "How to measure CMB power spectra without losing information"
   Phys. Rev. D 55, 5895 (1997)
.. [2] Gjerløw, E. et al. "Component separation for the CMB with a
   low-resolution analysis" A&A 629, A51 (2019)
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np

from ..signal_operator import SignalMap
from .base import BasisPrepared, ComputationBasis
from .harmonic import HarmonicBasis
from .harmonic_basis import ell_mode_index, harmonic_operator
from .healpy_alm import (
    healpy_complex_cov_to_real,
    healpy_cov_to_real,
    healpy_to_real_alm,
    mode_table,
    real_alm_to_healpy,
    real_cov_to_healpy,
    real_cov_to_healpy_complex,
)
from .pixel import COMPRESSION_TARGETS, PixelBasis

_BASIS_CLASSES: dict[str, type[ComputationBasis]] = {
    "harmonic": HarmonicBasis,
    "pixel": PixelBasis,
}


def _problem_dimensions(
    theta: np.ndarray | tuple[np.ndarray, ...],
    spins: list[int] | None,
    lmax_signal: int,
    lmax: int | None = None,
    pixel_filter=None,
) -> tuple[int, int]:
    """Compute (working_dim, n_modes) at the effective inference window upper.

    ``lmax`` is the inference-window upper bound; modes above it are absorbed
    into ``S_fixed``. Falls back to ``lmax_signal`` when no inference
    narrowing is configured.

    Under a filter the first element is the filter's rank, not the pointing
    count: the dense stages that the cost model weighs (the Cholesky of N and
    the per-bin ``C⁻¹ dC`` products) all run in the restricted space. Under a
    signal operator it stays the pointing count, because a wide operator makes
    pixel-direct build ``S`` and every ``dC`` on all the source pixels.
    """
    if isinstance(theta, np.ndarray):
        thetas = (theta,)
    else:
        thetas = tuple(theta)

    n_components = len(thetas)
    if spins is None:
        spins = [0] * n_components

    n_pix = sum(2 * len(t) if spins[i] == 2 else len(t) for i, t in enumerate(thetas))
    if pixel_filter is not None and not isinstance(pixel_filter, SignalMap):
        n_pix = pixel_filter.rank

    effective_lmax = lmax if lmax is not None else lmax_signal
    n_modes_base = (effective_lmax + 1) ** 2 - 4
    n_modes = sum(
        2 * n_modes_base if spins[i] == 2 else n_modes_base for i in range(n_components)
    )

    return n_pix, n_modes


def _auto_pick_method(
    n_pix: int, n_modes: int, lmax: int, n_bins: int
) -> tuple[str, dict, dict]:
    """Pick the cheaper basis based on a leading-order cost model.

    Two paths:

    - **Harmonic + sparse traces**: dominated by the SMW kernel Cholesky,
      cost ~ n_modes^3. Trace stage is O(lmax^4) with the sparse
      derivative representation and is essentially free in comparison.
    - **Pixel-direct**: cost ~ (n_bins + 1) * n_pix^3. The per-bin
      C_inv @ dC^b products are the bottleneck; n_bins=1 is the
      ratio-only case and binned analyses with small n_bins favour pixel.

    Returns (method, extra_kwargs, costs_dict) so callers can log the
    decision without re-deriving it.
    """
    cost_harmonic = float(n_modes) ** 3
    cost_pixel = float(n_bins + 1) * float(n_pix) ** 3
    costs = {
        "n_pix": n_pix,
        "n_modes": n_modes,
        "n_bins": n_bins,
        "cost_harmonic": cost_harmonic,
        "cost_pixel": cost_pixel,
    }
    if cost_harmonic <= cost_pixel:
        return "harmonic", {}, costs
    return "pixel", {}, costs


def create_computation_basis(
    method: str,
    N: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    lmax_signal: int,
    **kwargs,
) -> ComputationBasis:
    """
    Factory function to create the appropriate computation basis implementation.

    Parameters
    ----------
    method : str
        Computation basis method:
        - "harmonic": Tegmark-like direct harmonic transformation
        - "pixel": Gjerløw-like pixel-space projector with eigenvalue truncation
        - "auto": Pick the cheaper path using a leading-order cost model.
          Compares ~n_modes^3 (harmonic + sparse traces) vs
          ~(n_bins+1)*n_pix^3 (pixel-direct). Pass ``n_bins`` to refine
          the estimate; defaults to ``lmax-1`` (unbinned, worst case
          for pixel-direct).
    N : numpy.ndarray
        Noise covariance matrix. The basis takes ownership; the caller
        should drop its reference after construction.
    theta : numpy.ndarray
        Colatitude angles for active pixels in radians.
    phi : numpy.ndarray
        Longitude angles for active pixels in radians.
    lmax : int
        Maximum multipole for harmonic expansion.
    **kwargs
        Additional keyword arguments passed to the basis constructor
        (beam, spins, basis, C_ell, epsilon, mode_fraction, fields,
        lmin_signal, lmin, lmax, etc.). Arguments not accepted by the
        chosen class are silently ignored.

    Returns
    -------
    ComputationBasis
        Configured basis instance (not yet set up — call .setup()).
    """
    spins = kwargs.get("spins")
    lmax_b = kwargs.get("lmax")
    n_pix, n_modes = _problem_dimensions(
        theta, spins, lmax_signal, lmax_b, kwargs.get("pixel_filter")
    )
    n_bins = kwargs.pop("n_bins", None)
    if n_bins is None:
        # Worst case for pixel-direct: assume one bandpower per multipole.
        n_bins = max(lmax_signal - 1, 1)

    from ..logger import get_logger

    logger = get_logger("basis", feedback_level=4)

    if method == "auto":
        method, extra, costs = _auto_pick_method(n_pix, n_modes, lmax_signal, n_bins)
        kwargs.update(extra)
        ratio = costs["cost_pixel"] / max(costs["cost_harmonic"], 1.0)
        # Auto-selection diagnostic: debug-level so the default Core flow
        # (now defaults to method="auto") doesn't spam stderr on every run.
        logger.debug(
            f"basis 'auto' picked '{method}' "
            f"(n_pix={n_pix}, n_modes={n_modes}, n_bins={n_bins}; "
            f"cost_pixel/cost_harmonic={ratio:.2g})"
        )
    elif method == "harmonic":
        # Sparse traces make harmonic competitive even when n_pix < n_modes.
        # Only warn when the cost model also disagrees with the user's
        # explicit choice — a real action item, not a default-path notice.
        _, _, costs = _auto_pick_method(n_pix, n_modes, lmax_signal, n_bins)
        if costs["cost_pixel"] < costs["cost_harmonic"]:
            warnings.warn(
                f"harmonic basis chosen but pixel-direct estimated "
                f"~{costs['cost_harmonic'] / costs['cost_pixel']:.1f}x cheaper "
                f"(n_pix={n_pix}, n_modes={n_modes}, n_bins={n_bins}). "
                "Consider method='auto'.",
                UserWarning,
                stacklevel=2,
            )

    if method not in _BASIS_CLASSES:
        raise ValueError(
            f"Unknown computation basis method '{method}'. "
            f"Available: {list(_BASIS_CLASSES) + ['auto']}"
        )
    cls = _BASIS_CLASSES[method]
    # Filter kwargs to only those accepted by the target class
    sig = inspect.signature(cls.__init__)
    accepted = {
        p.name
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    }
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(N, theta, phi, lmax_signal, **filtered)


def __getattr__(name: str):
    """Serve the pre-1.3 spelling of the target registry for one release (ADR-0018)."""
    if name == "COMPRESSION_BASES":
        warnings.warn(
            "COMPRESSION_BASES is deprecated; use COMPRESSION_TARGETS (ADR-0018)",
            DeprecationWarning,
            stacklevel=2,
        )
        return COMPRESSION_TARGETS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ComputationBasis",
    "COMPRESSION_TARGETS",
    "HarmonicBasis",
    "PixelBasis",
    "BasisPrepared",
    "ell_mode_index",
    "harmonic_operator",
    "mode_table",
    "real_alm_to_healpy",
    "healpy_to_real_alm",
    "real_cov_to_healpy",
    "healpy_cov_to_real",
    "real_cov_to_healpy_complex",
    "healpy_complex_cov_to_real",
    "_problem_dimensions",
    "create_computation_basis",
]
