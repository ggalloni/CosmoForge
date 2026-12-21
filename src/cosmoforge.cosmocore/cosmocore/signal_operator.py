"""
Pixel-space operator on the sky signal (ADR-0023).

The data are ``d = F (A s + n)``: the ``signal_operator`` ``A`` acts on the
beam-smoothed sky, the ``pixel_filter`` ``F`` on signal and noise together. The
two therefore reach the signal as one map, ``G = Uᵀ F A``, and this module
builds it in the shape the filter seams of ADR-0020 already consume.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import healpy as hp
import numpy as np

from .signal_kernels import compute_pointings


@dataclass(frozen=True, eq=False)
class SignalMap:
    """What the signal goes through, ``x → Wᵀ x``, read like a ``Filter``.

    ``W`` is ``Gᵀ``, shape ``(n_pixels, rank)``: ``n_pixels`` source pixels in,
    ``rank`` working coordinates out. Unlike a filter's, its columns are not
    orthonormal; any graded scaling is already folded in.
    """

    W: np.ndarray
    scaling = None
    is_projector = True

    @property
    def n_pixels(self) -> int:
        return self.W.shape[0]

    @property
    def rank(self) -> int:
        return self.W.shape[1]


def signal_map(operator: np.ndarray, pixel_filter=None) -> SignalMap:
    """Compose ``operator`` with the filter that acts after it."""
    W = operator.T
    if pixel_filter is not None:
        # shortcut: under MPI every rank holds this product; share it per node if
        # a filtered run with an operator hits the memory limit.
        W = W @ pixel_filter.W
        if not pixel_filter.is_projector:
            W = W * pixel_filter.sigma
    return SignalMap(W)


def source_nside(operator: np.ndarray, n_active: int, n_maps: int, nside: int):
    """Validate ``operator`` and return its source ``nside``.

    ``None`` means a square operator, which reads the active pixels. Otherwise
    the columns are full-sky maps, ``n_maps * 12 * nside_src**2`` of them with
    ``nside_src >= nside``.
    """
    if operator.ndim != 2 or operator.shape[0] != n_active:
        raise ValueError(
            f"signal_operator has shape {operator.shape}, expected {n_active} rows "
            "(one per active pixel) and a column per source pixel"
        )
    if not np.all(np.isfinite(operator)):
        raise ValueError("signal_operator has non-finite entries")
    n_source = operator.shape[1]
    if n_source == n_active:
        return None
    npix, remainder = divmod(n_source, n_maps)
    if remainder == 0 and hp.isnpixok(npix) and hp.npix2nside(npix) >= nside:
        return hp.npix2nside(npix)
    raise ValueError(
        f"signal_operator has {n_source} columns, expected {n_active} (active "
        f"pixels) or {n_maps} * 12 * nside_src**2 (full-sky source maps, "
        f"nside_src >= {nside})"
    )


def full_sky_collection(collection, nside: int, ordering: str) -> tuple:
    """``(collection, theta, phi)`` over the full sky at ``nside``.

    A shallow copy: spectra and beams stay shared with ``collection``, so
    setting the spectra of one sets the other's.
    """
    pixels = np.arange(hp.nside2npix(nside))
    vectors, theta, phi = compute_pointings(
        nside, [pixels] * len(collection.fields), ordering
    )
    source = copy.copy(collection)
    source.fields = [copy.copy(field) for field in collection.fields]
    for field, v in zip(source.fields, vectors):
        field._active_pixels = pixels
        field._point_vectors = v
    return source, theta, phi
