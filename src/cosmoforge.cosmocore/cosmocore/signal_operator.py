"""
Pixel-space operator on the sky signal (ADR-0023).

The data are ``d = F (A s + n)``: ``signal_operator`` ``A`` acts on the
beam-smoothed sky, ``pixel_filter`` ``F`` on signal and noise together.
"""

from __future__ import annotations

import copy
from typing import NamedTuple

import healpy as hp
import numpy as np

from .signal_kernels import compute_pointings


class SignalMap(NamedTuple):
    """``A`` then ``F`` as one map ``x → Wᵀ x``, passed where a ``Filter`` goes."""

    W: np.ndarray
    n_pixels: int
    rank: int
    scaling: None = None


def signal_map(operator: np.ndarray, pixel_filter=None) -> SignalMap:
    """Compose ``operator`` with the filter that acts after it."""
    W = operator.T
    if pixel_filter is not None:
        W = W @ pixel_filter.W
        if pixel_filter.scaling is not None:
            W *= pixel_filter.scaling
    return SignalMap(W, *W.shape)


def full_sky_source(operator: np.ndarray, collection, params) -> tuple:
    """``(collection, theta, phi)`` over the full-sky pixels ``operator`` reads.

    ``operator`` has ``n_maps * 12 * nside_src**2`` columns, with
    ``nside_src >= params.nside``. The collection is a shallow copy: spectra and
    beams stay shared with the original.
    """
    n_maps = sum(field.n_components for field in collection.fields)
    npix, remainder = divmod(operator.shape[1], n_maps)
    if remainder or not hp.isnpixok(npix) or hp.npix2nside(npix) < params.nside:
        raise ValueError(
            f"signal_operator has {operator.shape[1]} columns, expected one per "
            f"active pixel ({collection.total_active_pixels}) or full-sky maps "
            f"({n_maps} * 12 * nside_src**2, nside_src >= {params.nside})"
        )
    pixels = np.arange(npix)
    vectors, theta, phi = compute_pointings(
        hp.npix2nside(npix), [pixels] * len(collection.fields), params.ordering
    )
    source = copy.copy(collection)
    source.fields = [copy.copy(field) for field in collection.fields]
    for field, v in zip(source.fields, vectors):
        field._active_pixels = pixels
        field._point_vectors = v
    return source, theta, phi
