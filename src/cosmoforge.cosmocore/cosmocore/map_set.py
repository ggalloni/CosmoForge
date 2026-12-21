from __future__ import annotations

from enum import Enum


class MapSet(Enum):
    """One of the two inputs of a cross-spectrum (ADR-0022).

    ONE selects the map set given as ``maps1`` / ``noise_cov1``, with total
    covariance ``C₁ = S + N₁``; TWO selects ``maps2`` / ``noise_cov2``. The
    value is the kwarg suffix. For an auto-spectrum the two are the same.
    """

    ONE = 1
    TWO = 2
