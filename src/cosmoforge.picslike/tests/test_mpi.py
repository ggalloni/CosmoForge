"""MPI smoke test for PICSLike pipeline.

Run under ``mpirun -n 2 uv run pytest test_mpi.py`` to exercise the
broadcast and shared-memory paths.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmocore._mpi import MPI
from picslike import PICSLike


@pytest.fixture
def comm():
    return MPI.COMM_WORLD


def test_picslike_pipeline_under_mpi(comm, fast_config_path):
    """PICSLike.run() exercises point_vectors + maps shared-memory broadcast."""
    pl = PICSLike(fast_config_path)
    pl.run()

    if comm.Get_rank() == 0:
        result = pl.likelihood_result
        assert result is not None
        assert np.all(np.isfinite(result.log_likelihood_values))
        assert np.all(np.isfinite(result.chi_squared_values))

        # Points are dealt round-robin, so a plain concatenation of the
        # gathered blocks would attach values to the wrong points.
        expected = np.array(
            [pl._compute_likelihood_point(p) for p in pl.parameter_grid.grid_points]
        )
        chi2 = np.array([r.chi_squared_values for r in pl.simulation_results]).T
        log_like = np.array([r.log_likelihood_values for r in pl.simulation_results]).T
        np.testing.assert_allclose(chi2, expected[:, 0], rtol=1e-12)
        np.testing.assert_allclose(log_like, expected[:, 1], rtol=1e-12)


def test_broadcast_drops_stale_smw_cache(fast_config_path):
    """The broadcast is the worker ranks' only SMW-cache invalidation point.

    ``setup_maps`` and ``setup_computation_basis`` — the two invalidation sites
    on rank 0 — are both rank-0 only inside ``run()``. Workers populate the
    cache during ``compute()`` and receive their basis and maps here, so a
    broadcast that left the cache standing would pair a projection from the
    previous basis with the new one.
    """
    pl = PICSLike(fast_config_path)
    pl.run()

    pl._smw_data_cache = ("stale", "stale", "stale")
    pl._broadcast_variables()

    assert pl._smw_data_cache is None


@pytest.mark.parametrize("basis", [False, {"method": "pixel"}])
def test_filtered_likelihood_under_mpi(comm, fast_config_path, basis):
    """The worker ranks evaluate the grid in the filter's range (ADR-0020).

    The filter is built on rank 0 only and workers pass ``None``, the pattern
    that keeps one copy of ``W`` per node. The pixel basis is broadcast by
    pickle without its filter, so workers must re-attach the shared one.
    """
    import healpy as hp
    import yaml

    from cosmocore.filters import harmonic_deprojection

    with open(fast_config_path) as f:
        config = yaml.safe_load(f)
    m = np.asarray(hp.read_map(config["maskfile"]), float)
    mask = np.repeat(m[:, None], len(config["physical_labels"]), axis=1)
    projector = (
        harmonic_deprojection(mask=mask, spins=[0, 2], ells=[2, 3], slot="E")
        if comm.Get_rank() == 0
        else None
    )

    pl = PICSLike(fast_config_path, basis=basis, mask=mask, pixel_filter=projector)
    pl.run()

    assert pl.pixel_filter is not None
    assert pl.pixel_filter.U is pl.pixel_filter.W
    if basis:
        assert pl.basis_manager._pixel_filter is pl.pixel_filter

    if comm.Get_rank() == 0:
        assert pl.pixel_filter.rank == projector.rank
        expected = np.array(
            [pl._compute_likelihood_point(p) for p in pl.parameter_grid.grid_points]
        )
        chi2 = np.array([r.chi_squared_values for r in pl.simulation_results]).T
        log_like = np.array([r.log_likelihood_values for r in pl.simulation_results]).T
        np.testing.assert_allclose(chi2, expected[:, 0], rtol=1e-12)
        np.testing.assert_allclose(log_like, expected[:, 1], rtol=1e-12)


@pytest.mark.parametrize("basis", [False, {"method": "pixel"}, {"method": "harmonic"}])
def test_signal_operator_likelihood_under_mpi(comm, fast_config_path, basis):
    """Workers use rank 0's operator, here one reading outside the mask (ADR-0023)."""
    import healpy as hp

    npix = hp.nside2npix(4)
    z = np.abs(hp.pix2vec(4, np.arange(npix))[2])
    mask = np.repeat((z > 0.3).astype(float)[:, None], 3, axis=1)
    A = np.eye(3 * npix)[np.flatnonzero(mask.T.ravel())]
    A = A + 1e-3 * np.random.default_rng(7).standard_normal(A.shape)
    operator = A if comm.Get_rank() == 0 else None

    pl = PICSLike(fast_config_path, basis=basis, mask=mask, signal_operator=operator)
    pl.run()
    np.testing.assert_array_equal(pl.signal_operator, A)

    if comm.Get_rank() == 0:
        expected = np.array(
            [pl._compute_likelihood_point(p)[1] for p in pl.parameter_grid.grid_points]
        )
        log_like = np.array([r.log_likelihood_values for r in pl.simulation_results]).T
        np.testing.assert_allclose(log_like, expected, rtol=1e-12)
