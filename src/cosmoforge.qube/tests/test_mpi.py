"""MPI smoke tests for qube pipelines.

Run under ``mpirun -n 2 uv run pytest test_mpi.py`` to exercise the
size>1 broadcast and shared-memory paths. Under single-rank
invocation these still run and validate the serial path.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from cosmocore._mpi import MPI
from qube import Fisher, Spectra


@pytest.fixture
def comm():
    return MPI.COMM_WORLD


def test_fisher_pipeline_under_mpi(comm, local_path, config_resolver):
    """Fisher.run() must complete on every rank and match the serial reference."""
    config_file = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config_file)
    fisher.run()
    os.unlink(config_file)

    if comm.Get_rank() == 0:
        assert fisher.fisher is not None
        ref_path = os.path.join(
            local_path, "tests", "data", "nside4", "T", "ref_fisher.dat"
        )
        ref = np.loadtxt(ref_path, dtype=np.float64)
        beam = fisher.beam_smoothing
        fisher_raw = fisher.fisher / np.outer(beam, beam)
        np.testing.assert_allclose(fisher_raw, ref, atol=1e-3, rtol=1e-5)


def test_spectra_pipeline_under_mpi(comm, config_resolver):
    """Spectra.run() exercises the point_vectors shared-memory broadcast."""
    config_file_f = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config_file_f)
    fisher.run()
    os.unlink(config_file_f)

    config_file_s = config_resolver("tests/data/nside4/T/config.yaml")
    qml = Spectra(config_file_s, fisher=fisher)
    qml.run()
    os.unlink(config_file_s)

    if comm.Get_rank() == 0:
        ps = qml.get_power_spectra()
        assert ps is not None
        assert np.all(np.isfinite(ps))


def test_cross_spectra_under_mpi(comm, config_resolver):
    """do_cross=true exercises the maps2 / noise_cov2 broadcast paths."""
    config_file_f = config_resolver("tests/data/nside4/QU/cross_config.yaml")
    fisher = Fisher(config_file_f)
    fisher.run()
    os.unlink(config_file_f)

    config_file_s = config_resolver("tests/data/nside4/QU/cross_config.yaml")
    qml = Spectra(config_file_s, fisher=fisher)
    qml.run()
    os.unlink(config_file_s)

    if comm.Get_rank() == 0:
        ps = qml.get_power_spectra()
        assert ps is not None
        assert np.all(np.isfinite(ps))


def test_bandpower_window_collective(comm, config_resolver):
    """get_bandpower_window_function must not deadlock and returns rank-0-only."""
    config_file = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config_file)
    fisher.run()
    os.unlink(config_file)

    W = fisher.get_bandpower_window_function()

    if comm.Get_rank() == 0:
        assert W is not None
        assert W.ndim == 2
        assert np.all(np.isfinite(W))
    else:
        assert W is None


def test_effective_ells_collective(comm, config_resolver):
    """get_effective_ells must enter the collective per-ℓ Fisher on every rank.

    A ``if rank != 0: return`` in front of the collective would hang the
    workers inside _compute_per_ell_fisher (ADR-0019). Calling it on all ranks
    must complete; rank 0 returns the centroid, workers return None.
    """
    from cosmocore import Bins

    config_file = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config_file)
    fisher.set_binning(Bins.fromdeltal(2, 8, 3))
    fisher.run()
    os.unlink(config_file)

    ell_eff = fisher.get_effective_ells()

    if comm.Get_rank() == 0:
        assert ell_eff is not None
        assert np.all(np.isfinite(ell_eff))
    else:
        assert ell_eff is None


def _qu_mask(local_path):
    import healpy as hp

    path = os.path.join(local_path, "tests", "data", "nside4", "QU", "mask.fits")
    return np.repeat(np.asarray(hp.read_map(path), float)[:, None], 2, axis=1)


def test_pixel_filter_survives_the_shared_memory_broadcast(
    comm, local_path, config_resolver
):
    """``W`` travels through ``_shared_array``, never as a pickle (ADR-0020).

    Every rank must end holding the same factors, and a projector's ``U`` must
    still *be* its ``W``: raw and pre-filtered inputs land in identical
    coordinates only while that identity holds.
    """
    from cosmocore.filters import harmonic_deprojection

    mask = _qu_mask(local_path)
    projector = harmonic_deprojection(mask=mask, spins=[2], ells=[2, 3], slot="E")

    config_file = config_resolver("tests/data/nside4/QU/config.yaml")
    fisher = Fisher(config_file, basis=False, mask=mask, pixel_filter=projector)
    fisher.run()
    os.unlink(config_file)

    f = fisher.pixel_filter
    assert f is not None
    assert f.W.shape == (projector.n_pixels, projector.rank)
    assert f.U is f.W
    assert f.rank == projector.rank
    assert f.fingerprint == projector.fingerprint

    checksums = comm.allgather((float(f.W.sum()), float(np.abs(f.W).sum())))
    assert len(set(checksums)) == 1


def test_filtered_spectra_under_mpi(comm, local_path, config_resolver):
    """The worker ranks estimate from restricted maps and derivatives."""
    from cosmocore.filters import harmonic_deprojection

    mask = _qu_mask(local_path)
    projector = harmonic_deprojection(mask=mask, spins=[2], ells=[2, 3], slot="E")

    config_file_f = config_resolver("tests/data/nside4/QU/config.yaml")
    fisher = Fisher(config_file_f, basis=False, mask=mask, pixel_filter=projector)
    fisher.run()
    os.unlink(config_file_f)

    config_file_s = config_resolver("tests/data/nside4/QU/config.yaml")
    qml = Spectra(config_file_s, fisher=fisher)
    qml.run()
    os.unlink(config_file_s)

    assert qml.pixel_filter is not None
    assert qml.pixel_filter.U is qml.pixel_filter.W

    if comm.Get_rank() == 0:
        # The filter empties bins, so only the convolved output exists (#105).
        y, _, _ = qml.get_power_spectra(mode="convolved")
        assert np.all(np.isfinite(y))
        with pytest.raises(ValueError, match="near-empty bins"):
            qml.get_power_spectra()


def test_filtered_paths_agree_under_mpi(comm, local_path, config_resolver):
    """Traditional and pixel paths give one filtered answer on every rank count.

    The two paths agree serially to machine precision, so a worker rank that
    lost or mis-attached its filter on either path shows up as a disagreement.
    The filter is built on rank 0 only, and the same object is handed to both
    ``Fisher`` and ``Spectra``, which must accept it although ``Fisher.run()``
    has replaced its own copy with a node-shared one.
    """
    from cosmocore.filters import harmonic_deprojection

    mask = _qu_mask(local_path)
    projector = (
        harmonic_deprojection(mask=mask, spins=[2], ells=[2, 3], slot="E")
        if comm.Get_rank() == 0
        else None
    )

    results = []
    for basis in (False, {"method": "pixel"}):
        config_file_f = config_resolver("tests/data/nside4/QU/config.yaml")
        fisher = Fisher(config_file_f, basis=basis, mask=mask, pixel_filter=projector)
        fisher.run()
        os.unlink(config_file_f)
        if basis:
            assert fisher.basis_manager._pixel_filter is fisher.pixel_filter

        config_file_s = config_resolver("tests/data/nside4/QU/config.yaml")
        qml = Spectra(config_file_s, fisher=fisher, pixel_filter=projector)
        qml.run()
        os.unlink(config_file_s)

        if comm.Get_rank() == 0:
            y = qml.get_power_spectra(mode="convolved")[0]
            results.append((fisher.fisher.copy(), np.array(y)))

    if comm.Get_rank() == 0:
        (fisher_trad, y_trad), (fisher_pix, y_pix) = results
        # Deprojecting E at l = 2, 3 empties the EE and EB bins there, so the
        # Fisher is singular and F^-1 y is undefined. The paths are compared on
        # F and on the raw y, which carry a lost or mis-attached filter without
        # an inversion: serially they agree to ~1e-16 of the largest element,
        # and a worker that lost its filter would be off at order one.
        np.testing.assert_allclose(
            fisher_pix, fisher_trad, rtol=0, atol=1e-12 * np.abs(fisher_trad).max()
        )
        np.testing.assert_allclose(
            y_pix, y_trad, rtol=0, atol=1e-10 * np.abs(y_trad).max()
        )


def test_signal_operator_paths_agree_under_mpi(comm, local_path, config_resolver):
    """The operator is given on rank 0 only; workers get the shared copy (ADR-0023).

    A square operator on a full-sky run is also a wide one, so the traditional
    and pixel paths cover both the source geometry and the basis re-attachment.
    """
    mask = _qu_mask(local_path)
    n = int(mask.sum())
    A = np.eye(n) + 1e-3 * np.random.default_rng(7).standard_normal((n, n))
    results = []
    for basis in (False, {"method": "pixel"}):
        config_file = config_resolver("tests/data/nside4/QU/config.yaml")
        operator = A if comm.Get_rank() == 0 else None
        kwargs = {"basis": basis, "mask": mask, "signal_operator": operator}
        fisher = Fisher(config_file, **kwargs)
        fisher.run()
        # Handed over, and through the Fisher that Spectra builds itself.
        for qml in (Spectra(config_file, fisher=fisher), Spectra(config_file, **kwargs)):
            qml.run()
            np.testing.assert_array_equal(qml.signal_operator, A)
            results.append((fisher.fisher, qml.qml_results))
        os.unlink(config_file)

    if comm.Get_rank() == 0:
        F, y = results[0]
        sigma = np.sqrt(np.diag(F))
        for F_other, y_other in results[1:]:
            assert np.max(np.abs(F - F_other) / np.outer(sigma, sigma)) < 1e-8
            assert np.max(np.abs(y - y_other) / sigma) < 1e-8


@pytest.mark.parametrize("basis", [False, {"method": "harmonic"}, {"method": "pixel"}])
def test_iterate_fiducial_under_mpi(comm, config_resolver, basis):
    """A changed fiducial must reach every rank's covariance, F and spectra."""
    config_file = config_resolver("tests/data/nside4/T/config.yaml")
    fisher = Fisher(config_file, basis=basis)
    fisher.run()
    qml = Spectra(config_file, fisher=fisher)
    qml.run()
    os.unlink(config_file)

    root = comm.Get_rank() == 0
    F, y = fisher.fisher, qml.qml_results
    if root:
        F, y = F.copy(), y.copy()
        start = {k: v.copy() for k, v in fisher.fiducial_spectra.items()}
    # Only rank 0's spectra are read.
    qml.set_fiducial({k: 2 * v for k, v in start.items()} if root else None)
    if root:
        assert not np.allclose(fisher.fisher, F)
    qml.set_fiducial(start if root else None)
    if root:
        np.testing.assert_allclose(fisher.fisher, F, rtol=1e-10)
        np.testing.assert_allclose(qml.qml_results, y, rtol=1e-8)
    qml.iterate_fiducial(max_iter=1, tol=np.inf)
    qml.iterate_fiducial(lambda spectra: spectra.fiducial_spectra)
    with pytest.raises(KeyError, match="XX"):
        qml.set_fiducial({"XX": np.ones(20)} if root else None)


@pytest.mark.parametrize("basis", [False, {"method": "harmonic"}, {"method": "pixel"}])
def test_convolve_theory_under_mpi(comm, config_resolver, basis):
    """Rank 0 gets the bandpowers and the workers return, for both theory lengths."""
    config_file = config_resolver("tests/data/nside4/T/config.yaml")
    qml = Spectra(config_file, basis=basis)
    qml.run()
    os.unlink(config_file)
    for lmax in (qml.params.lmax, qml.fisher_instance.lmax_signal):
        theory = 1 / np.arange(1.0, lmax + 2) ** 2 if comm.Get_rank() == 0 else None
        mu = qml.convolve_theory_for_inference(theory)
        assert (mu is not None) == (comm.Get_rank() == 0)
