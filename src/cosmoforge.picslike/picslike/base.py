"""
Shared workflow for grid-based Gaussian likelihoods.

:class:`BaseLikelihood` owns everything that does not depend on the data
space a likelihood is evaluated in: configuration, map loading, the parameter
grid, the MPI scan, result collection and I/O. A subclass implements
:meth:`BaseLikelihood._compute_likelihood_point`; :class:`picslike.PICSLike`
is the pixel-space one.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from cosmocore import (
    Core,
    FieldCollection,
    InputParams,
    MPISharedMemoryMixin,
)
from cosmocore._mpi import MPI

from .likelihood_result import LikelihoodResult
from .parameter_grid import ParameterGrid


class BaseLikelihood(Core, MPISharedMemoryMixin):
    """
    Grid-based Gaussian likelihood, independent of the data space.

    Subclasses implement :meth:`_compute_likelihood_point`, returning the
    chi-squared and log-likelihood at one parameter point for every
    simulation, and override :meth:`_invalidate_data_cache` if they cache
    anything derived from the maps or the computation basis.

    Parameters are those of :class:`picslike.PICSLike`.
    """

    def __init__(
        self,
        params: InputParams | str | dict | None = None,
        basis: dict | str | bool | None = None,
        mask: np.ndarray | None = None,
        noise_cov1: np.ndarray | None = None,
        noise_cov2: np.ndarray | None = None,
        cls_data: dict | np.ndarray | None = None,
        fiducial_cls: dict | np.ndarray | None = None,
        beam: np.ndarray | None = None,
        maps1: np.ndarray | None = None,
        maps2: np.ndarray | None = None,
        *,
        params_file: InputParams | str | dict | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the likelihood: read the configuration and set up MPI.

        Parameters
        ----------
        params : InputParams, str or dict, optional
            Analysis configuration: an ``InputParams``, a path to a YAML
            configuration file, or a dict of parameter values.
        params_file : InputParams, str or dict, optional
            Deprecated alias for ``params`` (ADR-0018).
        basis : None, False, str or dict, optional
            Computation basis selection (ADR-0018). ``None`` (default) →
            ``method="auto"``; ``False`` → traditional pixel-space path;
            ``"auto"``/``"harmonic"``/``"pixel"`` → ``{"method": …}``; a dict is
            the only form that requests compression.
        mask : numpy.ndarray, optional
            In-memory mask injected in place of ``params.maskfile``; see
            :meth:`Core.__init__` for the contract (ADR-0017).
        noise_cov1, noise_cov2 : numpy.ndarray, optional
            In-memory noise covariances injected in place of
            ``params.covmatfile1``/``covmatfile2``; see :meth:`Core.__init__`
            for the contract (ADR-0017).
        cls_data, fiducial_cls : dict or numpy.ndarray, optional
            In-memory power spectra injected in place of
            ``params.inputclfile``/``params.fiducialfile``; see
            :meth:`Core.__init__` for the contract (ADR-0017).
        beam : numpy.ndarray, optional
            In-memory beam injected in place of ``params.beam_file``; see
            :meth:`Core.__init__` for the contract (ADR-0017).
        maps1, maps2 : numpy.ndarray, optional
            In-memory map data injected in place of
            ``params.inputmapfile1``/``inputmapfile2`` (ADR-0017). Exactly what
            :func:`read_maps` would have returned: the reduced
            ``(n_active, n_sims)`` float64 array, already calibrated. ``maps2``
            is consumed only when ``params.do_cross``.
        **kwargs : Any
            Additional arguments passed to Core.
        """
        # Initialize parent Core class
        super().__init__(
            params=self._resolve_params_alias(params, params_file),
            mask=mask,
            noise_cov1=noise_cov1,
            noise_cov2=noise_cov2,
            cls_data=cls_data,
            fiducial_cls=fiducial_cls,
            beam=beam,
            **kwargs,
        )
        # Injected map arrays (ADR-0017); consumed by setup_maps. Maps are a
        # subclass-level seam (Spectra + PICSLike), not on Core/Fisher.
        self._injected_maps1 = maps1
        self._injected_maps2 = maps2

        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        self._basis_config = self._resolve_basis_config(basis, self.params.do_cross)

        # Initialize attributes
        self.maps1 = None
        self.maps2 = None
        self.parameter_grid: ParameterGrid | None = None
        self.likelihood_result: LikelihoodResult | None = None
        self.simulation_index: int = 0  # Which simulation to use for likelihood
        self._lmax_signal = None
        self._absorb_basis_lmax_signal()
        self.fiducial_spectrum: dict | None = None

        if self.rank == 0:
            self.log(f"{type(self).__name__} initialized!")

    def _invalidate_data_cache(self) -> None:
        """Drop caches derived from the maps or the basis. No-op by default."""

    def _set_point_spectra(self, param_point: tuple) -> None:
        """Load the theory spectra of ``param_point`` and smooth them.

        Only the spectra change between grid points. The beam set up once by
        :meth:`setup_beams` is reused; rebuilding it would drop an injected beam.
        """
        spectra_dict = self.parameter_grid.get_spectrum(param_point)
        self.collection.set_cls(spectra_dict, lmax=self.lmax_signal)
        self.collection.beam_manager.apply_smoothing(
            self.collection.spectra_manager, lmax=self.lmax_signal
        )

    def _point_c_ell(self, param_point: tuple) -> dict:
        """Load ``param_point``'s spectra and return the basis ``C_ell`` input."""
        self._set_point_spectra(param_point)
        fields = self.collection.fields
        if len(fields) > 1 or any(f.spin == 2 for f in fields):
            C_ell_dict, _ = self.collection.spectra_manager.build_inputs()
            return C_ell_dict
        return {(0, 0, 0): self.collection.spectra_manager.get_cls(0, 0, 0)}

    def setup_computation_basis(self, *args, **kwargs):
        """
        Build the computation basis, dropping any cached SMW data first.

        Thin wrapper over :meth:`cosmocore.Core.setup_computation_basis` — see
        there for the parameters. The cached ``(projected1, projected2, term1)``
        are derived from the basis's noise factorisation, so they belong to a
        single basis lifetime: a rebuild on a live instance must not leave the
        next evaluation pairing a stale projection with the new kernel.
        """
        self._invalidate_data_cache()
        return super().setup_computation_basis(*args, **kwargs)

    def setup_maps(self):
        """
        Read observational map data from FITS files.

        Loads maps with proper pixel selection and field extraction.
        For cross-correlation (do_cross=True), loads both primary and secondary maps.
        Output shape: (n_active_pixels, n_simulations).

        Raises
        ------
        ValueError
            If pixel information not available (setup_geometry not called).
        FileNotFoundError
            If input map files not found.
        """
        if self.rank == 0:
            self.log("Reading maps", level=2)

            # Ensure we have pixel information
            if not hasattr(self, "npixs") or self.npixs is None:
                raise ValueError(
                    "Pixel information not available. Run setup_geometry first."
                )

            # Maps are about to be (re)loaded.
            self._invalidate_data_cache()

            # Injected maps win (ADR-0017); else read from inputmapfile*.
            ntot = sum(self.collection.n_active)
            self.maps1 = self._resolve_maps(
                self._injected_maps1, self.params.inputmapfile1, ntot
            )
            if self.params.do_cross:
                self.maps2 = self._resolve_maps(
                    self._injected_maps2, self.params.inputmapfile2, ntot
                )

            # Filter seam for d (ADR-0020).
            self.maps1 = self._restrict_maps(self.maps1)
            if self.params.do_cross:
                self.maps2 = self._restrict_maps(self.maps2)

    def set_simulation_index(self, sim_idx: int) -> None:
        """
        Set which simulation to use for likelihood computation.

        Parameters
        ----------
        sim_idx : int
            Index of the simulation to use (0-based indexing).
            Must be within the range [0, nsims-1].

        Raises
        ------
        ValueError
            If sim_idx is out of range for the available simulations.

        Notes
        -----
        In a real analysis, this would typically be 0 since you have only
        one observational dataset. For Monte Carlo studies, you might want
        to compute likelihoods for different simulations separately.
        """
        if self.maps1 is not None:
            max_sim = self.maps1.shape[1] - 1
            if sim_idx < 0 or sim_idx > max_sim:
                raise ValueError(
                    f"Simulation index {sim_idx} out of range [0, {max_sim}]"
                )

        self.simulation_index = sim_idx
        if self.rank == 0:
            self.log(f"Set simulation index to: {sim_idx}")

    def setup_parameter_grid(self) -> None:
        """Set up parameter grid from config and load associated theoretical spectra."""
        if self.rank == 0:
            self.log("Setting up parameter grid...", level=2)

        self.parameter_names = self.params.parameters.keys()

        self.parameter_ranges = {
            name: np.linspace(*self.params.parameters[name])
            for name in self.parameter_names
        }

        self.parameter_grid = ParameterGrid(
            core_params=self.params,
            parameter_ranges=self.parameter_ranges,
            root_dir=self.params.root_dir,
            root_filename=self.params.root_filename,
            lmax_signal=self.lmax_signal,
        )

        if self.rank == 0:
            total_points = self.parameter_grid.get_total_points()
            self.log(f"Parameter grid contains {total_points} points", level=2)

    def _broadcast_variables(self):
        """Broadcast essential data from master to all MPI worker processes."""
        # Workers never run setup_maps / setup_computation_basis (both are
        # rank-0 only in run()), so this is their only invalidation point: the
        # basis and maps they are about to receive replace exactly what the
        # cached projections were derived from.
        self._invalidate_data_cache()

        # Python objects (small, serialization is fine)
        self.params = self.comm.bcast(self.params if self.rank == 0 else None, root=0)
        self.collection: FieldCollection = self.comm.bcast(
            self.collection if self.rank == 0 else None, root=0
        )
        self.npixs = self.comm.bcast(self.npixs if self.rank == 0 else None, root=0)
        self.pixact = self.comm.bcast(self.pixact if self.rank == 0 else None, root=0)

        # Numpy arrays via shared memory (zero-copy, no size limits).
        # Worker ranks may not have these attributes yet, so use getattr.
        point_vectors = getattr(self, "point_vectors", None)
        n_point_vectors = self.comm.bcast(
            len(point_vectors) if self.rank == 0 and point_vectors is not None else 0,
            root=0,
        )
        self.point_vectors = tuple(
            self._shared_array(
                point_vectors[i] if self.rank == 0 and point_vectors is not None else None
            )
            for i in range(n_point_vectors)
        )
        # Computation-basis path broadcasts the basis manager; the traditional
        # path broadcasts the pixel-space noise covariance (mirrors Fisher's
        # MPI branch — the basis owns/nulls noise_cov1 on rank 0, so workers
        # must receive the basis manager instead).
        self._broadcast_pixel_filter()

        if self._basis_config is not None:
            self.basis_manager = self.comm.bcast(
                self.basis_manager if self.rank == 0 else None, root=0
            )
            self.basis_manager._pixel_filter = self.pixel_filter
        else:
            self.noise_cov1 = self._shared_array(getattr(self, "noise_cov1", None))
        self.maps1 = self._shared_array(getattr(self, "maps1", None))
        if self.params.do_cross:
            self.maps2 = self._shared_array(getattr(self, "maps2", None))

    def compute(self) -> None:
        """
        Compute likelihood across the entire parameter grid for all simulations.

        Evaluates the likelihood function at each point in the parameter grid
        for each simulation, distributing the computation across MPI processes
        for efficiency. Each point is evaluated by the subclass's
        :meth:`_compute_likelihood_point`.

        Notes
        -----
        This is the main computational routine that:

        1. Distributes parameter grid points across MPI processes
        2. Evaluates the likelihood at each local point, for all simulations
        3. Gathers results from all processes
        4. Stores collection of LikelihoodResult objects (one per simulation)
        """
        # Store results for each simulation
        simulation_results = []

        # Get parameter points for this MPI process
        param_points = self.parameter_grid.get_points_for_process(self.rank, self.size)
        n_sims = self.params.nsims

        # Initialize results storage for this simulation
        local_chi2_values = np.zeros((len(param_points), n_sims))
        local_log_likelihood = np.zeros((len(param_points), n_sims))

        # Compute likelihood for each parameter point for this simulation
        for i, param_point in enumerate(param_points):
            try:
                chi2, log_like = self._compute_likelihood_point(param_point)
            except (np.linalg.LinAlgError, ValueError) as exc:
                # Only a failed Cholesky (S + N or the SMW kernel not positive
                # definite) marks the point invalid; anything else is a bug.
                if not str(exc).startswith("dpotrf"):
                    raise
                warnings.warn(
                    f"Covariance not positive definite at "
                    f"{self.parameter_grid.get_parameter_dict(param_point)} "
                    f"({exc}); setting ln L = -inf for this point.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                chi2, log_like = np.inf, -np.inf
            local_chi2_values[i] = chi2
            local_log_likelihood[i] = log_like

        # Checked on every rank so all of them raise together.
        if not any(self.comm.allgather(bool(np.isfinite(local_log_likelihood).any()))):
            raise ValueError(
                "Covariance is not positive definite at any grid point; "
                "no likelihood value could be computed."
            )

        # Gather results from all processes for this simulation
        all_chi2 = self.comm.gather(local_chi2_values, root=0)
        all_log_like = self.comm.gather(local_log_likelihood, root=0)

        if self.rank == 0:
            # Combine results from all processes for this simulation
            combined_chi2 = self.parameter_grid._collect_from_processes(all_chi2)
            combined_log_like = self.parameter_grid._collect_from_processes(all_log_like)

            # Create LikelihoodResult for this simulation
            for i in range(n_sims):
                sim_result = LikelihoodResult(
                    parameter_grid=self.parameter_grid,
                    chi_squared_values=combined_chi2[:, i],
                    log_likelihood_values=combined_log_like[:, i],
                )
                simulation_results.append(sim_result)

            # Store the collection of results
            self.simulation_results = simulation_results

            self.likelihood_result = self._compute_mean_likelihood_result(
                simulation_results
            )

            self.log(f"Likelihood computation completed for {n_sims} simulations")
            self.log("Mean likelihood result computed for analysis", level=2)

    def _compute_mean_likelihood_result(
        self, simulation_results: list[LikelihoodResult]
    ) -> LikelihoodResult:
        """Compute mean likelihood result by averaging over simulations."""
        if not simulation_results:
            raise ValueError("No simulation results provided")

        mean_chi2 = np.mean([r.chi_squared_values for r in simulation_results], axis=0)
        mean_log_like = np.mean(
            [r.log_likelihood_values for r in simulation_results], axis=0
        )

        mean_result = LikelihoodResult(
            parameter_grid=simulation_results[0].parameter_grid,
            chi_squared_values=mean_chi2,
            log_likelihood_values=mean_log_like,
        )

        return mean_result

    def _compute_likelihood_point(self, param_point: tuple) -> tuple:
        """Return ``(chi_squared, log_likelihood)`` at ``param_point``.

        Each is an array over simulations. A failed Cholesky must raise
        ``LinAlgError`` or ``ValueError`` with a message starting ``dpotrf``
        so that :meth:`compute` marks the point invalid.
        """
        raise NotImplementedError

    def get_chi_squared(self) -> np.ndarray:
        """
        Get chi-squared values from likelihood computation.

        Returns
        -------
        chi_squared : numpy.ndarray
            Array of chi-squared values corresponding to parameter grid points.

        Raises
        ------
        RuntimeError
            If likelihood computation has not been performed.
        """
        if self.likelihood_result is None:
            msg = "Likelihood not computed. Call compute_likelihood_grid() first."
            raise RuntimeError(msg)

        return self.likelihood_result.chi_squared_values

    def get_log_likelihood(self) -> np.ndarray:
        """
        Get log-likelihood values from likelihood computation.

        Returns
        -------
        log_likelihood : numpy.ndarray
            Array of log-likelihood values corresponding to parameter grid points.

        Raises
        ------
        RuntimeError
            If likelihood computation has not been performed.
        """
        if self.likelihood_result is None:
            msg = "Likelihood not computed. Call compute_likelihood_grid() first."
            raise RuntimeError(msg)

        return self.likelihood_result.log_likelihood_values

    def get_best_fit(self) -> dict[str, float]:
        """
        Get best-fit parameter values from likelihood computation.

        Returns
        -------
        best_fit_params : dict[str, float]
            Dictionary mapping parameter names to their best-fit values.

        Raises
        ------
        RuntimeError
            If likelihood computation has not been performed.
        """
        if self.likelihood_result is None:
            msg = "Likelihood not computed. Call compute_likelihood_grid() first."
            raise RuntimeError(msg)

        return self.likelihood_result.get_best_fit()

    def get_simulation_results(self) -> list[LikelihoodResult]:
        """
        Get likelihood results for each individual simulation.

        Returns
        -------
        list[LikelihoodResult]
            One LikelihoodResult per simulation.

        Raises
        ------
        RuntimeError
            If compute() has not been called.
        """
        if not hasattr(self, "simulation_results") or self.simulation_results is None:
            msg = "Simulation results not available. Call compute() first."
            raise RuntimeError(msg)

        return self.simulation_results

    def get_mean_likelihood_result(self) -> LikelihoodResult:
        """
        Get the mean likelihood result averaged over all simulations.

        Returns
        -------
        LikelihoodResult
            Mean likelihood result for plotting and analysis.

        Raises
        ------
        RuntimeError
            If compute() has not been called.
        """
        if self.likelihood_result is None:
            msg = "Likelihood not computed. Call compute() first."
            raise RuntimeError(msg)

        return self.likelihood_result

    def save_results(self, output_path: str) -> None:
        """
        Save likelihood results to file.

        Parameters
        ----------
        output_path : str
            Base path for saving. Individual sims saved as output_path_sim_XX.
        """
        if self.likelihood_result is None:
            msg = "No results to save. Run compute() first."
            raise RuntimeError(msg)

        if self.rank == 0:
            # Save mean likelihood result
            self.likelihood_result.save(output_path)
            self.log(f"Mean likelihood results saved to {output_path}")

            # Save individual simulation results if available
            if (
                hasattr(self, "simulation_results")
                and self.simulation_results is not None
            ):
                from pathlib import Path

                base_path = Path(output_path)
                base_dir = base_path.parent
                base_name = base_path.stem
                base_ext = base_path.suffix

                for i, sim_result in enumerate(self.simulation_results):
                    sim_path = base_dir / f"{base_name}_sim_{i:02d}{base_ext}"
                    sim_result.save(str(sim_path))

                n_files = len(self.simulation_results)
                self.log(f"Individual simulation results saved ({n_files} files)")
                self.log(
                    "Use get_simulation_results() to access individual results",
                    level=2,
                )

    def run(self):
        """
        Execute the complete likelihood analysis pipeline.

        Pipeline: setup fields/geometry/covariance, configure parameter grid,
        compute likelihood across parameter space, gather results.
        """

        self.setup_parameter_grid()

        if self.rank == 0:
            self.log(f"Starting {type(self).__name__} analysis pipeline", level=1)
            self.setup_fields()
            self.setup_geometry()
            self.setup_covariance_matrices()
            self.setup_cls(lmax=self.lmax_signal)
            self.setup_beams(lmax=self.lmax_signal)

            if self._basis_config is not None:
                kwargs = self._basis_setup_kwargs()
                self.setup_computation_basis(**kwargs)
                self.log("Computation basis setup completed", level=3)

            if self.maps1 is None:
                self.setup_maps()
            if self.params.do_cross:
                assert self.maps2 is not None, (
                    "Maps2 should be loaded for cross-correlation."
                )

        # Synchronize and broadcast shared variables to worker processes.
        # Skip broadcast for single-process runs to avoid unnecessary
        # serialization of large objects (covariance matrices can exceed 2 GB).
        self.comm.Barrier()

        if self.size > 1:
            self._broadcast_variables()
            self.comm.Barrier()

        self.compute()

        self.comm.Barrier()
