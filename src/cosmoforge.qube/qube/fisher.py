"""
Fisher matrix computation for cosmological parameter estimation.

This module implements the Fisher class for calculating Fisher information matrices
used in cosmological parameter forecasting. The Fisher matrix provides the expected
parameter constraints from observations of spin-0 and spin-2 fields on the sphere
(e.g. CMB temperature and polarization, cosmic shear) and is computed as:

F_ij = (1/2) * Tr[C^(-1) * ∂C/∂θ_i * C^(-1) * ∂C/∂θ_j]

where C is the total covariance matrix (signal + noise) and θ_i are the cosmological
parameters of interest. The implementation supports MPI parallelization for efficient
computation of large Fisher matrices.

The unified API from Core transparently handles both harmonic and pixel
computation bases when configured, falling back to traditional pixel-space
computation otherwise.

Classes
-------
Fisher
    Main class for Fisher matrix computation inheriting from cosmocore.Core.

References
----------
.. [1] Tegmark, M. et al. "How to measure CMB power spectra without losing information"
   Phys. Rev. D 55, 5895 (1997)
.. [2] Challinor, A. & Chon, G. "Error analysis of quadratic power spectrum estimates"
   MNRAS 301, 657-688 (1998)
"""

from __future__ import annotations

import time
from contextlib import nullcontext

import numpy as np

from cosmocore import (
    Bins,
    Core,
    InputParams,
    MapSet,
    MPISharedMemoryMixin,
    SpectrumKind,
    SymmetryMode,
    cholesky_factor,
    cholesky_solve,
    matrix_inverse_symm,
    matrix_mult,
    matrix_trace,
    write_covmat_reduced,
    write_out_matrix,
)
from cosmocore._mpi import MPI
from cosmocore.basics import restrict_data
from cosmocore.basis import harmonic_operator
from qube.fiducial import SlotLayout, fisher_at

_WEIGHT_ZERO_THRESHOLD = 1e-30  # Skip derivative terms with negligible weight


def _basis_path_label(basis_manager) -> str:
    """Human-readable label for the active computation-basis path."""
    if basis_manager is None:
        return "traditional"
    if basis_manager.method == "pixel":
        return (
            "pixel-truncated"
            if getattr(basis_manager, "_is_compressed", False)
            else "pixel-direct"
        )
    if getattr(basis_manager, "_compress", False):
        return f"harmonic m-block (delta_m={basis_manager._delta_m})"
    return "harmonic"


class Fisher(Core, MPISharedMemoryMixin):
    """
    Fisher matrix computation for cosmological parameter estimation.

    This class implements the Fisher information matrix calculation for forecasting
    cosmological parameter constraints from observations of spin-0 and spin-2 fields
    on the sphere. It inherits from cosmocore.Core and extends it with
    Fisher-specific functionality.

    The Fisher matrix F_ij quantifies the information content of the data about
    parameters θ_i and θ_j, computed as:

    F_ij = (1/2) * Tr[C^(-1) * ∂C/∂θ_i * C^(-1) * ∂C/∂θ_j]

    The computation uses Core's unified API which transparently handles
    harmonic and pixel computation bases when configured.

    Parameters
    ----------
    params : InputParams, str or dict, optional
        Analysis configuration: an ``InputParams``, a path to a YAML parameter
        file, or a dict of parameter values. All three go to
        :meth:`cosmocore.Core.read_params`.
    params_file : InputParams, str or dict, optional
        Deprecated alias for ``params`` (ADR-0018).
    basis : None, False, str or dict, optional
        Computation basis selection (ADR-0018). ``None`` (default) selects
        ``method="auto"``; ``False`` opts out to the traditional pixel-space
        path; ``"auto"``/``"harmonic"``/``"pixel"`` are shorthand for
        ``{"method": …}``; a dict (``method``, ``epsilon``, ``mode_fraction``,
        …) is the only form that requests compression.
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
    fisher : numpy.ndarray
        Computed Fisher information matrix.
    n_ell : int
        Number of multipole moments in the inference window
        (``params.lmax - params.lmin + 1``).
    n_params : int
        Total number of Fisher matrix parameters
        (``len(spectra_list) * bins.nbins``).

    Examples
    --------
    Basic Fisher matrix computation:

    >>> from qube import Fisher
    >>> fisher = Fisher("config/fisher_analysis.yaml")
    >>> fisher.run()
    >>> F_matrix = fisher.get_fisher_matrix()

    With an explicit harmonic basis:

    >>> fisher = Fisher("config.yaml", basis="harmonic")
    >>> fisher.run()  # Uses harmonic basis transparently
    """

    def __init__(
        self,
        params: InputParams | str | dict | None = None,
        basis: dict | str | bool | None = None,
        cache_derivatives: bool = False,
        symmetry_mode: SymmetryMode | str | None = None,
        mask: np.ndarray | None = None,
        noise_cov1: np.ndarray | None = None,
        noise_cov2: np.ndarray | None = None,
        cls_data: dict | np.ndarray | None = None,
        fiducial_cls: dict | np.ndarray | None = None,
        beam: np.ndarray | None = None,
        *,
        params_file: InputParams | str | dict | None = None,
        **kwargs,
    ):
        """
        Initialize Fisher matrix computation class.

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
            ``"auto"``/``"harmonic"``/``"pixel"`` → ``{"method": …}``
            (uncompressed). A dict is the only form that requests compression:

            - method : str ("auto", "harmonic" or "pixel")
            - epsilon : float (eigenvalue threshold for pixel basis)
            - compression_target : str (for pixel: "noise_weighted", etc.)
            - mode_fraction : float (alternative to epsilon)

        cache_derivatives : bool, optional
            Whether to cache binned derivative matrices for Spectra to
            reuse. Default is False — Spectra recomputes via the
            pixel-direct fast path (single Legendre/Wigner pass per bin),
            which is amortized across MPI ranks. Setting True keeps the
            dense per-bin cache, which can cost n_params * n_pix^2 of
            memory (e.g. ~14 GB at QU_nside64 fsky=0.1) but skips the
            recompute. The harmonic-fast path always caches its small
            COO triplets regardless of this flag.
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
        **kwargs : dict
            Additional keyword arguments passed to Core.
        """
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

        # MPI setup
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        # Computation basis config (ADR-0018): resolve the public basis= kwarg
        # into the internal sentinel.
        self._basis_config = self._resolve_basis_config(basis, self.params.do_cross)

        # Derivative caching
        self._cache_derivatives = cache_derivatives

        # SymmetryMode (ADR-0011): controls cross-component spin-2 EB
        # handling. SYMMETRIC default reproduces pre-Slice-5 behaviour
        # bit-for-bit; DIRECTIONAL opt-in adds separate CG cross spectra.
        # Coerce strings ("SYMMETRIC" from YAML) so downstream identity
        # checks (`is SymmetryMode.SYMMETRIC`) don't silently misroute.
        if symmetry_mode is None:
            self.symmetry_mode = SymmetryMode.SYMMETRIC
        elif isinstance(symmetry_mode, SymmetryMode):
            self.symmetry_mode = symmetry_mode
        elif isinstance(symmetry_mode, str):
            try:
                self.symmetry_mode = SymmetryMode[symmetry_mode.upper()]
            except KeyError as exc:
                raise ValueError(
                    f"unknown symmetry_mode {symmetry_mode!r}; expected one of "
                    f"{[m.name for m in SymmetryMode]}"
                ) from exc
        else:
            raise TypeError(
                f"symmetry_mode must be SymmetryMode | str | None; "
                f"got {type(symmetry_mode).__name__}"
            )

        # Initialize attributes
        self.signal_matrix = None
        self._lmax_signal = None

        self._absorb_basis_lmax_signal()

        # Original reduced noise N, retained for the in-memory handoff to
        # Spectra (ADR-0016); populated by prepare_covariance_matrices.
        self.reduced_noise_cov1 = None
        self.reduced_noise_cov2 = None

        # Ordered list of SpectrumKey instances enumerating the spectra
        # along the Fisher matrix's parameter axis. Populated by
        # ``_build_multi_spectrum_inputs`` once ``compute()`` runs; used
        # by user-facing label-keyed accessors to navigate the flat
        # output arrays.
        self.spectra_list: list | None = None

        # E[y] under the fiducial, signal (all of lmin_signal..lmax_signal) and
        # noise: the term the likelihood score subtracts. Set by compute(), not
        # for do_cross.
        self.expected_y: np.ndarray | None = None

    # =========================================================================
    # Profiling hook (no-op unless ``_profiler`` is set externally)
    # =========================================================================

    def _stage(self, name: str):
        """Return the profiler's stage context, or a nullcontext when none.

        Hosts (e.g. benchmark scripts) attach a ``StageProfiler`` instance
        by setting ``fisher._profiler``; otherwise the wrapping ``with``
        block is a zero-cost no-op.
        """
        profiler = getattr(self, "_profiler", None)
        return profiler.stage(name) if profiler is not None else nullcontext()

    # =========================================================================
    # Setup Methods
    # =========================================================================

    def setup_signal_matrix(self) -> np.ndarray:
        """
        Compute signal covariance S = Sum_ell C_ell P_ell from fiducial spectra.

        Returns
        -------
        numpy.ndarray
            Signal covariance, ``(n_pix, n_pix)``, or ``(rank, rank)`` under a
            filter.
        """
        if self.noise_cov1 is None:
            raise ValueError("Covariance matrices must be set up first")

        start_time = time.time() if self.rank == 0 else None

        self.signal_matrix = self._signal_matrix(self.lmax_signal)

        if self.rank == 0 and start_time is not None:
            elapsed = time.time() - start_time
            self.log(f"Signal matrix computed in {elapsed:.2f} seconds", level=3)

        return self.signal_matrix

    def prepare_covariance_matrices(self):
        """
        Build total covariance C = N + S, then compute C^{-1}.

        After this method, noise_cov1 (and noise_cov2 if cross-correlation)
        hold the inverted total covariance, not the original noise.
        """
        if self.signal_matrix is None:
            self.setup_signal_matrix()

        # Save original noise covariance BEFORE adding signal
        write_covmat_reduced(self.params.outnoisecovmat1, self.noise_cov1)
        if self.params.do_cross:
            write_covmat_reduced(self.params.outnoisecovmat2, self.noise_cov2)

        # Retain N before the rebind below overwrites noise_cov1 with C^{-1}
        # (ADR-0016 handoff). Aliases the existing array; no copy.
        self.reduced_noise_cov1 = self.noise_cov1
        if self.params.do_cross:
            self.reduced_noise_cov2 = self.noise_cov2

        # Add signal to noise covariance: C = N + S
        self.noise_cov1 = self.noise_cov1 + self.signal_matrix
        self.noise_cov1 = np.asfortranarray(self.noise_cov1)

        # Compute inverse: C^{-1}
        self.noise_cov1 = matrix_inverse_symm(self.noise_cov1)
        write_covmat_reduced(self.params.outinvcovmatfile1, self.noise_cov1)

        if self.params.do_cross:
            self.noise_cov2 = self.noise_cov2 + self.signal_matrix
            self.noise_cov2 = np.asfortranarray(self.noise_cov2)
            self.noise_cov2 = matrix_inverse_symm(self.noise_cov2)
            write_covmat_reduced(self.params.outinvcovmatfile2, self.noise_cov2)

    def _build_multi_spectrum_inputs(self):
        """Build C_ell_dict and spectra_list keyed by SpectrumKey.

        Also stores the result on ``self.spectra_list`` so user-facing
        label-keyed accessors can navigate flat output arrays.
        """
        C_ell_dict, spectra_list = self.collection.spectra_manager.build_inputs(
            symmetry_mode=self.symmetry_mode
        )
        self.spectra_list = spectra_list
        return C_ell_dict, spectra_list

    # =========================================================================
    # Main Entry Points
    # =========================================================================

    def compute(self):
        """
        Compute Fisher matrix F_{ij} = (1/2) Tr[C⁻¹ dC^i C⁻¹ dC^j].

        Supports single- and multi-spectrum, with or without computation basis.
        For harmonic basis, exploits sparse derivative structure
        for O(nnz_i × nnz_j) trace computation instead of O(n_modes²).
        """
        use_basis = hasattr(self, "basis_manager") and self.basis_manager is not None
        use_harmonic_fast = use_basis and self.basis_manager.method == "harmonic"

        # The Fisher axis follows the emitted SpectrumKeys: SYMMETRIC folds
        # each spin-2 cross-pair CG into GC, so it can hold fewer spectra
        # than params.nspectra = nfields (nfields + 1) / 2.
        C_ell_dict, spectra_list = self._build_multi_spectrum_inputs()
        nbins = self.bins.nbins
        nspectra = len(spectra_list)
        n_params = nspectra * nbins

        if self.rank == 0:
            path_label = (
                _basis_path_label(self.basis_manager) if use_basis else "traditional"
            )
            self.log(
                f"Starting Fisher computation (path: {path_label}, "
                f"{nspectra} spectra x {nbins} bins)",
                level=2,
            )

        start_time = time.time() if self.rank == 0 else None
        total_elements = n_params * (n_params + 1) // 2
        elements_per_proc = int(np.ceil(total_elements / self.size))

        fisher_local = np.zeros((n_params, n_params))

        with self._stage("fisher.compute.derivative_cache"):
            # --- Setup: get C_inv or V_Cinv_VT ---
            if not use_basis:
                if self.params.do_cross:
                    C_inv1 = self.noise_cov1
                    C_inv2 = self.noise_cov2
                else:
                    C_inv = self.noise_cov1

            # --- Precompute derivatives ---
            # Harmonic fast path: sparse COO triplets (rows, cols, vals)
            # Generic path: dense C⁻¹ dC^b products
            sparse_coo_data = {}
            cinv_times_dcb = {}
            expected_y = np.zeros(n_params)
            binned_derivatives = {}
            V_Cinv_VT = None

            deriv_start = time.time()

            if use_harmonic_fast:
                bm = self.basis_manager
                field_groups = bm._detect_field_blocks(C_ell_dict)
                V_Cinv_VT = bm.get_projected_inverse(
                    C_ell_dict, field_groups=field_groups
                )
                # Bandpower shape weight w_ℓ (ADR-0019), indexed by ℓ; folds
                # into the per-ℓ weight beside beam²(ℓ). "Cl" ⇒ all-ones.
                shape_w = self.bins.shape_weights(
                    getattr(self.params, "output_convention", "Cl")
                )

                for param_idx in range(n_params):
                    spectrum_idx = param_idx // nbins
                    bin_idx = param_idx % nbins
                    cache_key = (spectrum_idx, bin_idx)
                    spec_key = spectra_list[spectrum_idx]
                    beam_offset = spectrum_idx * self.n_ell

                    is_diagonal = (
                        spec_key.comp_i == spec_key.comp_j
                        and spec_key.kind
                        in (SpectrumKind.SS, SpectrumKind.GG, SpectrumKind.CC)
                    )

                    if is_diagonal:
                        # dC^b diagonal: E_b = sum_ell beam * E_diag
                        E_b_diag = np.zeros(bm.dim, dtype=np.float64)
                        for ell in range(
                            self.bins.lmins[bin_idx], self.bins.lmaxs[bin_idx] + 1
                        ):
                            weight = (
                                shape_w[ell]
                                * self.beam_smoothing[
                                    beam_offset + ell - self.params.lmin
                                ]
                            )
                            E_b_diag += weight * bm.get_derivative_diagonal(ell, spec_key)
                        nz = np.nonzero(E_b_diag)[0]
                        sparse_coo_data[cache_key] = (nz, nz, E_b_diag[nz])
                    else:
                        # Cross-spectrum (EB/TE/TB): sparse off-diagonal COO
                        all_rows = []
                        all_cols = []
                        all_vals = []
                        for ell in range(
                            self.bins.lmins[bin_idx], self.bins.lmaxs[bin_idx] + 1
                        ):
                            weight = (
                                shape_w[ell]
                                * self.beam_smoothing[
                                    beam_offset + ell - self.params.lmin
                                ]
                            )
                            if abs(weight) < _WEIGHT_ZERO_THRESHOLD:
                                continue
                            dC_ell = bm.get_derivative_matrix(
                                ell, spec_key, symmetry_mode=self.symmetry_mode
                            )
                            r, c = np.nonzero(dC_ell)
                            all_rows.append(r)
                            all_cols.append(c)
                            all_vals.append(dC_ell[r, c] * weight)

                        if all_rows:
                            rows = np.concatenate(all_rows)
                            cols = np.concatenate(all_cols)
                            vals = np.concatenate(all_vals)
                            rc_pairs = rows * bm.dim + cols
                            unique_pairs, inverse = np.unique(
                                rc_pairs, return_inverse=True
                            )
                            combined_vals = np.zeros(len(unique_pairs))
                            np.add.at(combined_vals, inverse, vals)
                            sparse_coo_data[cache_key] = (
                                unique_pairs // bm.dim,
                                unique_pairs % bm.dim,
                                combined_vals,
                            )
                        else:
                            sparse_coo_data[cache_key] = (
                                np.array([], dtype=int),
                                np.array([], dtype=int),
                                np.array([], dtype=float),
                            )
                    rows, cols, vals = sparse_coo_data[cache_key]
                    expected_y[param_idx] = 0.5 * np.sum(vals * V_Cinv_VT[cols, rows])
            else:
                # Generic path: pixel basis or traditional pixel-space
                if use_basis:
                    C_inv = self.basis_manager.get_projected_inverse(C_ell_dict)

                for param_idx in range(n_params):
                    spectrum_idx = param_idx // nbins
                    bin_idx = param_idx % nbins
                    cache_key = (spectrum_idx, bin_idx)
                    beam_offset = spectrum_idx * self.n_ell
                    beam = self.beam_smoothing[beam_offset : beam_offset + self.n_ell]

                    spec_key = spectra_list[spectrum_idx]
                    dC_b = self.get_binned_derivative_matrix(
                        bin_idx,
                        spec_key,
                        beam_smoothing=beam,
                        symmetry_mode=self.symmetry_mode,
                    )
                    # Retain dC when the trace consumes it OR when the user
                    # opted in to caching for Spectra to reuse.
                    trace_needs_dC = not use_basis and self.params.do_cross
                    if trace_needs_dC or self._cache_derivatives:
                        binned_derivatives[cache_key] = dC_b

                    if use_basis or not self.params.do_cross:
                        cinv_times_dcb[cache_key] = matrix_mult(C_inv, dC_b)
                        expected_y[param_idx] = 0.5 * np.trace(cinv_times_dcb[cache_key])
                    else:
                        cinv_times_dcb[cache_key] = matrix_mult(
                            C_inv2, matrix_mult(dC_b, C_inv1)
                        )

            self.expected_y = expected_y

            # Harmonic-fast COO triplets are small (~2l+1 nonzeros per bin)
            # and Spectra uses them on the hot path, so they're always cached.
            # Dense per-bin matrices can be huge (n_params * n_pix^2) and are
            # only cached when the user explicitly opts in.
            if use_harmonic_fast:
                self._cached_binned_derivatives = None
                self._cached_sparse_coo_data = sparse_coo_data
            elif self._cache_derivatives:
                self._cached_binned_derivatives = binned_derivatives
                self._cached_sparse_coo_data = None
            else:
                self._cached_binned_derivatives = None
                self._cached_sparse_coo_data = None

            if self.rank == 0:
                trace_path = (
                    "sparse-COO harmonic" if use_harmonic_fast else "dense matmul"
                )
                self.log(
                    f"All {n_params} derivatives precomputed in "
                    f"{time.time() - deriv_start:.1f}s (trace path: {trace_path})",
                    level=3,
                )

        with self._stage("fisher.compute.trace_loop"):
            # --- Compute Fisher traces with MPI distribution ---
            # F_{ij} = (1/2) Tr[C⁻¹ dC^i C⁻¹ dC^j]
            trace_start = time.time()
            counter = 0
            for param_i in range(n_params):
                key_i = (param_i // nbins, param_i % nbins)
                for param_j in range(param_i, n_params):
                    counter += 1
                    if not (
                        counter > self.rank * elements_per_proc
                        and counter <= (self.rank + 1) * elements_per_proc
                    ):
                        continue

                    key_j = (param_j // nbins, param_j % nbins)

                    if (
                        use_harmonic_fast
                        and key_i in sparse_coo_data
                        and key_j in sparse_coo_data
                    ):
                        r_i, c_i, v_i = sparse_coo_data[key_i]
                        r_j, c_j, v_j = sparse_coo_data[key_j]
                        M1 = V_Cinv_VT[np.ix_(c_j, r_i)]
                        M2 = V_Cinv_VT[np.ix_(c_i, r_j)]
                        fisher_val = 0.5 * np.einsum("ji,ij,i,j->", M1, M2, v_i, v_j)
                    elif use_basis or not self.params.do_cross:
                        fisher_val = 0.5 * matrix_trace(
                            cinv_times_dcb[key_i], cinv_times_dcb[key_j]
                        )
                    else:
                        fisher_val = 0.5 * matrix_trace(
                            binned_derivatives[key_j], cinv_times_dcb[key_i]
                        )

                    fisher_local[param_i, param_j] = fisher_val
                    if param_i != param_j:
                        fisher_local[param_j, param_i] = fisher_val

            if self.rank == 0:
                self.log(
                    f"Fisher traces done in {time.time() - trace_start:.1f}s "
                    f"({total_elements} elements)",
                    level=3,
                )

            # --- MPI reduce and output ---
            self.comm.Barrier()
            reduced_fisher = np.zeros_like(fisher_local)
            self.comm.Reduce(fisher_local, reduced_fisher, op=MPI.SUM, root=0)

        if self.rank == 0:
            self.fisher = reduced_fisher
            self.log("-" * 80, level=1)
            self.log("Fisher matrix computation completed", level=1)

            if start_time is not None:
                elapsed = time.time() - start_time
                self.log(f"Total computation time: {elapsed:.2f} seconds", level=3)

            write_out_matrix(self.params.outfilefisher, self.fisher)

        self.comm.Barrier()

    def run(self) -> None:
        """
        Execute the complete Fisher matrix analysis pipeline.

        A computation basis can be enabled via the compression parameter.
        """
        self._bandpower_window = self._outer_window = None
        # Setup phase (rank 0 only). BLAS runs at whatever thread count the
        # launcher set: OpenBLAS sizes its thread pool at library-init time and
        # raising the limit past that (threadpoolctl) segfaults when it
        # initialised single-threaded, i.e. under the usual OMP_NUM_THREADS=1.
        if self.rank == 0:
            if self.params is None:
                raise ValueError("Parameters must be set before running analysis")

            self.log("Starting Fisher matrix analysis pipeline", level=1)

            with self._stage("fisher.setup_static"):
                self.setup_fields()
                self.log("Fields setup completed", level=3)

                self.setup_geometry()
                self.log("Geometry setup completed", level=3)

            with self._stage("fisher.covariance_setup"):
                self.setup_covariance_matrices()
                self.log("Covariance matrices setup completed", level=3)

            with self._stage("fisher.setup_cls_beams"):
                self.log(
                    f"Using lmax_signal = {self.lmax_signal} for Cls and beams",
                    level=3,
                )
                self.setup_cls(lmax=self.lmax_signal)
                self.log("Power spectra setup completed", level=3)

                self.setup_beams(lmax=self.lmax_signal)
                self.log("Beam functions setup completed", level=3)

            # Setup computation basis if configured.
            if self._basis_config is not None:
                kwargs = self._basis_setup_kwargs()
                with self._stage("fisher.basis_setup"):
                    self.setup_computation_basis(**kwargs)
                bm = self.basis_manager
                path_label = _basis_path_label(bm)
                if bm.method == "harmonic":
                    size_desc = f"{bm.dim} modes ({bm.compression_ratio:.1%} kept)"
                else:
                    size_desc = f"{bm.dim} pixels"
                self.log(
                    f"Computation basis: {path_label} — {size_desc}",
                    level=2,
                )
                # Fisher's harmonic QML path reads only V_N_inv and V_Ninv_VT
                # after setup. Drop V to free n_modes × n_pix.
                # m-block compression keeps reading V, and the harmonic
                # basis raises rather than no-ops when asked to drop it.
                if not getattr(bm, "_compress", False):
                    bm.release_pixel_projector()
                # The basis manager handles covariance inversion internally
                # (SMW for harmonic, direct/truncated solve for pixel), so the
                # traditional explicit C = N+S build and inversion is skipped.
                self.log(
                    f"Skipping explicit pixel-space C inversion "
                    f"(handled by {path_label} basis)",
                    level=3,
                )
            else:
                # Traditional: prepare covariance matrices (signal + inverse)
                with self._stage("fisher.prepare_covariance"):
                    self.prepare_covariance_matrices()
                self.log("Signal matrix and covariance preparation completed", level=3)

        # Synchronize and broadcast shared variables to worker processes.
        # Skip broadcast for single-process runs to avoid unnecessary
        # serialization of large objects (basis_manager can exceed 2 GB).
        self.comm.Barrier()

        with self._stage("fisher.mpi_distribution"):
            if self.size > 1:
                # Python objects (small, serialization is fine)
                self.params: InputParams = self.comm.bcast(
                    self.params if self.rank == 0 else None, root=0
                )
                self.collection = self.comm.bcast(
                    self.collection if self.rank == 0 else None, root=0
                )
                self.npixs = self.comm.bcast(
                    self.npixs if self.rank == 0 else None, root=0
                )
                self.pixact = self.comm.bcast(
                    self.pixact if self.rank == 0 else None, root=0
                )

                # Numpy arrays via shared memory (zero-copy, no size limits).
                # Worker ranks may not have these attributes yet (setup is rank-0 only),
                # so use getattr to pass None for non-root ranks.
                point_vectors = getattr(self, "point_vectors", None)
                n_point_vectors = self.comm.bcast(
                    len(point_vectors)
                    if self.rank == 0 and point_vectors is not None
                    else 0,
                    root=0,
                )
                self.point_vectors = tuple(
                    self._shared_array(
                        point_vectors[i]
                        if self.rank == 0 and point_vectors is not None
                        else None
                    )
                    for i in range(n_point_vectors)
                )

                self._broadcast_pixel_filter()

                if self._basis_config is not None:
                    self.basis_manager = self.comm.bcast(
                        self.basis_manager if self.rank == 0 else None, root=0
                    )
                    self.basis_manager._pixel_filter = self._signal_side
                else:
                    # Traditional path needs pixel-space matrices
                    self.noise_cov1 = self._shared_array(
                        getattr(self, "noise_cov1", None)
                    )
                    self.signal_matrix = self._shared_array(
                        getattr(self, "signal_matrix", None)
                    )
                    # N as handed, retained by prepare_covariance_matrices.
                    # Without it a worker rank sees reduced_noise_cov1 is None
                    # and Spectra falls past the in-memory adapter to the out*
                    # files, which under a filter hold r x r (ADR-0016).
                    self.reduced_noise_cov1 = self._shared_array(
                        getattr(self, "reduced_noise_cov1", None)
                    )
                    if self.params.do_cross:
                        self.noise_cov2 = self._shared_array(
                            getattr(self, "noise_cov2", None)
                        )
                        self.reduced_noise_cov2 = self._shared_array(
                            getattr(self, "reduced_noise_cov2", None)
                        )

                self.comm.Barrier()

        with self._stage("fisher.binning_beam"):
            # Binning: set_binning() > config bin_lmins/lmaxs > config delta_ell
            if not hasattr(self, "bins") or self.bins is None:
                bin_lmins = getattr(self.params, "bin_lmins", None)
                bin_lmaxs = getattr(self.params, "bin_lmaxs", None)
                if bin_lmins is not None and bin_lmaxs is not None:
                    self.set_binning(Bins(bin_lmins, bin_lmaxs))
                else:
                    delta_ell = getattr(self.params, "delta_ell", 1)
                    self.set_binning(
                        Bins.fromdeltal(self.params.lmin, self.params.lmax, delta_ell)
                    )

            # Warn if bins don't cover the full ell range
            if self.bins.lmax < self.params.lmax:
                self.log(
                    f"Binning covers ell up to {self.bins.lmax}, "
                    f"but lmax={self.params.lmax}. "
                    f"Multipoles {self.bins.lmax + 1}..{self.params.lmax} "
                    f"are excluded.",
                    level=1,
                )

            # Beam smoothing factors b²_ell for each Fisher row. Flat vector
            # with each per-spectrum block holding the inference-range beams
            # (ell = lmin..lmax): [spec0_ell_lmin, ..., spec0_ellmax,
            # spec1_ell_lmin, ..., spec1_ellmax, ...], one block per
            # SpectrumKey in spectra_list order. SYMMETRIC drops the cross-pair
            # CG labels, so the label list cannot index these blocks.
            lmin = self.params.lmin
            lmax = self.params.lmax
            self.n_ell = lmax - lmin + 1
            spectra_manager = self.collection.spectra_manager
            smoothing_dict = spectra_manager.compute_smoothing_factors(
                self.collection.beam_manager
            )
            _, spectra_list = self._build_multi_spectrum_inputs()
            # smoothing_dict[label] is ℓ-indexed length lmax_signal+1;
            # extract inference range ell=lmin..lmax (ADR 0009).
            self.beam_smoothing = np.concatenate(
                [
                    smoothing_dict[spectra_manager.label_for_key(key)][lmin : lmax + 1]
                    for key in spectra_list
                ]
            ).astype(np.float64)

            # Setup Fisher matrices dimensions
            self.n_params = len(spectra_list) * self.bins.nbins
            self.fisher = np.zeros((self.n_params, self.n_params))

        # Compute Fisher matrix
        self.compute()

        self.comm.Barrier()

    # =========================================================================
    # Changing the fiducial (ADR-0024)
    # =========================================================================

    def setup_cls(self, lmax: int | None = None):
        super().setup_cls(lmax)
        # A copy, because setup_beams smooths the stored spectra in place.
        # Read-only, because an edit here would change nothing.
        manager = self.collection.spectra_manager
        self.fiducial_spectra = {k: manager._cls_dict[k].copy() for k in manager.labels}
        for values in self.fiducial_spectra.values():
            values.flags.writeable = False

    def set_fiducial(self, cls: dict[str, np.ndarray]) -> None:
        """Change the fiducial spectra of a completed run and recompute F.

        Only the signal covariance is rebuilt; geometry, noise and basis are
        reused, and the result equals a fresh run with the new spectra. The
        harmonic basis gains the most, because only the diagonal ``Λ`` changes.

        Parameters
        ----------
        cls : dict of numpy.ndarray
            ``C_ℓ`` indexed by ℓ and keyed by label (``"EE"``), before the beam,
            in the units of :attr:`fiducial_spectra`. Labels left out keep their
            current spectrum; ``"ET"`` is read as ``"TE"``. Only
            ``lmin <= ℓ <= lmax`` is read: the multipoles outside stay at the
            spectra of the first run, on every path. At each ℓ the spectra must
            form a valid covariance: no negative auto-spectrum, no
            ``|C_XY| > sqrt(C_XX C_YY)``.

        Notes
        -----
        Collective: call it on every MPI rank; rank 0's ``cls`` is used.
        """
        self._require_run()
        # Everything that can be wrong with cls is found before anything changes.
        new = self._on_root(lambda: self._merge_fiducial(cls))

        self._injected_cls_data = new
        self.setup_cls(lmax=self.lmax_signal)
        self.collection.beam_manager.apply_smoothing(
            self.collection.spectra_manager, lmax=self.lmax_signal
        )
        self._bandpower_window = self._outer_window = None

        bm = getattr(self, "basis_manager", None)
        if bm is not None:
            # The basis may hold its own copy of the fields: a worker's, or the
            # full-sky source of a wide signal_operator.
            if getattr(bm, "_fields", None) is not None:
                bm._fields.spectra_manager = self.collection.spectra_manager
        else:
            shared = (self.noise_cov1, getattr(self, "noise_cov2", None))
            signal = self.signal_matrix
            if self.rank == 0:
                # noise_cov1/2 hold C⁻¹ after a run; start again from N.
                self.noise_cov1 = self.reduced_noise_cov1
                if self.params.do_cross:
                    self.noise_cov2 = self.reduced_noise_cov2
                self.signal_matrix = None
            self._on_root(self.prepare_covariance_matrices)
            if self.size > 1:
                self._refill_shared(signal, self.signal_matrix)
                self._refill_shared(shared[0], self.noise_cov1)
                self.signal_matrix, self.noise_cov1 = signal, shared[0]
                if self.params.do_cross:
                    self._refill_shared(shared[1], self.noise_cov2)
                    self.noise_cov2 = shared[1]
        self.compute()

    def _merge_fiducial(self, cls: dict) -> dict:
        """Current fiducial with the inference window of ``cls`` written in."""
        window = slice(self.params.lmin, self.params.lmax + 1)
        new = {label: values.copy() for label, values in self.fiducial_spectra.items()}
        names = [name.upper() for name in self.params.labels]
        mirror = {b + a: a + b for a in names for b in names}
        for label in sorted(cls, key=lambda k: k in new):  # TE wins over ET
            target = label if label in new else mirror.get(label)
            if target not in new:
                raise KeyError(f"Unknown spectrum label {label}. Legal: {list(new)}")
            values = np.asarray(cls[label], dtype=np.float64)
            if values.ndim != 1 or len(values) <= self.params.lmax:
                raise ValueError(
                    f"{label} must be indexed by ell up to lmax={self.params.lmax}, "
                    f"got shape {values.shape}"
                )
            if not np.isfinite(values[window]).all():
                raise ValueError(f"{label} has non-finite values")
            new[target][window] = values[window]
        SlotLayout(self).check_covariance(new)
        return new

    def get_fisher_matrix_at(self, cls: dict[str, np.ndarray]) -> np.ndarray | None:
        """F for the spectra of a theory you are fitting, without a new run.

        F sets the weight of each multipole in a fit. After iterating, the fiducial
        follows the fluctuations of the data: multipoles that fluctuated low weigh
        too much and the fit comes out low (Bond, Jaffe & Knox 1998, sec. VI). F at
        a smooth theory does not have this problem. Take F at a first theory, fit,
        take F at the best fit, and repeat until stable. Keep F fixed during each
        fit: varying it inside a plain chi-square biases the fit high.

        Mask and noise do not change, so this F is rescaled by the ratio of old and
        new total power, ``F'_bb' = F_bb' (T_b / T'_b) (T_b' / T'_b')`` with
        ``T = C + N``; for several fields the ratios are matrices. This is
        approximate on a cut sky and misses the effect of E-to-B leakage.
        :meth:`set_fiducial` is exact and slower. See the tutorial *Iterating the
        Fiducial Spectra* for an example and the derivation.

        Parameters
        ----------
        cls : dict of numpy.ndarray
            Spectra of the theory, for example from CAMB; same format as in
            :meth:`set_fiducial`.

        Returns
        -------
        numpy.ndarray or None
            Same layout as :meth:`get_fisher_matrix`. ``None`` on worker ranks.
        """
        self._require_run()
        if self.params.do_cross:
            raise NotImplementedError(
                "get_fisher_matrix_at needs one noise covariance; with do_cross=True "
                "call set_fiducial(cls) and get_fisher_matrix() instead"
            )
        if self.rank != 0:
            return None
        return fisher_at(self, self._merge_fiducial(cls))

    # =========================================================================
    # Result Retrieval
    # =========================================================================

    def get_fisher_matrix(self) -> np.ndarray | None:
        """Retrieve the beam-smoothed Fisher information matrix.

        Layout
        ------
        Shape ``(nspectra * nbins, nspectra * nbins)``. Rows and columns
        run identically: each spectrum occupies a contiguous block of
        ``nbins`` columns; within a block, columns are ordered by bin
        index (``bin 0`` first, then ``bin 1``, ...). Spectrum order
        follows :attr:`spectra_list`, which is filled by the harmonic
        layer as:

        1. All auto-spectra in component order (component ``i`` first,
           then the kinds emitted by that component — e.g. for a spin-2
           component: ``GG`` (EE), ``CC`` (BB), ``GC`` (EB)).
        2. All cross-spectra in lexicographic ``(i, j)`` order with
           ``i < j``, each pair contributing the kinds emitted by the
           spin pair (e.g. spin-0 × spin-2 emits ``SG`` (TE), ``SC`` (TB)).

        Example: for TQU (``spins=[0, 2]``, ``labels=["T", "E", "B"]``)
        under ``SymmetryMode.SYMMETRIC`` and ``nbins=10``, the matrix is
        ``(60, 60)`` and the column blocks are::

            cols  0..9   : TT
            cols 10..19  : EE
            cols 20..29  : BB
            cols 30..39  : EB
            cols 40..49  : TE
            cols 50..59  : TB

        Use :meth:`get_bandpower_slices` to look up the slice for a
        given physical-label spectrum without having to compute these
        offsets by hand::

            slices = fisher.get_bandpower_slices()
            tt_block = fisher.get_fisher_matrix()[slices["TT"], slices["TT"]]
            te_x_ee = fisher.get_fisher_matrix()[slices["TE"], slices["EE"]]
        """
        if self.rank == 0:
            return self.fisher
        return None

    def get_error_bars(
        self, *, as_dict: bool = False
    ) -> np.ndarray | dict[str, np.ndarray] | None:
        """Compute parameter forecast errors from the Fisher matrix.

        Parameters
        ----------
        as_dict : bool, optional
            If ``False`` (default, back-compat), return a flat numpy
            array of shape ``(nspectra * nbins,)`` ordered as described
            in :meth:`get_fisher_matrix`. If ``True``, return a dict
            keyed by physical labels (``"TT"``, ``"EE"``, ``"TE"``, ...)
            with per-spectrum error arrays of shape ``(nbins,)``.

        Examples
        --------
        Flat shape (default) — same as before::

            err = fisher.get_error_bars()              # shape (60,) for TQU
            ee_errors = err[10:20]                     # bins 0..9 of EE

        Dict shape — label-keyed, no manual offsets::

            err = fisher.get_error_bars(as_dict=True)
            ee_errors = err["EE"]                      # shape (nbins,)
            te_errors = err["TE"]
        """
        if self.rank != 0 or self.fisher is None:
            return None
        cov_matrix = matrix_inverse_symm(self.fisher)
        errors = np.sqrt(np.diag(cov_matrix))
        if not as_dict:
            return errors
        from cosmocore.conventions.cmb import to_label_dict

        return to_label_dict(
            errors,
            labels=list(self.params.labels),
            spins=tuple(self.params.spins),
            spectra_list=self.spectra_list,
            n_bins=self.bins.nbins,
        )

    def get_bandpower_slices(self) -> dict[str, slice] | None:
        """Return a mapping ``{label: slice}`` for the flat Fisher axis.

        Each value is a ``slice`` selecting that spectrum's bin block in
        ``get_fisher_matrix()`` (along either axis) or in
        ``get_error_bars()`` (the single axis). Labels are concatenated
        from ``params.labels`` per slot (e.g. ``"TT"``, ``"EE"``,
        ``"TE"``); for multi-frequency setups the user's per-slot labels
        make the keys unambiguous (``"T100T143"`` etc.).

        Returns ``None`` until ``compute()`` has run (``spectra_list``
        is populated as a side effect of the Fisher pipeline).

        Examples
        --------
        For TQU under SYMMETRIC mode with ``nbins=10`` the returned
        mapping is::

            {"TT": slice(0, 10),
             "EE": slice(10, 20),
             "BB": slice(20, 30),
             "EB": slice(30, 40),
             "TE": slice(40, 50),
             "TB": slice(50, 60)}

        Typical usage::

            F = fisher.get_fisher_matrix()
            slices = fisher.get_bandpower_slices()
            tt_diag = np.diag(F[slices["TT"], slices["TT"]])
            te_x_ee = F[slices["TE"], slices["EE"]]  # cross-spectrum block

        See Also
        --------
        get_fisher_block : Convenience wrapper that returns a single
            ``(label_i, label_j)`` block directly.
        """
        if self.spectra_list is None:
            return None
        from cosmocore.conventions.cmb import spectrum_key_to_label

        nbins = self.bins.nbins
        labels = list(self.params.labels)
        spins = tuple(self.params.spins)
        slices: dict[str, slice] = {}
        for spec_idx, key in enumerate(self.spectra_list):
            label = spectrum_key_to_label(key, labels=labels, spins=spins)
            slices[label] = slice(spec_idx * nbins, (spec_idx + 1) * nbins)
        return slices

    def get_fisher_block(
        self, label_i: str, label_j: str | None = None
    ) -> np.ndarray | None:
        """Extract one ``(label_i, label_j)`` block of the Fisher matrix.

        Convenience wrapper over :meth:`get_fisher_matrix` and
        :meth:`get_bandpower_slices`.

        Parameters
        ----------
        label_i : str
            Physical label for the row block (e.g. ``"TT"``, ``"EE"``).
        label_j : str or None, optional
            Physical label for the column block. If ``None`` (default),
            returns the auto block ``(label_i, label_i)``.

        Returns
        -------
        numpy.ndarray or None
            Block of shape ``(nbins, nbins)``. Returns ``None`` on
            worker ranks or before ``compute()`` has run.

        Raises
        ------
        KeyError
            If either label is not in the current
            :meth:`get_bandpower_slices` mapping. The error message lists
            the legal labels.

        Examples
        --------
        >>> tt_block = fisher.get_fisher_block("TT")
        >>> te_x_ee = fisher.get_fisher_block("TE", "EE")
        >>> bb_eb = fisher.get_fisher_block("BB", "EB")  # likely zero for std cosmo
        """
        F = self.get_fisher_matrix()
        slices = self.get_bandpower_slices()
        if F is None or slices is None:
            return None
        if label_j is None:
            label_j = label_i
        for label in (label_i, label_j):
            if label not in slices:
                raise KeyError(
                    f"Unknown spectrum label {label!r}. "
                    f"Legal labels: {list(slices.keys())}"
                )
        return F[slices[label_i], slices[label_j]]

    def _require_run(self) -> None:
        if self.spectra_list is None:
            raise RuntimeError("Run the Fisher (run() or compute()) before this call.")
        bm = getattr(self, "basis_manager", None)
        if bm is not None and getattr(bm, "_compress", False):
            # K is the m-block approximation there while the data weighting is
            # exact, so K would not be Cov(z) on a coupled (masked) sky.
            raise NotImplementedError(
                "QML accessors are not available with harmonic m-block "
                "compression (compress=True); use the uncompressed harmonic basis"
            )

    def _spectrum_index(self, spectrum: str) -> int:
        slices = self.get_bandpower_slices()
        if spectrum not in slices:
            raise KeyError(
                f"Unknown spectrum label {spectrum!r}. Legal labels: {list(slices)}"
            )
        return slices[spectrum].start // self.bins.nbins

    def _basis_cls(self):
        """The C_ℓ argument Spectra weights the data with on a basis path."""
        C_ell_dict, _ = self._build_multi_spectrum_inputs()
        has_spin2 = any(f.spin == 2 for f in self.collection.fields)
        if self.basis_manager.n_components > 1 or has_spin2:
            return C_ell_dict
        return self.collection.spectra_manager.get_cls(0, 0, 0)

    def _model_covariance(self, map_set: MapSet) -> np.ndarray:
        bm = getattr(self, "basis_manager", None)
        if bm is None:
            # prepare_covariance_matrices() left C⁻¹ in noise_cov1/2.
            if map_set is MapSet.TWO and self.params.do_cross:
                return self.noise_cov2
            return self.noise_cov1
        C_ell_dict, _ = self._build_multi_spectrum_inputs()
        if bm.method == "harmonic":
            return bm.get_projected_inverse(
                C_ell_dict, field_groups=bm._detect_field_blocks(C_ell_dict)
            )
        return bm.get_projected_inverse(C_ell_dict)

    def _weight(self, x: np.ndarray, map_set: MapSet) -> np.ndarray:
        """Apply Q to the columns of an already-restricted pixel-space array."""
        bm = getattr(self, "basis_manager", None)
        if bm is None:
            return matrix_mult(self._model_covariance(map_set), x)
        if bm.method == "harmonic":
            C_arg = self._basis_cls()
            return bm.get_weighted_data(
                x, C_arg, stable_inner_inv=bm.prepare_stable_inner_inv(C_arg)
            )
        return self._model_covariance(map_set) @ bm.to_basis(x)

    def to_analysis_space(
        self, x: np.ndarray, map_set: MapSet = MapSet.ONE
    ) -> np.ndarray | None:
        """Map a pixel-space vector or matrix into analysis coordinates.

        Analysis coordinates are the data as the estimator sees them,
        ``z = Q d``: restricted by ``pixel_filter``, projected onto the basis
        and weighted by the inverse covariance, i.e. ``Q = C⁻¹`` (no basis),
        ``C_c⁻¹ Uᵀ`` (pixel basis) or ``V C⁻¹`` (harmonic basis). A vector
        maps to ``Q x``, a matrix to ``Q X Qᵀ``. Use it to bring a
        systematic's pattern ``t`` or covariance ``ΔC`` to where
        :meth:`get_qml_kernel` and :meth:`get_model_covariance` live.

        Like the other QML accessors, call it on every MPI rank (the basis
        layer may communicate); only rank 0 gets the result.

        Parameters
        ----------
        x : numpy.ndarray
            Shape ``(n,)`` (a map) or ``(n, n)`` (a covariance), reduced to the
            active pixels like ``maps1`` and ``noise_cov1``, and raw (not
            pre-filtered). Pass several maps one at a time.
        map_set : MapSet
            Which weighting to apply. Differs only on the traditional cross
            path, where map set ``TWO`` is weighted by ``C₂⁻¹``.

        Returns
        -------
        numpy.ndarray or None
            Shape ``(dim,)`` or ``(dim, dim)``. ``None`` on worker ranks.
        """
        self._require_run()
        x = np.asarray(x, dtype=np.float64)
        n = self.collection.total_active_pixels
        is_matrix = x.ndim == 2
        if x.shape != ((n, n) if is_matrix else (n,)):
            raise ValueError(
                f"expected shape ({n},) or ({n}, {n}) over the active pixels, "
                f"got {x.shape}"
            )
        if self.pixel_filter is not None:
            x = self._restrict_matrix(x) if is_matrix else self._restrict_data(x)
        z = self._weight(x, map_set)
        if is_matrix:
            # Q (Q X)ᵀ = (Q X Qᵀ)ᵀ
            z = self._weight(np.ascontiguousarray(z.T), map_set).T
        return z if self.rank == 0 else None

    def get_model_covariance(self, map_set: MapSet = MapSet.ONE) -> np.ndarray | None:
        """Covariance ``K = Cov(z)`` of the analysis-space data under the model.

        ``C⁻¹`` on the traditional path, ``C_c⁻¹`` on the pixel basis and
        ``V C⁻¹ Vᵀ`` on the harmonic basis, with ``2 tr(E_b K E_b' K) = F_bb'``.
        Add ``to_analysis_space(ΔC)`` to get the covariance under a
        systematic. ``None`` on worker ranks.
        """
        self._require_run()
        K = np.array(self._model_covariance(map_set))
        return K if self.rank == 0 else None

    def get_derivative(self, spectrum: str, b: int) -> np.ndarray | None:
        """Binned derivative ``P_b = ∂C/∂C_b`` in analysis coordinates.

        Carries the beam factor ``b²_ℓ`` and bandpower shape weight ``w_ℓ``
        exactly as the Fisher matrix does. Built on
        demand, dense, one bin at a time.

        Parameters
        ----------
        spectrum : str
            Physical label, as in :meth:`get_bandpower_slices` (``"TT"``, ...).
        b : int
            Bin index.

        Returns
        -------
        numpy.ndarray or None
            Shape ``(dim, dim)``. ``None`` on worker ranks.
        """
        self._require_run()
        spec_idx = self._spectrum_index(spectrum)
        if not 0 <= b < self.bins.nbins:
            raise IndexError(f"bin {b} out of range [0, {self.bins.nbins})")
        beam = self.beam_smoothing[spec_idx * self.n_ell : (spec_idx + 1) * self.n_ell]
        P_b = self.get_binned_derivative_matrix(
            b,
            self.spectra_list[spec_idx],
            beam_smoothing=beam,
            symmetry_mode=self.symmetry_mode,
        )
        return P_b if self.rank == 0 else None

    def get_qml_kernel(self, spectrum: str, b: int) -> np.ndarray | None:
        """QML kernel ``E_b = ½ P_b`` in analysis coordinates.

        The raw bandpower is ``y_b = z₁ᵀ E_b z₂`` with ``z = Q d``
        (:meth:`to_analysis_space`), so for a systematic with pattern ``t``
        and covariance ``ΔC`` the bandpower bias is
        ``F⁻¹ [t̃ᵀ E_b t̃ + tr(E_b ΔK)]`` with ``t̃ = Q t``, ``ΔK = Q ΔC Qᵀ``.
        ``None`` on worker ranks.
        """
        P_b = self.get_derivative(spectrum, b)
        return None if P_b is None else 0.5 * P_b

    def get_window_matrix(self) -> np.ndarray | None:
        """
        Retrieve the window matrix for QML power spectrum estimation.

        The window matrix W relates the expected QML estimates to the
        beam-smoothed theory spectrum: ``<q> = W @ C_theory``. It encodes
        the mode coupling induced by partial sky coverage, beam, and
        pixel window effects.

        Layout
        ------
        Shape ``(n_params, n_params)`` with the same flat layout as
        :meth:`get_fisher_matrix` — each spectrum occupies a contiguous
        block of ``nbins`` rows/columns, in :attr:`spectra_list` order.
        When using this matrix in an inference loop, the theory vector
        ``C_theory`` must follow the same flat ordering; see
        :meth:`get_bandpower_slices` or pass a label-keyed dict to the
        ``convolve_theory_func`` returned by
        :meth:`Spectra.get_power_spectra` (``mode="convolved"``).

        Returns
        -------
        numpy.ndarray or None
            Window matrix of shape ``(n_params, n_params)`` where
            ``n_params = n_spectra * n_bins``. Returns ``None`` for
            worker processes or if computation hasn't completed.

        Notes
        -----
        The window matrix is the beam-smoothed Fisher matrix::

            W_{bb'} = (1/2) Tr[C⁻¹ dC^b C⁻¹ dC^{b'}]

        where ``dC^b = Sum_ell w_{b,ell} b²_ell dC^ell`` includes the
        binning weights and beam smoothing factors.

        Used by the "convolved" normalization mode, where instead of
        deconvolving the window, the theory is convolved for comparison.
        """
        return self.get_fisher_matrix()

    def get_bandpower_window_function(
        self,
        per_ell_fisher: np.ndarray | None = None,
        *,
        signal_band: bool = False,
    ) -> np.ndarray | None:
        """
        Compute the bandpower window function for binned QML inference.

        The window matrix W maps a per-ℓ theory spectrum to the expected
        binned bandpower estimates from the deconvolved QML output:

            <C_hat_b> = W @ C_ell_theory

        Use this in a Gaussian likelihood for parameter inference:

            mu_b(θ) = W @ C_ell(θ)
            -2 ln L = (d - mu)ᵀ F_b (d - mu)

        where d = ``Spectra.get_power_spectra(mode="deconvolved")`` and
        F_b = ``Fisher.get_fisher_matrix()``.

        This differs from :meth:`get_window_matrix`, which returns the
        bin-to-bin Fisher used in "convolved" mode and assumes a constant
        spectrum within each bin. The bandpower window function is the
        correct quantity for inference when bins are wide enough that
        the theory varies appreciably within them.

        Parameters
        ----------
        per_ell_fisher : np.ndarray, optional
            Pre-computed per-ℓ Fisher matrix of shape ``(n_ell, n_ell)``
            (single spectrum). If None, the per-ℓ Fisher is computed on
            demand by re-running the Fisher pipeline with delta_ell=1
            using the current configuration. The result is cached for
            subsequent calls.
        signal_band : bool, optional
            Also return the columns of the multipoles outside the inference
            window, up to ``lmax_signal`` and down to ``lmin_signal``
            (ADR-0009). On a cut sky their signal leaks into the bandpowers.
            Default False: columns for ``lmin..lmax`` only.

        Returns
        -------
        W : np.ndarray, or None
            Bandpower window matrix of shape
            ``(nspectra·n_bins, nspectra·n_ell)``, with columns
            ``ℓ = lmin..lmax``, or ``ℓ = 0..lmax_signal`` with
            ``signal_band=True`` (zero below ``lmin_signal``). For ``nspectra == 1``
            this is ``(n_bins, n_ell)``. Rows and columns are block-ordered
            spectrum-major (all bins/ℓ of spectrum 0, then spectrum 1, ...),
            matching ``Fisher.get_bandpower_slices``. Returns None on worker
            processes (rank != 0).

        Notes
        -----
        The window function encodes:

        - Mode coupling from sky cuts.
        - Beam smoothing (b²_ℓ).
        - Pixel window functions.
        - The Fisher-weighting that QML naturally applies within each bin.

        The input theory must be **unbeamed** (beam² is already absorbed into
        the derivatives used to build the window) and in the **active output
        convention** (ADR-0019): physical C_ℓ in ``Cl`` mode, D_ℓ = ℓ(ℓ+1)/(2π)
        C_ℓ in ``Dl`` mode, since in Dl mode the window is built from the
        shape-weighted derivative and maps per-ℓ D_ℓ to the D_b estimate.

        Signal outside ``[lmin, lmax]`` biases the last bins (and the first,
        if ``lmin > lmin_signal``). ``signal_band=True`` puts it in the theory
        side of the fit, with the weights of this run, so a wrong fiducial
        does not bias it. The theory must then be right up to ``lmax_signal``.
        The alternative is a buffer: estimate a few bin widths or ~1/fsky
        multipoles beyond ``lmax_science`` and drop those rows from ``W``,
        ``d`` and ``F_b``, at the price of larger errors.

        **Multi-spectrum.** For ``nspectra > 1`` the window is
        block-diagonal in the sum-over-ℓ operator but the per-ℓ Fisher
        ``F_perell`` carries the full inter-spectrum coupling, so the
        returned ``W`` correctly maps a per-spectrum per-ℓ theory to the
        expected per-spectrum bandpowers. ``F_perell`` scales as
        ``(nspectra·n_ell)²`` — a TQU run at high lmax is expensive; use
        the buffer approach above to bound it.

        Examples
        --------
        Standard inference workflow:

        >>> fisher = Fisher("config.yaml", basis="harmonic")
        >>> fisher.set_binning(bins)
        >>> fisher.run()
        >>> W = fisher.get_bandpower_window_function()
        >>> F_b = fisher.get_fisher_matrix()
        >>> # In the MCMC loop:
        >>> mu = W @ cl_theory_per_ell        # expected bandpower
        >>> r = data_bandpower - mu           # residual
        >>> neg2lnL = r @ F_b @ r             # quadratic form

        See Also
        --------
        get_window_matrix : Bin-to-bin window for convolved mode.
        get_fisher_matrix : Inverse covariance for the bandpower likelihood.
        """
        # _compute_per_ell_fisher() is collective; all ranks must
        # enter together. Only rank 0 returns W; workers return None.
        if not hasattr(self, "bins") or self.bins is None:
            if self.rank == 0:
                raise ValueError(
                    "Bandpower window requires binning. Call set_binning() before run()."
                )
            return None

        # Broadcast rank 0's decisions so all ranks branch identically.
        cached = getattr(self, "_bandpower_window", None)
        provided = bool(self.comm.bcast(per_ell_fisher is not None, root=0))
        has_cached = bool(self.comm.bcast(cached is not None, root=0)) and not provided
        if has_cached:
            return self._window_columns(cached, signal_band)

        if not provided:
            per_ell_fisher = self._compute_per_ell_fisher()

        # Only rank 0 has self.fisher and the reduced per_ell_fisher
        # populated; workers return None.
        if self.rank != 0 or self.fisher is None:
            return None

        # Build Q (sum-over-ℓ-in-bin operator). For nspectra > 1 both F_b and
        # F_perell are block-ordered spectrum-major (all bins/ℓ of spectrum 0,
        # then spectrum 1, ...), so Q is block-diagonal with the same
        # single-spectrum block per spectrum. np.kron reduces to the plain
        # block when nspectra == 1, keeping that path bit-identical.
        lmin = self.params.lmin
        n_ell = self.params.lmax - lmin + 1  # ell indices lmin..lmax
        Q_block = np.zeros((self.bins.nbins, n_ell), dtype=np.float64)
        for b, (lo, hi) in enumerate(zip(self.bins.lmins, self.bins.lmaxs)):
            Q_block[b, lo - lmin : hi - lmin + 1] = 1.0
        Q = np.kron(np.eye(len(self.spectra_list)), Q_block)

        # W = F_b^{-1} @ Q @ F_perell
        W = cholesky_solve(cholesky_factor(self.fisher), Q @ per_ell_fisher)
        self._bandpower_window = W
        return self._window_columns(W, signal_band)

    def _window_columns(self, W, signal_band: bool) -> np.ndarray | None:
        """``W``, with the columns outside the inference window if asked."""
        if self.rank != 0 or not signal_band:
            return W if self.rank == 0 else None
        if getattr(self, "_outer_window", None) is None:
            self._outer_window = cholesky_solve(
                cholesky_factor(self.fisher), self._outer_response()
            )
        n_params, nspectra = len(W), len(self.spectra_list)
        wide = self._outer_window.reshape(n_params, nspectra, -1).copy()
        window = slice(self.params.lmin, self.params.lmax + 1)
        wide[:, :, window] = W.reshape(n_params, nspectra, -1)
        return wide.reshape(n_params, -1)

    def _outer_response(self) -> np.ndarray:
        """``½ tr(P_b C⁻¹ P_ℓ C⁻¹)`` for the ℓ outside the inference window.

        ``P_ℓ`` is a sum over modes, so this is the quadratic estimator applied
        to each harmonic mode as if it were a map. Shape ``(n_params,
        nspectra·(lmax_signal + 1))``, zero inside the window. Rank 0 only.
        """
        params, L = self.params, self.lmax_signal
        layout, manager = SlotLayout(self), self.collection.spectra_manager
        floors = np.maximum(params.lmin_signal, [f.spin for f in self.collection.fields])
        ells = [*range(min(floors), params.lmin), *range(params.lmax + 1, L + 1)]
        response = np.zeros((self.n_params, len(self.spectra_list), L + 1))
        if not ells:
            return response.reshape(self.n_params, -1)

        # One map per slot and mode; the modes of a multipole are contiguous.
        # shortcut: holds n_pix x (modes outside the window) in memory, split
        # into batches of multipoles if that ever exceeds the basis itself.
        _, theta, phi = self._signal_source()
        starts = np.cumsum([0] + [2 * ell + 1 for ell in ells])
        n_components = [2 if f.spin else 1 for f in self.collection.fields]
        rows = np.cumsum([0] + [n * len(t) for n, t in zip(n_components, theta)])
        maps = np.zeros((rows[-1], layout.n_slots, starts[-1]))
        slot = 0
        for i, field in enumerate(self.collection.fields):
            for ell, start, stop in zip(ells, starts, starts[1:]):
                if ell < floors[i]:
                    continue
                V = harmonic_operator(
                    theta[i], phi[i], spin=field.spin, lmin=ell, lmax=ell
                )
                # The operator's E and B are minus healpy's, which the spectra use.
                V = -V if field.spin else V
                for c, modes in enumerate(np.split(V, n_components[i])):
                    maps[rows[i] : rows[i + 1], slot + c, start:stop] = modes.T
            slot += n_components[i]
        maps = maps.reshape(rows[-1], -1)
        side = self._signal_side
        if side is not None:
            maps = restrict_data(maps, side.W, side.scaling)
        z1 = self._weight(maps, MapSet.ONE)
        z2 = self._weight(maps, MapSet.TWO) if params.do_cross else z1
        z1, z2 = (z.reshape(len(z), layout.n_slots, -1) for z in (z1, z2))

        smoothing = manager.compute_smoothing_factors(self.collection.beam_manager, L)
        shape_w = Bins.fromdeltal(1, L, 1).shape_weights(
            getattr(params, "output_convention", "Cl")
        )
        for p in range(self.n_params):
            s, b = divmod(p, self.bins.nbins)
            if self._cached_sparse_coo_data is not None:
                r, c, v = self._cached_sparse_coo_data[s, b]
                left, right = z2[r], v[:, None, None] * z1[c]
            else:
                left = z2
                P_b = self.get_derivative(layout.labels[s], b)
                right = np.tensordot(P_b, z1, axes=1)
            for t, entry in enumerate(layout.entries):
                pairs = {pair for i, j in entry for pair in ((i, j), (j, i))}
                per_mode = sum((left[:, i] * right[:, j]).sum(axis=0) for i, j in pairs)
                response[p, t, ells] = 0.5 * np.add.reduceat(per_mode, starts[:-1])
        for t, label in enumerate(layout.labels):
            response[:, t] *= shape_w * smoothing[label][: L + 1]
        return response.reshape(self.n_params, -1)

    def get_effective_ells(self) -> np.ndarray | None:
        """Effective multipole per bin: the inverse-variance-weighted window
        centroid (ADR-0019).

        For each spectrum block, normalises the bandpower window rows to sum to
        one (they already do, via ``W · Qᵀ = I``) and takes ``ℓ_eff(b) = Σ_ℓ
        W̃[b,ℓ] · ℓ`` over that spectrum's own ℓ columns. Because the window is
        built from the shape-weighted derivative, the centroid is reported in
        the active ``output_convention``; because it carries the per-spectrum
        noise, TT/EE/BB land at different effective multipoles.

        Returns
        -------
        np.ndarray or None
            Effective multipoles, shape ``(nspectra·nbins,)`` (block-ordered
            spectrum-major, matching ``get_bandpower_window_function``).
            ``None`` on worker processes (rank != 0).

        Raises
        ------
        ValueError
            If called before a completed Fisher run.
        """
        # Broadcast rank 0's run-state so every rank raises together or every
        # rank enters the collective get_bandpower_window_function() below.
        # Raising on rank 0 alone (before the collective) would deadlock the
        # workers inside _compute_per_ell_fisher (ADR-0019 MPI note).
        is_run = bool(self.comm.bcast(getattr(self, "fisher", None) is not None, root=0))
        if not is_run:
            raise ValueError(
                "get_effective_ells requires a completed Fisher run. Call run() first."
            )

        W = self.get_bandpower_window_function()
        if self.rank != 0 or W is None:
            return None

        lmin = self.params.lmin
        n_ell = self.params.lmax - lmin + 1
        nbins = self.bins.nbins
        ells = np.arange(lmin, lmin + n_ell, dtype=np.float64)
        nspectra = len(self.spectra_list)
        eff = np.empty(nspectra * nbins, dtype=np.float64)
        for s in range(nspectra):
            Wb = W[s * nbins : (s + 1) * nbins, s * n_ell : (s + 1) * n_ell]
            eff[s * nbins : (s + 1) * nbins] = (Wb @ ells) / Wb.sum(axis=1)
        return eff

    def _compute_per_ell_fisher(self) -> np.ndarray:
        """
        Compute the per-ℓ Fisher matrix using the current configuration.

        Triggers a Fisher computation with delta_ell=1, reusing the
        existing setup (basis, beams, covariance) by re-invoking the
        compute() phase with binning temporarily set to per-ℓ.

        Returns
        -------
        F_perell : np.ndarray, shape (n_ell, n_ell)
            Per-ℓ Fisher for ell=2..lmax.
        """
        self.log("Computing per-ℓ Fisher for bandpower window function...", level=2)
        saved_bins = self.bins
        saved_fisher = self.fisher
        saved_n_params = self.n_params
        saved_expected_y = self.expected_y
        saved_cached = getattr(self, "_cached_binned_derivatives", None)
        saved_coo = getattr(self, "_cached_sparse_coo_data", None)
        try:
            self.bins = Bins.fromdeltal(self.params.lmin, self.params.lmax, 1)
            self.n_params = len(self.spectra_list) * self.bins.nbins
            self.fisher = np.zeros((self.n_params, self.n_params))
            # Drop binned-derivative cache so per-ℓ run rebuilds its own
            self._cached_binned_derivatives = None
            self._cached_sparse_coo_data = None
            self.compute()
            F_perell = self.fisher.copy()
        finally:
            self.bins = saved_bins
            self.fisher = saved_fisher
            self.n_params = saved_n_params
            self.expected_y = saved_expected_y
            self._cached_binned_derivatives = saved_cached
            self._cached_sparse_coo_data = saved_coo
        return F_perell
