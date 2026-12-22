# ADR Index

Architectural decisions for CosmoForge. The **Decision** of an accepted
ADR is immutable: changes to what was decided require a new ADR that
supersedes or extends the earlier one. Implementation amendments
(documenting how the decision was realised, dated follow-up work, or
clarifications that don't alter the original decision) are recorded
in an "Update (YYYY-MM-DD)" section appended to the original ADR.

See [`CONTEXT.md`](../../CONTEXT.md) for the domain language used in these
ADRs, and [`docs/agents/domain.md`](../agents/domain.md) for the
agent-facing convention that governs when an ADR should be written.

## By topic

### Basis architecture
- [ADR-0002 — Computation basis abstraction](0002-computation-basis-abstraction.md). `HarmonicBasis` and `PixelBasis` behind a `ComputationBasis` ABC; replaces the legacy "compression" framing.
- [ADR-0003 — Pixel basis direct mode and `method="auto"`](0003-pixel-basis-direct-mode.md). Direct pixel-space path bypassing V; cost-based selector compares `n_modes³` vs `(n_bins+1)·n_pix³`. fsky ≈ 0.35 crossover.
- [ADR-0020 — Filters are restriction to the operator's range, unified with compression](0020-filters-as-restriction-to-range.md). A pixel-space filter is a subspace: the analysis runs inside `range(F)`, recorded as the operator's thin SVD, with the ridge kept only as a test oracle. One seam per object, always the end object (`V` once, `S` once, the binned `E_b` once per bin). Field-block structure is off wholesale under a filter, and the basis layer's `n_components` is documented as a *field* count.
- [ADR-0018 — Auto basis is the true default; `compression=` → `basis=`](0018-auto-basis-default-and-kwarg-rename.md). Realises ADR-0003's auto default at the orchestration layer; renames the constructor kwarg; establishes the post-1.0 deprecation-shim policy (retires ADR-0002/0013 no-shim precedent).


### Likelihoods
- [ADR-0021 — Likelihoods are modules on a shared base; the alm likelihood refuses a singular M](0021-likelihoods-as-modules-on-a-shared-base.md). `BaseLikelihood` owns the grid/MPI/I/O workflow; `PICSLike` and `ALMSLike` are modules of `picslike`. `ALMSLike` reproduces PICSLike's `χ²` and `ln L` exactly, also when `V N⁻¹ Vᵀ` is singular to working precision; only `â` and `N_h` then raise.

### Systematics and foregrounds
- [ADR-0022 — A data model for systematics and foregrounds, served by generic QML accessors](0022-systematics-data-model.md). Systematics and foregrounds are placed in `d = F[A(s+f) + Bn + t + u]`, a documented concept mapped onto existing inputs, with the conditions for an unbiased and optimal estimate. No systematic-specific API: `Fisher` exposes the QML kernel, derivatives, model covariance (`MapSet`) and `to_analysis_space`, and the docs carry the bias/sandwich recipe. `signal_operator` followed in ADR-0023.
- [ADR-0023 — `signal_operator`, a pixel-space operator on the signal](0023-signal-operator.md). A known `A` (varying gain, angle, T→P leakage, asymmetric beam) enters as `A S Aᵀ` and `A P_b Aᵀ`, after the beam and before the filter, exact on the harmonic basis too. Square on the active pixels, or wide to read outside the mask. The equivalent `A⁻¹` recipe stays documented.

### Numerical stability and linear algebra
- [ADR-0001 — Stable SMW form](0001-stable-smw-form.md). `M (I + ΛM)⁻¹` replaces the unstable subtractive form `M − M K⁻¹ M` for the projected inverse at high SNR.
- [ADR-0008 — Linalg single source of truth](0008-linalg-single-source-of-truth.md). All dense linear algebra routes through `cosmocore/basics/linalg.py` wrappers (`cholesky_factor`, `cholesky_solve`, `matrix_inverse_symm`, etc.).

### Performance
- [ADR-0004 — Sparse-COO derivatives](0004-sparse-coo-derivatives.md). Sparse-COO storage for harmonic-basis derivative matrices; reduces Fisher trace evaluation to O(lmax⁴).

### Bandpower / binning / inference
- [ADR-0005 — Bandpower window matrix](0005-bandpower-window-matrix.md). Window matrix exposed for parameter-level inference; downstream likelihoods can convolve theory consistently.
- [ADR-0007 — `Bins` class attribution](0007-bins-attribution.md). Implementation adapted from xQML (Vanneste+ 2018, GPLv3). Includes the Bond/Jaffe/Knox initial-binning vs rebinning distinction.
- [ADR-0019 — The bandpower shape function lives in the binning operator](0019-bandpower-shape-function.md). The binning weights `w_ℓ` declare the in-bin spectrum shape; `output_convention` selects it and is therefore an *estimator* setting (`Dl` estimates `D_b` natively, no post-hoc scalar — a scalar on a collapsed bin cannot be exact). The effective multipole is the centroid of the realised window, computed on `Fisher`, never the bin midpoint.
- [ADR-0024 — Iterating the fiducial without a model](0024-iterating-the-fiducial.md). `set_fiducial` changes the spectra of a completed run; `iterate_fiducial` takes Newton steps on the likelihood score in a few smooth functions of ℓ that rescale the slot matrix `C_ℓ`, so any set of fields stays a valid covariance. Fits should take F at the fitted theory (`get_fisher_matrix_at`), because F at an iterated fiducial biases them low.

### Conventions and APIs
- [ADR-0006 — Physical C_ℓ inputs](0006-physical-cl-convention.md). Standard CAMB/CLASS-style C_ℓ; the `(2ℓ+1)/(4π)` factor is absorbed into the Legendre basis functions, not pre-multiplied onto inputs.
- [ADR-0009 — Multipole-range API](0009-multipole-range-api.md). Multipole-range type; accepted 2026-05-07 (implementation tracked as backlog item #4).
- [ADR-0010 — Per-spectrum multipole windows](0010-per-spectrum-multipole-windows.md). **Proposed (deferred).** Per-spectrum-key multipole bands for heterogeneous joint analyses.
- [ADR-0011 — SymmetryMode for cross-EB](0011-symmetry-mode-cross-eb.md). `SYMMETRIC` default (GC averaged) vs `DIRECTIONAL` (GC/CG kept separate) for spin-2 × spin-2 cross-component spectra.
- [ADR-0013 — `SpectrumKey` is the single public identity for spectra](0013-spectrum-key-public-identity.md). Frozen-dataclass `SpectrumKey(comp_i, comp_j, kind, spins=...)` replaces the legacy `(comp_i, comp_j, mode)` triple across all keyed APIs; Numba kernels keep int-mode signatures.

### Inputs, outputs, and persistence
- [ADR-0015 — Opt-in persistence](0015-opt-in-persistence.md). No computed quantity is written unless the caller provides an output path; `out*` defaults become `None` and the four write helpers no-op on a falsy path. Hard cut from the old write-by-default behaviour.
- [ADR-0016 — Fisher→Spectra handoff transport](0016-fisher-spectra-handoff-transport.md). In-memory alias of the live Fisher's covariances is the primary handoff; the `out*` files remain a dormant read adapter (two-job transport). Whole-Fisher serialization deferred (unpicklable comm/logger; window-fns re-invoke `compute()`).
- [ADR-0017 — File-or-array loading seams](0017-file-or-array-loading-seams.md). Two adapters per input seam (params path + injected in-memory object). Invariant per seam: contract identity (injected == reader output), one convergence + validation point, pure parsers stay pure. Satisfied by either a dedicated `_resolve_<input>()` on the seam-owning class (`mask`/`noise_cov` on `Core`, `maps` on `Spectra`) or reuse of an existing collaborator that already converges + validates (`cls_data`/`fiducial_cls` via `set_cls`). Fixed injection-kwarg vocabulary (`mask`, `noise_cov1/2`, `maps1/2`, `cls_data`, `fiducial_cls`, `beam`). Adopts the two-layer (high/low) interface split. Amended 2026-07-08 (A3–A4): mechanism vs invariant; amended 2026-09-09 (filters): `pixel_filter`, `maps_prefiltered`, `noise_prefiltered` join the vocabulary, the first as a one-adapter input with no path to shadow.

### Packaging and runtime
- [ADR-0012 — Optional `mpi4py` via stub dispatch](0012-optional-mpi-via-stub-dispatch.md). Single import boundary at `cosmocore._mpi`; `mpi4py` becomes an opt-in `mpi` extra; CI matrix exercises both branches.
- [ADR-0014 — MPI broadcast and shared-memory conventions](0014-mpi-broadcast-and-shared-memory.md). `_shared_array` (read-only, intra-node zero-copy) vs `_bcast_array` (writable or > 2 GB buffer) vs `comm.bcast` (Python objects, ≤ 2 GB); window lifecycle owned by `MPISharedMemoryMixin`.

## Status snapshot

| Status | ADRs |
|---|---|
| Accepted | 0001, 0002, 0003, 0004, 0005, 0006, 0007, 0008, 0009, 0011, 0012, 0013, 0014, 0015, 0016, 0017, 0018, 0020, 0022, 0023, 0024 |
| Proposed / deferred | 0010, 0019 |
| Superseded | — |

No supersession chains in place; all current ADRs are additive.

## Adding a new ADR

Next free number is **0024**. Use the pattern `NNNN-kebab-title.md`.

1. First line: `# ADR-NNNN: {title}`.
2. Sections: **Status** (Accepted / Proposed / Superseded; date and merge target if known), **Context**, **Decision**, **Consequences**. Optional: **References**, **Validation**, **See also** (related memory files and code paths).
3. Write a new ADR when the decision is **hard to reverse and surprising without context** — not for routine choices that are obvious from the code.
4. Update this index when adding (topic placement + status table).
5. If the new ADR supersedes or modifies an earlier one, link both directions: the new ADR's Status references the old; the old ADR's Status appends a "Superseded by ADR-NNNN" note. Add a row to the supersession chain table above when this happens.

## Amending an existing ADR

For implementation amendments that don't change the Decision (dated
follow-up notes, references to the PR that realised the decision,
clarifications, deprecation notices on now-removed flags), append an
``## Update (YYYY-MM-DD)`` section at the bottom of the original ADR.
The Decision section itself stays untouched; readers see the
chronology by reading top-to-bottom.

Anything that changes *what was decided* — flag semantics flipped,
the cost model replaced, a different basis chosen — requires a new
ADR per the supersession protocol above.
