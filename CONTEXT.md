# CONTEXT.md — CosmoForge

Domain glossary for the CosmoForge QML / likelihood toolkit. Use these terms verbatim
in issue titles, plans, hypotheses, and test names. Do not paraphrase.

## Subpackages

- **cosmocore** — Core library: computation basis, pixel/harmonic transforms, basics, fields, core algebra.
- **qube** — QML estimator. Fisher matrix construction (`fisher.py`) and power-spectrum estimation (`spectra.py`).
- **picslike** — Pixel-space Gaussian likelihood over a parameter grid.

## Orchestration classes

- **Core** — Abstract base shared by `Fisher`, `Spectra`, `PICSLike`. Owns field initialisation, pixel geometry, noise covariance loading, beam/spectra config, and `setup_computation_basis()`.
- **Fisher** — Builds and inverts the QML Fisher matrix; trace evaluation is per-bin. Optionally caches binned derivatives for re-use by `Spectra`.
- **Spectra** — Evaluates `q_b` per simulation, applies the chosen normalisation (`mode=…`), subtracts noise bias for auto-spectra, supports cross-correlation via independent C₁, C₂ filtering.
- **PICSLike** — Evaluates the pixel-space Gaussian log-likelihood `−½(dᵀ C⁻¹ d + ln|C|)` over a parameter grid; uses the SMW fast path on harmonic basis and the direct path on pixel basis.
- **FieldCollection** — Groups one or more `BaseField` instances (`ScalarField`, `PolarizationField`), auto-derives the relevant auto/cross spectra, and carries per-component multipole floors `lmin_signal`.
- **High-level interface** — The orchestration classes above: config-driven (`InputParams`), own MPI, caching, and the resolution of every pipeline input (from a file path in the config or an injected in-memory object; ADR-0017).
- **Low-level interface** — The library modules (`in_out`, `beam`, `fields`, `basis`, `basics`): importable functions taking explicit values, independently runnable without the framework. File readers are parsers (path → array), not validators. The `InputParams`-free boundary is being realised incrementally (ADR-0017).

## QML estimator

- **QML** — Quadratic Maximum Likelihood estimator for CMB power spectra. Optimal under Gaussian assumptions.
- **Fisher matrix (F)** — Information matrix, used both as covariance of the deconvolved estimator and as the bandpower window matrix W in convolved mode.
- **Window matrix (W)** — Equal to F. Used to convolve theory predictions when `mode="convolved"`.
- **Output modes** — Three normalisation conventions of `Spectra.get_power_spectra(mode=...)`:
  - `"deconvolved"`: F⁻¹ q (standard C_ℓ estimates, covariance F⁻¹).
  - `"decorrelated"`: F⁻¹ᐟ² q (uncorrelated bandpowers, covariance I).
  - `"convolved"`: q + W (raw, must convolve theory).
  When a filter or mask empties bins, F is singular and only `"convolved"` is available: the other two raise `ValueError` naming the near-empty bins (issue #105).
- **q vector** — Raw quadratic estimator output before normalisation.
- **Fiducial** — The spectra the signal covariance is built from. `set_fiducial` changes those of a completed run inside `[lmin, lmax]`; the signal outside stays (ADR 0024).
- **Score** — Gradient of ln L in the bandpowers at the fiducial: q minus its full expectation (noise and all signal). `Spectra.get_score()`.
- **Fiducial iteration** — `Spectra.iterate_fiducial()`: Newton steps on the score in a few smooth functions of ℓ. Not the per-bandpower maximum-likelihood iteration, whose F biases later fits (ADR 0024).

## Computation basis

- **ComputationBasis** — Abstract base for the basis in which signal/noise are represented. Concrete: `HarmonicBasis`, `PixelBasis`.
- **basis_manager** — Manages basis state and transforms.
- **HarmonicBasis** — Modes ordered by |m|, not ℓ. SMW kernel path; cost scales as O(n_modes³).
- **PixelBasis** — Pixel-space algebra. Two internal modes: **direct** (no V; signal matrix and derivatives built via Legendre kernels, selected when no `epsilon` / `mode_fraction` is passed) and **compressed** (V with eigenmode truncation). Direct-mode cost ≈ `(n_bins+1)·n_pix³` per setup.
- **`method="auto"`** — The default computation-basis selection, both for `setup_computation_basis()` and for the `Fisher`/`Spectra`/`PICSLike` constructors when `basis` is unset (`basis=None`; ADR-0018). Cost-based selector (ADR-0003): compares `n_modes³` (harmonic) against `(n_bins+1)·n_pix³` (pixel-direct) and picks the cheaper. `n_pix = n_modes` at fsky ≈ 0.35. Auto only selects a basis for auto-spectra; with `do_cross=True` the default stays on the traditional no-basis path (the basis layer has no second noise covariance). Explicit opt-out to that path is `basis=False`.
- **V operator** — Maps pixels → modes. Spin-0 uses normalised `legendre_plm`; spin-2 uses `scale_ell = sqrt((2ℓ+1)/(4π))`.
  Spin-2 layout: rows `[E modes | B modes]`, cols `[Q pixels | U pixels]`.
- **Λ (Lambda)** — Block-diagonal signal covariance in the harmonic basis. Spin-0 diagonal; spin-2 has 2×2 blocks (EE, BB, EB) at each (ℓ, m). For cross-component spin-2×spin-2 pairs in DIRECTIONAL mode the two off-diagonal blocks carry separate GC and CG values (`_build_lambda_block_spin2` accepts `C_GC` and `C_CG` independently); in SYMMETRIC mode a single `C_EB` fills both.
- **â (alm estimate)** — The generalised-least-squares harmonic estimate `â = N_h V N⁻¹ d`, with `N_h = (V N⁻¹ Vᵀ)⁻¹` the **harmonic noise covariance**. Gaussian with covariance `Λ + N_h`; the data product of `ALMSLike` (ADR-0021). Computable only when `M = V N⁻¹ Vᵀ` is well conditioned, which depends on mask and `lmax` together; the likelihoods use a triangular root of `M` and do not need it. Not the naive projection `V d`.
- **Real alm** — The rows of `V`: per field, one row for `m = 0` and a cosine and a sine row per `|m|` (m-ordered, see `ell_mode_index`), named by a **mode table** (`label`, `spin`, `ell`, `m`; `m < 0` is the sine row). Against healpy: `a_ℓ0 = s r_ℓ0`, `a_ℓm = s (r_cos − i r_sin)/√2`, with `s = −1` for E and B, i.e. the basis's E and B are minus healpy's (why `Λ` carries `−C_ℓ^TE`). Convert with `cosmocore.basis.real_alm_to_healpy` and its inverses; never compare rows to healpy `a_ℓm` directly.
- **SMW** — Sherman-Morrison-Woodbury. Used to invert (S+N) without forming the full pixel-space matrix. Stable form: `M(I + ΛM)⁻¹` (not `M − M K⁻¹ M`).
- **m-block compression** — `compress=True, delta_m=0` treats K as block-diagonal in m. **Exact** for azimuthally symmetric masks (Oh/Spergel/Hinshaw 1999); approximation only for generic masks where the mask induces m–m' coupling. ~lmax² speedup. Currently single-field spin-0 only. Reachable from the public API as `basis={"method": "harmonic", "compress": True}`.
- **Field block-diagonal K** — Auto-detected when no cross-spectra and noise is independent per field. Exact, no flag.
- **`n_components` (basis layer)** — A **field** count, not a component count in the *Sky geometry* sense below: `n_components = len(self._theta_tuple)` counts pointing sets, and `_n_pix_per_component` doubles for spin-2, so one QU "component" block holds both Q and U. The name is a misnomer, documented rather than renamed in 1.3.0 (ADR 0020); a rename is breaking on a public basis attribute and would need an ADR-0018 shim. Consequence: everything the basis layer indexes per "component" (`_pix_offsets`, `_V_blocks`, field-block detection) is field-granular, so a Q-U mixing filter never leaves its block and only a T-P mixing one crosses a block boundary.

## Filters (ADR 0020)

- **Filter** — A linear pixel-space operator `F` the data has already been through (scan-polynomial removal, harmonic deprojection, template regression, hits weighting), declared to the estimator as `pixel_filter=` on `Fisher`, `Spectra` and `PICSLike`. Realised as a frozen `cosmocore.filters.Filter` record holding the thin SVD `F = U Σ Wᵀ` truncated at the rank threshold. Never the *act* of filtering: CosmoForge does not filter maps, it analyses maps that were filtered.
- **Restriction** — How a filter enters: the analysis is carried out inside `range(F)`, in `r = rank` dimensions, rather than by conjugating `n × n` objects and regularising the null space. Raw inputs restrict as `Σ Wᵀ d`, matrices as `Σ (Wᵀ X W) Σ`. `cosmocore.basics.restrict` / `restrict_data` are the primitives.
- **Conjugation** — The dense alternative, `C → F C Fᵀ` plus a ridge on the null space. Not a library path; kept as the acceptance-test oracle, and then only on the **truncated** operator `F_trunc = U_k Σ_k W_kᵀ`, because an oracle built on the full `F` is a different estimator.
- **Rank threshold** — The user-exposed bias/variance knob deciding how much of `F` survives. Two knobs at two layers: `template_epsilon` on the `cosmocore.filters` constructors (relative cut on the template stack) and `range_epsilon` **or** `range_rank` on `Filter` (mutually exclusive, cut on `F`'s own singular values). Applied to `F`, never to `C`. There is deliberately no default. `range_epsilon` clips at **`MIN_RANGE_EPSILON`** (`sqrt(eps)`, about 1.5e-8) with a warning, because internal coordinates carry `Σ` and the restricted covariance therefore carries `Σ²`: conditioning goes as `range_epsilon⁻²`.
- **Projector vs graded** — A projector has every kept singular value equal to 1, so `U` *is* `W` (the same object) and `Σ = I`; deprojection and purification are projectors. A graded filter has a non-trivial `Σ`: a transfer function, a soft high-pass, hits weighting. The distinction is stored on the record, not inferred, because raw and pre-filtered inputs must land in identical coordinates for a projector.
- **Pre-filtered input** — An input array that already carries the filter, declared with `maps_prefiltered` / `noise_prefiltered` and restricted with `Uᵀ` instead of `Σ Wᵀ`. `noise_prefiltered` means "the covariance of the noise in the maps as handed", never "the filter whitened my noise". Identical to the raw convention for a projector; different by `Σ²`, hence a different noise model, for a graded filter.
- **No-op control** — Hits weighting. Diagonal and positive, hence invertible, and a conjugated estimator is invariant under invertible maps, so restriction must leave the answer unchanged. It is the control that shows the machinery is transparent when it should be, not a filter anyone needs to apply.

## Systematics (ADR 0022)

- **Data model** — `d = F[A(β)(s + f) + B(β)n + t(β) + u]`: the one form every systematic and foreground is placed in. A concept, not a class: each term maps onto an existing input, and "can CosmoForge handle X?" means "which term is X?". _Avoid_: systematics framework, systematics object.
- **Additive pattern** `t` — A fixed map added to the data (sidelobe pickup, mean foreground residual). Its amplitude is subtracted when known, given a Gaussian prior through `noise_cov`, or given a flat prior by deprojection (ADR 0020). _Avoid_: offset, contamination.
- **Signal operator** `A` — A linear operator acting on the sky signal only (gain, polarisation angle, T→P leakage, beam, pointing). Distinct from a **Filter**, which acts on signal and noise together. Isotropic ones are spectrum transforms. Anisotropic ones (values that vary over the sky) couple multipoles and enter as `signal_operator=`, after the beam and before the filter (ADR 0023).
- **Source pixels** — The pixels a signal operator reads: the active pixels (**square** operator) or the full sky at `nside_src >= nside` (**wide** operator). The signal is a model, so it can be evaluated outside the mask.
- **Noise operator** `B` — A linear operator acting on the noise only; it enters as `noise_cov = B N Bᵀ`.
- **Random additive systematic** `u` — A zero-mean additive term with known covariance `Σ`, inside the filter like the noise; it enters as `noise_cov + Σ`.
- **Systematic parameter** β — What the systematic depends on. Either a fixed unknown constant (a nuisance parameter) or drawn per detector or scan (hierarchical, making the data a mixture). _Avoid_: nuisance (as a synonym; a nuisance parameter is one kind of β).
- **Map set** — One of the two inputs of a cross-spectrum, `maps1`/`noise_cov1` or `maps2`/`noise_cov2`, selected by `MapSet.ONE` / `MapSet.TWO`. Not a set of simulations. _Avoid_: leg, split.
- **QML kernel** `E_b` — The matrix whose quadratic form in the analysis-space data is the raw bandpower, `y_b = z₁ᵀ E_b z₂`; it is `½ P_b` there, and `2 tr(E_b K E_b' K) = F_bb'`.
- **Analysis coordinates** — The data as the estimator sees them, `z = Q d`: active pixels, restricted to the filter's range, then **weighted** by the inverse covariance (`C⁻¹ d`, `C_c⁻¹ Uᵀ d` or `V C⁻¹ d`). Not the plain basis projection. User-supplied patterns and covariances must be brought there before they meet `E_b`.
- **Model covariance** `K` — The covariance of the analysis-space data under the fiducial model: `C⁻¹`, `C_c⁻¹` or `V C⁻¹ Vᵀ`.

## Basis-native vs pixel-space methods

Naming convention introduced by ADR-0002 (vocab debt, PR #32):

- **Bare method name** (`get_inverse`, `get_logdet`, `quadratic_form`, `to_basis`) — operates in the basis's **native** space. On `HarmonicBasis` this is mode-space; on `PixelBasis` direct mode this is pixel-space.
- **`_full_` prefix** (`get_full_logdet`, etc.) — operates in **pixel-space** regardless of basis. On `PixelBasis` direct mode these coincide with the bare form; on `HarmonicBasis` they reconstruct the pixel-space quantity via SMW.

Other renamed vocabulary (use these, not the legacy names):

- **`dim`** — basis dimension (was `n_kept`).
- **`to_basis(d)`** — project a pixel-space vector into the basis (was `compress_data`).
- **`prepare_for_basis(C_ell)`** / **`BasisPrepared`** — pre-computed per-spectrum-point factor used by `quadratic_form` and `get_logdet` (was `prepare_smw` / `SMWPrepared`).
- **`quadratic_form(d1, d2, C_ell)`** — `d1ᵀ C⁻¹ d2` in the basis (was `compute_quadratic_form`).
- **`get_logdet(C_ell)`** — `ln|C|` in the basis (was `get_compressed_logdet`).

## Binning

- **Bins** — Bandpower binning class in cosmocore. `Bins.fromdeltal(lmin, lmax, delta_ell)`. Knows bin geometry only: edges, widths, shape weights. It does not know where a bandpower sits (see *effective multipole*). Adapted from xQML (must cite Vanneste+ 2018).
- **delta_ell** — Bin width. `delta_ell=1` recovers per-ℓ estimation (the default).
- **Binned derivative** — `dC^b = Σ_ℓ w_{b,ℓ} b²_ℓ dC^ℓ` (beam-smoothed).
- **Bandpower shape function** (ADR 0019) — The weights `w_ℓ` in the binned derivative. They *declare* what the spectrum is assumed to do inside a bin; the estimator returns the amplitude of that shape. `w_ℓ = 1` declares C_ℓ flat in the bin (estimator returns `C_b`); `w_ℓ = 2π/(ℓ(ℓ+1))` declares D_ℓ flat in the bin (returns `D_b`). Selected by `output_convention`, which is therefore an *estimator* setting, not a presentation one: `Cl` and `Dl` measure different observables, and `D_output ≠ scalar × C_output`.
- **Effective multipole** (ADR 0019) — Where a bandpower sits on the ℓ axis: the centroid `Σ_ℓ W̃[b,ℓ]·ℓ` of the estimator's realised window (ADR 0005), normalised in the estimated quantity's own space (`W̃ = W ⊙ w`). *Computed*, not declared — QML applies inverse-variance weighting automatically, so the centroid depends on noise and mask coupling and is knowable only from the per-ℓ Fisher. Differs per spectrum and between `Cl` and `Dl`.
- **Bin midpoint** (`Bins.lmid`) — `(lmin + lmax)/2` for a bin. A cheap label, available with no Fisher run. **Not** the effective multipole, and not a valid C→D conversion point.

## Multipole ranges (ADR 0009)

- **Signal-cov band** `[min(lmin_signal), lmax_signal]` — what the basis represents (V, Λ, S). `lmax_signal` resolves in three steps: an explicit setter (or `basis={"lmax_signal": N}`, which aliases it), then the `lmax_signal:` config key, then `4·nside`. Defined once on `Core`; `Spectra` refuses the setter after construction because it runs its Fisher in `__init__`.
- **Inference window** `[lmin, lmax]` — where C_ℓ vary; outside this band but inside the signal-cov band, the fiducial spectrum is used and the contribution is precomputed into `S_fixed`. V-based paths only: pixel-direct carries the whole signal-cov band in pixel space and never builds `S_fixed` (ADR-0003).
- **Per-component low-ℓ floor** `lmin_signal[i]` — must satisfy `lmin_signal[i] >= |spins[i]|`. Enables direct dipole estimation (`lmin_signal=[1, 2]` for T+QU) and foreground/template handling (`lmin_signal=0`).
- **Constraint chain** — `max(lmin_signal) <= lmin <= lmax <= lmax_signal` enforced at params load.

## Spin and polarisation

- **Spin-0 / spin-2** — Spin-0 covers temperature T; spin-2 covers polarisation Q/U → E/B.
- **Slot** — within a spin-`s` component, an index `0..n_slots(s)-1`. Spin-0 has one slot named **S** (CMB alias: T). Spin-2 has two slots, **G** (parity-even, CMB alias: E) and **C** (parity-odd, CMB alias: B). Current scope: spin-0 and spin-2 only; spin-1 etc. would extend the slot vocabulary.
- **SpectrumKind** — directional ordered slot pair `(slot_i, slot_j)`. Nine values: `SS, GG, CC, GC, CG, SG, GS, SC, CS`. CMB aliases (`TT, EE, BB, EB, BE, TE, ET, TB, BT`) live in `cosmocore.conventions.cmb`, alongside the `to_cmb_canonical(result_dict, *, spins)` helper that re-keys an output dict to T-first ordering regardless of declaration order.
- **SpectrumKey** — `SpectrumKey(comp_i, comp_j, kind, spins=...)`. Passive identifier whose constructor validates kind-vs-spins consistency. Used as both list element (in `spectra_list`) and dict key (in `C_ell_dict`, output spectra dicts). Replaces the pre-Slice-5 `(comp_i, comp_j, mode)` 3-tuple.
- **Canonical direction (symmetric mode)** — declaration order picks the component direction: canonical pair is `(i, j)` with `i ≤ j`. For cross-component spin-2 × spin-2 where `GC` (EB) and `CG` (BE) are physically distinct, alphabetical slot ordering breaks the tie (canonical = `GC`).
- **SymmetryMode** — `SYMMETRIC` (default; collapses `GC` and `CG` to their symmetrised form for cross-component spin-2 pairs, reproducing pre-Slice-5 behaviour) or `DIRECTIONAL` (emits both `GC` and `CG` as separate spectra and uses independent covariance entries). Lives on `Fisher` / `Spectra` (Spectra inherits from its Fisher — ADR-0011), never on `SpectrumKey`.
- **Sign convention** — Spin-0×spin-2 Λ and derivatives carry a minus sign because E = −(₂Y + ₋₂Y)/2.

## Likelihood (PICSLike)

- **PICSLike** — Full Gaussian pixel-space log-likelihood: `ln L = −½ [d^T C⁻¹ d + ln|C|]` evaluated over a parameter grid.
- **ParameterGrid** — Cartesian product of parameter ranges; loads spectra from files; supports fiducial blending and MPI distribution.
- **Fiducial blending** — Outside the inference window `[lmin, lmax]` the covariance uses the fiducial spectrum (not the test point's). Stabilises the inversion at high ℓ and lets foreground/template components live in `S_fixed`.
- **LikelihoodResult** — Stores χ², log-L, best-fit, marginalised likelihoods, confidence intervals; serialisable.

## Sky geometry

- **Component vs field** — A **component** is one map (T, Q, U): it is what the mask columns, the noise-covariance blocks, the map rows and the active-pixel index are indexed by. A **field** is what carries a spin and its own pointing vectors (T is one field; QU is *one* field with two components). For `spins=[0, 2]` there are 2 fields and 3 components. `FieldCollection.n_active` is per-component; `Core.npixs` is per-field. Never use one where the other is meant.
- **Active pixels** — Per component, the pixel indices where that component's mask exceeds 0.5, sorted ascending. The two components of a spin-2 field always share one set (a Q-only mask is not physically meaningful and is rejected).
- **Active-pixel index** — The concatenated `intp` array `[active_pixels[i] + i·npix for i]`, mapping each row of a reduced array to its position in the flattened full-pixel `(nfields·npix)` vector. This *is* the ordering; it is a pure function of the mask and is public.
- **Reduced** — An array restricted to the active pixels and ordered by the active-pixel index. `noise_cov1`/`noise_cov2` are reduced `(n_active, n_active)`; `maps1`/`maps2` are reduced `(n_active, nsims)`. A reduced array is meaningless without the mask that produced it; keeping the two together is the caller's responsibility.

## Inputs and conventions

- **Physical C_ℓ** — Standard CAMB/CLASS values. The `(2ℓ+1)/(4π)` normalisation is absorbed into the Legendre basis functions; `apply_normalization()` is a no-op.
- **Beam (b²_ℓ)** — Beam smoothing absorbed into derivatives. Fisher and q are beam-smoothed.
- **`smoothing_type`** — Cosine-window convention used by `coswinbeam`. Two named variants: `cosine_legacy` (ℓ₁=N_side, Aghanim+2019 / Benabed+2009 — the Planck Legacy default; current `InputParams` default) and `cosine_npipe` (ℓ₁=1, Akrami+2020 — recommended to suppress 857-GHz ringing). Bare `cosine` is a deprecated alias for `cosine_legacy` (emits `DeprecationWarning`); the deprecation alias exists because user YAML configs live outside version control we own.
- **Pixel window (pixwin)** — HEALPix pixel window function; must be applied consistently between sims and theory in MC tests. `apply_pixwin: true` folds it into an analytic beam (`smoothing_type` `none`, `gaussian`, `cosine_*`); a `beam_file` or injected `beam` is used as given and must carry it already. Default False.
- **Bandpower window** — `W = F_b⁻¹ Q F_perell`, the response of each deconvolved bandpower to each theory multipole (ADR-0005). Its columns cover the inference window, or the whole signal-cov band with `signal_band=True`: on a cut sky the signal outside the inference window reaches the edge bins, and a fit must include it on the theory side (ADR-0009). Distinct from the window matrix of the convolved mode, which is `F`.
- **Buffer** — Extra bins estimated at the high-ℓ end *inside* the inference window and dropped from `d`, `W` and `F_b` before a fit. They absorb the signal from above `lmax` at the price of larger errors; the bandpower window over the signal-cov band is the alternative that keeps every bin.
- **Opt-in persistence** (ADR-0015) — No computed quantity (covariances, geometry, Fisher matrix, estimator covariance, error bars) is written to disk unless the caller sets the corresponding `out*` path; an unset path means "do not persist". C_ℓ estimates are additionally writable via the explicit `Spectra.write_power_spectra`.
- **Input injection** (ADR-0017) — Every pipeline input is loadable through two adapters: a file path in `InputParams` or an in-memory object passed as a constructor kwarg (the injected object wins). Fixed kwarg vocabulary: `mask`, `noise_cov1`/`noise_cov2`, `maps1`/`maps2` (Spectra, PICSLike), `cls_data`, `fiducial_cls`, `beam` — each named after the in-memory object it becomes, not the path it shadows. Extended by ADR-0023 with `signal_operator` and by ADR-0020 with `pixel_filter` (an in-memory input with no path to shadow; 1.3.0 ships no YAML expression of a filter) and the two declarations `maps_prefiltered` / `noise_prefiltered`, which describe an input rather than being one.
