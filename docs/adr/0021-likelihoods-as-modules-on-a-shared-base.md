# ADR-0021: Likelihoods are modules on a shared base; the alm likelihood refuses a singular M

## Status

Accepted (2026-12-21). Decision 2 and the saved-data format are superseded by the
last update: the likelihoods no longer need `M` invertible.

## Context

A second likelihood, evaluated on harmonic coefficients instead of pixels, was
prototyped in April 2026 on a local `harmlike` branch: a separate
`cosmoforge.harmlike` package and a `cosmocore.likelihood.BaseLikelihood`.
That branch predates the 2026-05-15 re-rooting of master and was ported by hand.

Two questions had to be settled. First, where likelihoods live, given that more
may follow (a QML-bandpower likelihood and a hybrid of the two are the likely
next ones). Second, what the alm likelihood does when its data product does not
exist.

On the same harmonic basis the alm form gives exactly the number
`PICSLike(basis="harmonic")` already computes through SMW, at the same
`O(n_modes³)` cost per point. Its value is the compressed data product
`â = N_h V N⁻¹ d` with covariance `Λ + N_h`, which marginals over components
(for example B only) and mode selection work on.

## Decision

1. **Layout.** Every grid likelihood subclasses `picslike.base.BaseLikelihood`,
   which owns configuration, map loading, the parameter grid, the MPI scan,
   results and I/O. Each likelihood is a module of the `picslike` package
   (`picslike.py` for pixels, `almslike.py` for alm), not its own package. A
   likelihood becomes a package only when it needs a different dependency set
   or release cadence. `BaseLikelihood` is a module of its own, so that move
   stays mechanical.
2. **Validity.** `ALMSLike` (Alm-based Lossless Masked-Sky Likelihood) requires `M = V N⁻¹ Vᵀ` to be positive
   definite. It raises `ValueError` when `n_modes > n_pix`, or when the
   Cholesky factorisation of `M` fails (a mask or `pixel_filter` removing modes
   the basis keeps). It does not truncate or regularise: a silently dropped
   mode would change the likelihood. `PICSLike` stays the tool for those
   configurations.
3. **Normalisation.** `ALMSLike` adds back the spectrum-independent terms
   (`dᵀN⁻¹d − bᵀN_h b` to `χ²`, `ln|N| + ln|M|` to the log determinant). Its
   `χ²` and `ln L` therefore equal `PICSLike`'s, and the two can be compared or
   combined directly.

## Consequences

- The full alm likelihood duplicates PICSLike's harmonic path numerically. A
  test pins the two together at `rtol = 1e-9` (auto and cross), so a basis
  change that breaks one breaks the test.
- `ALMSLike` reads `HarmonicBasis` internals (`_V_N_inv`, `_V_Ninv_VT`,
  `_N_chol`, `_log_det_N`), as PICSLike's SMW path already does.
- Marginal and conditional likelihoods on `â` are the next step. They are
  methods on `ALMSLike`, not new classes.

## Update (2026-12-21): marginal likelihoods over mode subsets

`ALMSLike(target=...)` keeps a subset `t` of the rows of `â` and evaluates
`â_tᵀ (Λ_tt + N_h,tt)⁻¹ â_t + ln|Λ_tt + N_h,tt|`, the exact Gaussian marginal.
Subsets are named by the config's `labels` (one label is one block of modes)
and an optional ℓ range, or by raw row indices; `get_mode_table()` records
`(label, ell, m)` per row from the basis layout. Only modes the basis keeps can
be selected: multipoles outside it are folded into the effective noise at the
fiducial, which is not the same as marginalising them.

Validation: with no correlation between kept and dropped modes (`Λ_tg = 0`),
integrating the dropped modes out equals deprojecting their pixel templates
(the REML identity), so the marginal matches PICSLike with
`Filter.from_deprojection(V_gᵀ)` up to a θ-independent constant. The test pins
this for B with T and E dropped.

## Update (2026-12-21): conditional likelihoods

`ALMSLike(target=t, condition_on=g)` evaluates `â_t | â_g` with mean
`K â_g`, `K = C_tg C_gg⁻¹`, and covariance `Σ = C_tt − K C_gt`. Everything but
`Λ_tt` depends on `Λ_gg` and `Λ_tg` alone, so it is cached and reused whenever
a grid point's blocks equal the cached ones (an `n²` compare against an `n³`
solve). No flag says "the E sector is fixed": the cache decides from the
numbers, so a grid that moves `Λ_gg` (tensor EE when r varies, or EB ≠ 0
coupling the sets) stays exact and only loses the speed-up. Tests pin
`ln L_marginal(g) + ln L_conditional(t | g) = ln L_joint` for label, ℓ-range and
arbitrary-index partitions, auto and cross, with and without EB.

## Update (2026-12-21): saved compressed data

`ALMSLike.save_data(path)` writes `â`, `N_h`, the offsets and the mode table to
a FITS file, and `ALMSLike(alm_data=path)` reads them back without maps, mask,
noise or basis.

- **FITS, not npz or npy.** The files are meant to be read outside CosmoForge
  too: FITS is language-neutral, keeps everything in one file (HDUs `ALM1`,
  `ALM2`, `N_H`, `CHI2OFF`, `MODES`; identity and convention in the primary
  header) and memory-maps, so a reader can take one block of a large `N_h`.
  A single `.npy` would need pickle; a folder of them is a zipless npz.
- **The basis's real alm are stored as they are**, with the convention written
  in the header, rather than converted to healpy's complex `a_ℓm`. Conversions
  live in `cosmocore.basis` (`real_alm_to_healpy` and inverses), next to `V`,
  whose convention they encode: `a_ℓm = s (r_cos − i r_sin)/√2`, `a_ℓ0 = s r_ℓ0`,
  `s = −1` for E and B (pinned against `hp.alm2map`). On a masked sky `N_h` in
  complex form needs both `⟨a a*⟩` and `⟨a a⟩`; the real `[Re, Im]` covariance
  is offered alongside as the lossless single-matrix form.
- **The reader reuses the basis's `Λ` builder.** The header records the
  basis layout (`LMIN`, `LMAX`, `LMINSIG`, `LMAXSIG`), from which the reader
  rebuilds a `HarmonicBasisBuilder` with no pointings and no noise: `Λ(θ)`
  needs only the mode layout, while rebuilding the full basis would need
  `N⁻¹`, the very cost being saved. A first version rewrote the `Λ` assembly
  from the mode table and missed the basis's symmetric-EB mirror between two
  spin-2 fields; sharing the builder removes that copy. A test pins the
  reader's `Λ` equal to the basis's, with and without EB.

Spectra, beam and grid still come from the config: the file is data, not
theory. Multipoles outside the basis range stay frozen in `N_h` at the
writer's fiducial.

## Update (2026-12-22): the likelihoods do not need N_h

Decision 2 made `ALMSLike` refuse a run whenever `M` could not be inverted. On a
sky cut that happens well before `n_modes > n_pix`. Modes with `ℓ ≤ lmax` can be
combined into functions that live almost entirely behind the mask; `M`'s
eigenvalue for them is tiny but not zero, so `N_h = M⁻¹` is defined but spans more
digits than float64 has. It depends on mask and `lmax` together and not on the
noise or the pixelisation: with polarisation on 54% of the sky at `nside = 16`,
the smallest eigenvalue over the largest is `1e-11` at `lmax = 20` and below
round-off at `lmax = 29`. A 70% band cut is still fine at `lmax = 29`.

- **Root form.** The compressed data are `A`, triangular with `AᵀA = M`, and `z`
  with `Aᵀz = V N⁻¹ d`, from a QR factorisation of the noise-whitened `Vᵀ`. `A`'s
  condition number is the square root of `M`'s, so the hidden modes keep their
  digits.
- **Full likelihood.** With `R = Λ^{1/2}` (block-diagonal in `(ℓ, m)`, so sparse),
  `dᵀC⁻¹d = dᵀN⁻¹d − (Rb)ᵀ(I + RMR)⁻¹(Rb)` and
  `ln|C| = ln|N| + ln|I + RMR|`, with `b = V N⁻¹ d`. The matrix to factor has
  eigenvalues `≥ 1`, whatever `M` is, and `Λ` may be singular (no B signal).
- **Marginals.** A second QR with the other modes first leaves `target`'s own
  `(A, z)` in the last block. It has the values and the scale of the `N_h` form.
- **Conditionals.** Joint minus the marginal of `condition_on`. With `Λ_tg = 0` the
  conditioning set is folded into `target`'s data and reused while `Λ_gg` is
  unchanged; with `Λ_tg ≠ 0` each point factors the joint.
- **What still raises.** `get_alm` and `get_N_h`, when `M`'s reciprocal condition
  number is below `1e-12` (a Cholesky factorisation can succeed on round-off and
  return a meaningless `N_h`). `target`, when `A`'s is (column-normalised): the
  error on `ln L` grows as round-off over that number.
- **Saved data.** The file holds `A`, `Z1` (`Z2`), `DND` and `ln|N|` instead of `â`,
  `N_h` and their offsets (`CFVERS = 2`). Version 1 was never released and is refused.
- **Rejected: `M + εI`.** It is a prior on every mode, so it changes the
  likelihood, and it needs a tuned `ε`.
- **Rejected: a Schur complement of `M` with an eigenvalue cut.** On the 54% mask
  the marginal of B moved by 0.1 in `ln L` between cuts of `1e-13` and `1e-10`.
