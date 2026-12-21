# ADR-0021: Likelihoods are modules on a shared base; the alm likelihood refuses a singular M

## Status

Accepted (2026-12-21).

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
