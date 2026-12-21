# ADR-0023: Anisotropic signal operators enter through the existing inputs, not a `signal_operator`

## Status

Proposed (2026-12-21). Settles the `signal_operator=A` item that
[ADR-0022](0022-systematics-data-model.md) decision 4 deferred, and replaces
its "pixel basis first" ordering. Relies on the invariance recorded in
[ADR-0020](0020-filters-as-restriction-to-range.md).

## Context

In the data model of ADR-0022, `d = F[A(β)(s + f) + B n + t + u]`, an isotropic
`A` is a spectrum transform. An anisotropic one (a gain, a polarisation angle
or a T→P leakage that varies over the sky) couples multipoles, so no choice of
`C_ℓ` reproduces `A S Aᵀ`. ADR-0022 lists it as the one term with no input, and
expected a `signal_operator=` kwarg acting on `S`, on the derivatives and on
the basis.

## Decision

### 1. For an invertible `A`, transform the inputs; add no kwarg

Take `F = I` first, and write `N` for the full noise covariance (`B N Bᵀ + Σ`
included). Then

```
C = A S Aᵀ + N = A (S + N') Aᵀ,      N' = A⁻¹ N A⁻ᵀ,      d' = A⁻¹ d
```

`d'` has the signal CosmoForge already models and noise `N'`. QML is unchanged
by an invertible map of the data (Tegmark, Taylor & Heavens 1997, eq. 24), so
the run on `(d', N')` **is** the optimal run on `(d, N)` with `A` in the signal
covariance and in the derivatives, `A P_b Aᵀ`. It is not an approximation, and
it is not "correcting the map and hoping": the anisotropic, correlated noise the
correction creates is in `N'`.

| Quantity | Hand in |
|---|---|
| maps | `maps1 = A⁻¹ d` |
| noise covariance | `noise_cov1 = A⁻¹ N A⁻ᵀ` |
| pattern `t` | `A⁻¹ t` |
| filter `F`, raw inputs | `Filter.from_operator(F @ A, ...)` with the two rows above |
| deprojected templates `T` | `Filter.from_deprojection(A⁻¹ T)` |
| cross-spectra | each map set with its own `A₁`, `A₂` |
| beam, spectra, bandpowers | unchanged: they describe the sky `s` |

`A` acts on the beam-smoothed, pixelised sky, on the reduced pixels in
active-pixel order.

### 2. `A(β)` on a grid is one run per β, plus a Jacobian

The likelihood of the original data is

```
ln L(θ, β) = ln L'(θ; d', N') − ln|det A(β)|
```

where `L'` is what `PICSLike` or `ALMSLike` returns on the transformed inputs.
The last term is constant for a fixed `A` and must not be dropped when β
varies: a gain has `ln|det A| = Σ_p ln g_p`. Rotations and pointwise T→P leakage
have determinant one. A prior on β is added by the user.

`ALMSLike(target=...)` is excluded from a scan over β. Its `â` depends on `A`,
so the marginal likelihoods at two values of β are densities of two different
statistics. At fixed `A` it works as usual.

### 3. The harmonic basis is exact, and stays the default choice

`A` couples multipoles in the data, but `S = Vᵀ Λ V` keeps `Λ` diagonal in ℓ and
the derivatives sparse; all the coupling sits in `V N'⁻¹ Vᵀ`, which is dense on
a masked sky anyway. No path needs special handling. The exception is
`compress=True` (m-block compression), already an approximation without azimuthal
symmetry, which an anisotropic `A` breaks: do not combine them.

### 4. Out of scope

- **Non-invertible or badly conditioned `A`.** `A⁻¹` does not exist or amplifies
  noise past double precision. Pointwise gains, angles and leakages are
  invertible as long as no gain is zero; a pixel with no response to the sky
  belongs in the mask.
- **Operators that read outside the active pixels**, such as beam asymmetries
  and pointing offsets near a mask edge. A square matrix on the active pixels
  cannot represent them, whether passed as a kwarg or inverted.
- **T→P leakage without T in the run.** `A` needs T among the fields. Otherwise
  the leaked T is a pattern `t` built from a T map.
- **Leakage of foregrounds only**, such as bandpass mismatch. It is not an `A`:
  it does not act on the CMB. It enters as `t` or `u`.

## Considered alternatives

- **A `signal_operator=` kwarg.** Prototyped: `S → A S Aᵀ` and `V → V Aᵀ` at the
  filter's seams of ADR-0020 is exact on the traditional, pixel-direct and
  harmonic paths, harmonic included. Rejected because, for an invertible `A`, it
  computes the same numbers as decision 1 while adding a kwarg to four classes,
  a second MPI broadcast, a second adoption rule in `Spectra(fisher=)` and new
  guards on field blocks and compression. One kwarg would also force the same
  `A` on both map sets of a cross-spectrum. Reopen it for a concrete
  non-invertible `A`.
- **Precomputing the β dependence.** For `A(β) = Σ_i c_i(β) A_i`, the matrix
  `V Aᵀ N⁻¹ A Vᵀ` is quadratic in the `c_i`, so a grid could skip the basis setup
  at each β. Verified, and not built: the setup costs about as much as a few
  spectra points, and it is shared by every θ at that β. Reopen it if a scan
  has many β and few θ.

## Consequences

- Every deterministic term of the ADR-0022 model now has an input, with no new
  public surface.
- The user builds and inverts `A`. The recipe is in
  `docs/source/tutorials/systematics.rst`.
- The user must keep maps, noise and filter consistent: transforming the maps
  and not the noise is a different, sub-optimal and noise-biased analysis, and
  nothing in the library can detect it.

## Validation

TQU, nside 4, 576 active pixels; per-pixel gain (5 %), angle (3°) and T→Q/U
leakage (1 %) drawn at random, against dense algebra with an explicit
`A S Aᵀ` and `A P_b Aᵀ`:

- Fisher matrix, `y_b` and noise bias, in units of σ_b: below 2e-11 on the
  traditional, harmonic and pixel-direct paths, with `lmax < lmax_signal`;
- cross-spectrum with `A₁ ≠ A₂`: below 2e-11;
- filtered run with `F @ A`: 2.1e-9, against 1.3e-9 for the same filter without
  `A`;
- `PICSLike` `ln L` at three values of β, Jacobian included: within 1e-7
  absolute, on values up to 1.3e5.

Permanent tests: `qube/tests/test_signal_operator_recipe.py` and
`picslike/tests/test_signal_operator_recipe.py`.

## References

- ADR-0020 (filters, invariance), ADR-0022 (data model).
- Tegmark, Taylor & Heavens 1997, ApJ 480, 22, astro-ph/9603021.
