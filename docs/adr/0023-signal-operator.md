# ADR-0023: `signal_operator`, a pixel-space operator on the signal

## Status

Accepted (2026-12-21). Builds the `signal_operator=A` that
[ADR-0022](0022-systematics-data-model.md) decision 4 deferred, and replaces its
"pixel basis first" ordering. Uses the seams of
[ADR-0020](0020-filters-as-restriction-to-range.md) and extends the injection
vocabulary of [ADR-0017](0017-file-or-array-loading-seams.md).

## Context

In the data model of ADR-0022, `d = F[A(β)(s + f) + B n + t + u]`, an isotropic
`A` is a spectrum transform. An anisotropic one (a gain, a polarisation angle or
a T→P leakage that varies over the sky, an asymmetric beam) couples multipoles,
so no choice of `C_ℓ` reproduces `A S Aᵀ`. It was the one term with no input.

## Decision

### 1. One kwarg, `signal_operator=A`, a plain matrix

`Fisher`, `Spectra`, `PICSLike` and `ALMSLike` accept it through `Core`. The
model covariance becomes `A S Aᵀ + N` and the derivatives `A P_b Aᵀ`. Maps and
noise are used as handed, so the returned spectra are those of the sky.

Rows are the active pixels, ordered as `noise_cov1`. Columns are the **source
pixels** the operator reads, in one of two layouts told apart by their number:

- **square**: the same active pixels. Enough for anything pointwise;
- **wide**: full-sky maps `[T | Q | U]` at any `nside_src >= nside`, in
  `params.ordering`. For operators that read outside the mask (an asymmetric
  beam near its edge) or need a finer grid than the maps'.

The signal is a model, so it can be evaluated on pixels nobody observed. That
is why a wide `A` is possible here, while the data can never be transformed by
one.

### 2. Order: beam, then `A`, then filter

```
signal in the data = F A (b · s)
```

The circular beam and the pixel window stay in the spectra (`b_ℓ²`, also in the
derivative weights): exact per multipole and free. `A` acts on the smoothed,
pixel-sampled sky. `pixel_filter` acts last, on signal and noise. `A` does not
absorb the earlier effects, but it can: a user who puts the whole beam in a wide
`A` must run with a unit beam, or it is applied twice.

### 3. Implementation: the filter's seams, on the signal side only

Everywhere the signal meets the filter (`S`, `S_fixed`, `V`, the binned
derivative) it now meets the composition `G = Uᵀ F A` (`Core._signal_side`).
Noise and data meet the filter alone. With a wide `A` the signal is evaluated on
the source pixels and `G` brings it back.

- **Harmonic basis: exact, and the cheapest.** `S = Vᵀ Λ V` becomes
  `V' = V_src Gᵀ`, built once. `Λ` stays diagonal in ℓ and the derivatives
  sparse; the multipole coupling sits in `V' N⁻¹ V'ᵀ`, which is dense on a masked
  sky anyway.
- **Kernel paths** (traditional, pixel-direct) build `S` and every `P_b` on the
  source pixels, `n_src²` in memory and time. Prefer the harmonic basis for a
  wide `A`; `method="auto"` counts the source pixels when it chooses.
- **Field blocks** are treated as coupled, as under a filter: T→P leakage couples
  T and P even when the noise does not.

### 4. `A(β)` is one run per β, with no Jacobian

The data do not change with β, so `ln L(θ, β)` from separate runs is directly
comparable. Not for `ALMSLike(target=...)`: `â` depends on `A`, so its marginals
at two values of β are densities of different statistics.

### 5. The inverse recipe stays documented

For a square invertible `A`, `(A⁻¹ d, A⁻¹ N A⁻ᵀ)` without the kwarg is the same
analysis (Tegmark, Taylor & Heavens 1997, eq. 24), with `−ln|det A(β)|` added to
the likelihood when β varies. It is needed in two cases: a cross-spectrum whose
map sets have **different** operators (`A₁⁻¹ d₁`, `A₂⁻¹ d₂`), since the kwarg
applies one `A` to both, and pixel compression.

### 6. Refused, or out of scope

- `compress=True`: m-block compression needs azimuthal symmetry.
- `epsilon` / `mode_fraction`: under a filter, compression solves a single
  eigenproblem for all fields, which on TQU with `A = 1` kept 18 % of a TT
  bin's information against 58 % for the per-field one. Use the harmonic basis.
- T→P leakage without T among the fields: the leaked T is then a pattern `t`.
- Leakage of foregrounds only, such as bandpass mismatch: it does not act on the
  CMB, so it is a `t` or a `u`, not an `A`.
- No YAML key, like `pixel_filter`.

## Considered alternatives

- **Only the inverse recipe**, no kwarg. Exact and free of new surface, but it
  excludes non-invertible and wide operators and needs a Jacobian.
- **An operator on harmonic coefficients** (`n_active × n_modes`). As general as
  the wide form, but it exposes the internal mode ordering and works on one
  basis only.
- **Two operators for the two map sets.** Makes the cross derivative
  `A₁ P_b A₂ᵀ` non-symmetric throughout. The recipe covers the invertible case.
- **Precomputing the β dependence** for `A(β) = Σ_i c_i(β) A_i`. Verified, not
  built: a basis setup costs about as much as a few spectra points and is shared
  by every θ at that β.

## Consequences

- Every deterministic term of the ADR-0022 model has an input.
- The library checks the operator's shape, not its meaning: pixel order, units
  and the double beam are the user's responsibility.
- A wide `A` is as accurate as the user's sampling of it on the source pixels.
- `Spectra(fisher=…)` adopts the Fisher's operator and refuses a different one.
  Under MPI it can be given on rank 0 only.
- Data saved by `ALMSLike.save_data` already contain `A`. The `SIGNALOP` header
  key records it, and `alm_data=` refuses a second `signal_operator`.

## Validation

TQU at nside 4 with `|z| > 0.3` unmasked: random per-pixel gain, angle and
leakage plus a coupling to every pixel of the sky, against dense algebra.

- Fisher, debiased `y_b` (in σ_b) and filter composition: within 1e-8 on the
  traditional, harmonic and pixel-direct paths, square and wide.
- An nside 8 source grid: harmonic and traditional within 1e-8.
- `PICSLike` over β against the dense `ln L`; `ALMSLike` equals `PICSLike`.
- Tests: `test_signal_operator.py` and `test_mpi.py` in `qube` and `picslike`.

## References

- ADR-0017 (inputs), ADR-0020 (filters), ADR-0022 (data model).
- Tegmark, Taylor & Heavens 1997, ApJ 480, 22, astro-ph/9603021.
