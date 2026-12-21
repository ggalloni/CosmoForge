# ADR-0022: A data model for systematics and foregrounds, served by generic QML accessors

## Status

Accepted (2026-12-21). Concept only: no class implements the model. The
accessors of decision 3 land in a follow-up PR. Builds on
[ADR-0020](0020-filters-as-restriction-to-range.md) (filters as restriction,
which already covers the flat-prior template case) and
[ADR-0017](0017-file-or-array-loading-seams.md) (the input vocabulary each
term below maps onto).

## Context

Users of the pixel likelihood (`PICSLike`) and of QML (`Fisher`, `Spectra`)
keep asking the same question in different words: *can CosmoForge handle my
systematic?* A sidelobe pickup, a polarisation-angle error, a gain drift, a
foreground residual left by component separation, a beam asymmetry. Each one
looks like a feature request. Most of them are not: they are one of a handful
of shapes, and each shape already has an input.

The question this ADR settles is what CosmoForge promises about systematics,
and what it ships to let a user check a systematic of their own.

## Decision

### 1. One data model, written down, not coded

The data are modelled as

```
d = F [ A(β) (s(θ) + f) + B(β) n + t(β) ] + u,      u ~ N(0, Σ(β))

⟨d⟩    = F t(β)
Cov(d) = F [ A (S(θ) + S_f) Aᵀ + B N Bᵀ ] Fᵀ + Σ(β)
```

with θ the cosmological (or bandpower) parameters and β the systematic
parameters.

| Term | What it is | Examples | Existing input |
|---|---|---|---|
| `F` | the filter the maps went through | scan polynomial, deprojection, hits weighting | `pixel_filter` (ADR-0020) |
| `t(β)` | fixed additive pattern | sidelobes, ground pickup, mean foreground residual | flat prior on its amplitude: `pixel_filter=Filter.from_deprojection(T)` (exact REML, ADR-0020); Gaussian prior: `noise_cov + T Σ_α Tᵀ`; exactly known: subtract it from the maps |
| `A(β)` | linear operator on the sky signal | gain, global angle, T→P leakage, beam, pointing, spin flip | isotropic: a spectrum transform (`beam`, per-point spectra in `ParameterGrid`); anisotropic: **no input yet** (deferred `signal_operator`, decision 4) |
| `f`, `S_f` | foreground sky | dust, synchrotron residual | fixed map: as `t`; Gaussian with known covariance: `noise_cov + S_f` |
| `B(β)` | linear operator on the noise | noise-level miscalibration, correlated readout | `noise_cov = B N Bᵀ` |
| `u` | random additive systematic | random pickup with a known covariance | `noise_cov + Σ` |

β is either a fixed unknown constant (a nuisance parameter, gridded in
`PICSLike` when it acts as a spectrum transform) or drawn per
detector or per scan (hierarchical). In the hierarchical case the data are a
mixture and no longer Gaussian; `E_β[A S Aᵀ]` gives the right covariance, and
it is exact when `A` is linear in β.

Every systematic in the classic distortion catalogue of Hu, Hedman &
Zaldarriaga (2003, PRD 67, 043004, astro-ph/0210096) is a case of `A`: gain
`a`, rotation `ω`, spin flip `f₁ ± i f₂`, monopole leakage `γ₁ ± i γ₂`, and the
pointing, dipole and quadrupole beam terms, which are differential operators.
Their coefficients are maps, so they are anisotropic `A`; when they vary in
time, β is random.

**Multi-frequency analyses sit upstream of this model.** Parametric component
separation (Stompor et al. 2009, MNRAS 392, 216, arXiv:0804.2645) and
frequency-dependent instrument models (Vergès, Errard & Stompor 2021,
arXiv:2009.07814) write `d_ν = M_ν(β_inst) A_ν(β_fg) s + n_ν`. A map combined
with **fixed** weights `w_ν` reduces to this model with
`A_eff = Σ_ν w_ν M_ν`, `t_eff = Σ_ν w_ν t_ν` and `N_eff = W N Wᵀ` (anisotropic
for pixel- or needlet-dependent weights, and to be built explicitly).

### 2. What the model guarantees, and when

If the systematics can be written in this form with fixed operators, the QML
estimate is **unbiased**, and it is **optimal** when the data are Gaussian and
the fiducial is right. The pixel likelihood is exact under the same
conditions. Three conditions carry the weight:

1. **The model has to be right.** QML is unbiased at any fiducial, because
   `⟨dᵀ E_b d⟩ = tr(E_b C)` sees only second moments, but a wrong `T`, `A` or
   `Σ` biases it: a template shape error leaves `t_⊥ᵀ E_b t_⊥`.
2. **β has to be identifiable.** Some β are exactly degenerate with θ and need
   a prior: a gain error enters only as `g² C_ℓ` (degenerate with the overall
   amplitude `A_s`), and a global polarisation angle is degenerate with
   cosmic birefringence and needs EB/TB in the model.
3. **Non-Gaussian systematics cost optimality, not unbiasedness.** Random β, an
   uncertain foreground residual (`R = E[r rᵀ]`), or a mixture over β leave
   the estimate unbiased when the covariance is right; its variance then
   needs fourth moments, hence simulations.

QML needs, in addition, a covariance **linear in the estimated parameters**.
Bandpowers satisfy it; a global angle and a gain become linear through
`(cos 4α, sin 4α)` and `g²`.

**Outside the model, by construction:**
- systematics non-linear in the signal (detector non-linearity);
- cleaning whose parameters are fitted on the same data (ILC weights,
  spectral indices from parametric separation): the residual depends on `d`,
  and only a Monte Carlo with the cleaning inside the loop is reliable;
- the non-Gaussianity of lensing (lensed `S` is treated as Gaussian);
- time-domain effects that do not reduce to a fixed pixel-space operator.

### 3. No systematic-specific API: generic QML accessors on `Fisher`

CosmoForge ships **no** function per systematic and no bias tool. The impact
of a systematic is a short computation once the QML ingredients are reachable,
and the user knows the systematic better than the library does. What is
missing today is reachability: `C⁻¹` and the binned derivatives `P_b` live
inside `Fisher.compute()`, and nothing public maps a user's pixel-space
pattern or covariance into the coordinates they live in (filter plus basis).

`Fisher` gains four public accessors:

- `get_qml_kernel(spectrum, b)` → `E_b = ½ C₁⁻¹ P_b C₂⁻¹` (auto: `C₁ = C₂`);
- `get_derivative(spectrum, b)` → `P_b`;
- `get_inverse_covariance(map_set)` → `C₁⁻¹` or `C₂⁻¹`, selected by a new
  `MapSet` enum (`ONE = 1`, `TWO = 2`, named after the `maps1/maps2`,
  `noise_cov1/noise_cov2` kwargs);
- `to_analysis_space(x)` → a pixel-space vector or matrix restricted by the
  filter and projected onto the basis, exactly as the data are.

They return **dense** arrays in analysis coordinates on every path, built on
demand one bin at a time, on rank 0 only (`None` elsewhere, like the other
`get_*`). `P_b` carries the same beam factor `b²_ℓ` and bandpower shape
weight `w_ℓ` (ADR-0019) as Fisher's own derivative, and `E_b` carries the ½,
so that `tr(E_b P_b') = F_bb'` with `F = get_fisher_matrix()`. That identity
makes everything computed with them land in the units and convention of
`Spectra`'s deconvolved bandpowers. The hot loop of `compute()` keeps its
sparse COO derivatives (ADR-0004) and its MPI split; accessors and loop share
the builders underneath (`Core.get_binned_derivative_matrix`), not the
representation.

With them, the documentation carries one recipe. For a fixed pattern `t` and
a random systematic with covariance `ΔC`, both in analysis coordinates:

```
bias          ΔĈ_b = Σ_b' (F⁻¹)_bb' [ tᵀ E_b' t + tr(E_b' ΔC) ]
covariance    Cov(Ĉ) = F⁻¹ G F⁻¹,
              G_bb' = 2 tr(E_b C_v E_b' C_v) + 4 tᵀ E_b C_v E_b' t,  C_v = C + ΔC
```

The bias is exact for any `ΔC`, Gaussian or not. The covariance is exact for
Gaussian and deterministic systematics, and reduces to `F⁻¹` when there is no
systematic; comparing the two shows how much a mis-specified analysis
under-reports its own error bar. For parameters, with `J = ∂C_b/∂θ`:
`δθ = (Jᵀ F J)⁻¹ Jᵀ F ΔĈ`, and the same projector maps `Cov(Ĉ)` to
`Cov(θ̂)`. An operator on the signal enters through `ΔC = A S Aᵀ − S` with the
fiducial `S`; the error made by using the fiducial is second order. A
mis-modelled noise enters as `ΔC = N_true − N`.

### 4. Deferred, with the reason

- **`signal_operator=A`**, the one term of the model with no input. It acts on
  `S`, on `E_b` and on the basis, never on `N` or on `d`, which keeps it
  distinct from `pixel_filter` (which acts on signal and noise together).
  Needs its own ADR; pixel basis first.
- **Exact asymptotic parameter shift in `PICSLike`**: the minimum over the grid
  of `tr(C(θ)⁻¹ C_v) + ln det C(θ)`, one evaluation per point with `ddᵀ`
  replaced by `C_v`. Waits for the likelihood base refactor to settle.
- **Non-Gaussian systematics**: their variance needs simulations; nothing to
  build until a user brings one.

## Alternatives considered

- **A `DataModel` or `Systematics` class** collecting `T`, `A`, `B`, `Σ` and
  lowering them to the existing kwargs. Rejected: a second way to declare
  inputs that ADR-0017 and ADR-0020 already define, for no new capability.
- **A bias tool in qube** (`systematic_impact(fisher, mean=, cov=)`).
  Rejected in favour of decision 3: it bakes one recipe into the API, while
  the accessors serve it and anything else built on the QML quadratic form.
- **Accessors in each path's native representation** (sparse COO in harmonic
  basis). Rejected: three cases for every user recipe. Dense on demand costs
  `r²` per bin, the same as Fisher's dense paths.
- **`which=1|2` or `CrossLeg.FIRST/SECOND`** as the covariance selector.
  Rejected as opaque; `MapSet` reuses the vocabulary the user already types.

## Consequences

- Systematic studies become a documented recipe, not a feature backlog.
  "Can CosmoForge handle X?" is answered by placing X in the table above.
- `MapSet` joins `SymmetryMode`, `Slot` and `SpectrumKind` as a public enum in
  cosmocore.
- The accessors become public surface of `Fisher` and follow the deprecation
  policy of ADR-0018.
- `Spectra`'s private derivative wrapper delegates to `Fisher.get_derivative`.
