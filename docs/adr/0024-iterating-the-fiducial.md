# ADR-0024: Iterating the fiducial without a model

## Status

Accepted (2026-12-22). Extends the estimator settings of
[ADR-0019](0019-bandpower-shape-function.md) and the fixed out-of-window signal
of [ADR-0009](0009-multipole-range-api.md).

## Context

QML needs a fiducial spectrum. A wrong one leaves the estimates unbiased, but
makes them noisier and makes the quoted errors wrong, by factors of a few when
the fiducial is wrong by factors of a few. The cure is to iterate.

QUBE cannot ask for a parametric model to iterate in: the fields may be anything.
The usual choices each fail somewhere:

- **Every bandpower free** (Newton steps to the maximum likelihood). The spectra
  are fine. F is then evaluated at spectra that carry the noise of the data, so
  bins that fluctuated low get too much weight and later fits come out low
  (Bond, Jaffe & Knox 1998, sec. VI). In our test, 20% in EE and 55% in BB.
- **Smooth the output and feed it back** (ECLIPSE, Bilbao-Ahedo et al. 2021).
  Model-free and widely known, but any smoothing length is a guess, a smoothed
  negative bandpower is not a covariance, and cross-spectra need a rule of
  their own. In our test
  the same fit was low by 9% in EE and 19% in BB.

Test: QU, `nside` 16, 65% of the sky, 3 µK·arcmin, 60 skies (30 for the
chosen method), amplitude of the true shape fitted to the final bandpowers with
the final F.

## Decision

### 1. The fiducial can be changed on a completed run

`Fisher.set_fiducial(cls)` and `Spectra.set_fiducial(cls)` rebuild only the
signal and redo the computation. The result equals a fresh run. This is the tool
for any user-defined iteration.

### 2. The score is public

`Spectra.get_score()` is `y − ½ tr(P_b C⁻¹)`, with the **full** trace: noise and
signal, including signal outside `[lmin, lmax]`. `Fisher.expected_y` stores that
trace. The noise bias alone is not enough.

### 3. The default update rescales the fiducial by smooth functions of ℓ

At each multipole the spectra form a matrix `C_ℓ` over the slots (T, E, B, ...).
`Spectra.iterate_fiducial()` moves it as

    C_ℓ → C_ℓ^½ exp( Σ_k A_k P_k(ln ℓ) ) C_ℓ^½

with 4 Legendre polynomials and symmetric `A_k`, and takes Newton (Fisher
scoring) steps in `A_k` on the score. A single spectrum is multiplied by
`exp(Σ a_k P_k)`. A Gaussian prior of width 2 on each coefficient keeps
directions without information at the start; a step changes `ln C` by at most 1.5.
A start far below the data is first rescaled by the amplitude the data give it. Beyond the binned multipoles the factor is constant.

- It needs no model and holds for any spins, cross-spectra and binning.
- The result is always a valid covariance.
- A cross-spectrum that is zero everywhere (EB, TB) stays zero.
- Few functions, so F follows the broad shape of the data, not each bin's
  fluctuation. In the test the fit is low by 2% in EE and 4% in BB. With only 7
  multipoles (TQU, `nside` 4) four functions do follow the data: 40% low.

`update=` replaces the rule by the user's own, such as a fitted model.
`OutputSmoothing` is one ready to use: the ECLIPSE smoothing of the estimates in
`D_ℓ`, with bins joined by straight lines, the curve kept within 3 errors of
each estimate, autos held above 2% of their error and cross-spectra shrunk,
noisiest field first, until each `C_ℓ` is a covariance. It is not the default,
because F there biases later fits more (see Context).

### 4. F for a fit is evaluated at the fitted theory

The remaining bias cannot be removed inside a model-free iteration: F is
estimated from the same data as the bandpowers. It goes away when F is taken at
the theory being fitted. `Fisher.get_fisher_matrix_at(cls)` does this without a
new run, by scaling F as on the full sky, `F ∝ (C_b + N_b)⁻²` and its matrix form
(Hamimeche & Lewis 2008), with `C_b + N_b = F⁻¹ ½tr(P_b C⁻¹)`. In the test this
leaves 0.2% in EE and BB, and no bias within 2.4% in the 7-multipole one.

## Consequences

- The default run does not change: iterating is an explicit call.
- The fiducial follows the mean of the `nsims` maps. One map, one `Fisher` and
  `Spectra`: `get_score` refuses when another `Spectra` moved a shared `Fisher`.
- `set_fiducial` refuses spectra that are not a covariance, before changing
  anything. The harmonic path would otherwise return meaningless errors.
- Signal outside `[lmin, lmax]` stays at the first fiducial on every path; the
  harmonic basis folds it into the noise.
- A zero auto-spectrum cannot be lifted by a rescaling. It is refused with a
  message to start from any positive spectrum.
- Started from the truth, the estimates move by 0.04σ (EE) and 0.09σ (BB) rms per
  multipole, with zero mean: the noise of the four coefficients.
- Where noise dominates and the amplitude itself is poorly known (BB at 50
  µK·arcmin in the test), F at the fitted theory is unstable. Use a fixed
  fiducial there.
- `do_cross=True`: `set_fiducial`, `get_score` and the iteration work on the
  traditional path, where the score is an unbiased estimating equation but not
  the gradient of a likelihood. `get_fisher_matrix_at` refuses.
- `compress=True` is refused, as for the other accessors that need a full run.
