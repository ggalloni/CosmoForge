# ADR-0024: Iterating the fiducial without a model

## Status

Accepted (2026-12-22).

## Context

A wrong fiducial leaves QML estimates unbiased, but makes them noisier and their
quoted errors wrong. The cure is to iterate. QUBE cannot ask for a parametric
model to iterate in, because the fields may be anything.

F at a fiducial estimated from the data gives too much weight to the bins that
fluctuated low, so a later fit comes out low (Bond, Jaffe & Knox 1998, sec. VI).
How low depends on the method. Amplitude fitted with the final F, QU, `nside` 16,
65% of the sky, 3 µK·arcmin:

| Update | EE | BB |
|---|---|---|
| Every bandpower free (Newton) | −20% | −55% |
| Smoothed output (ECLIPSE, Bilbao-Ahedo et al. 2021) | −9% | −19% |
| Four smooth functions of ℓ (chosen) | −2% | −4% |

With only 7 multipoles (TQU, `nside` 4) four functions also follow the data: −40%.

## Decision

1. `set_fiducial(cls)` changes the spectra of a completed run; the result equals a
   fresh run. It is the tool for any iteration the user writes.
2. `Spectra.get_score()` is `y − ½ tr(P_b C⁻¹)` with the **full** trace: noise and
   all signal, also outside `[lmin, lmax]`. The noise bias alone is not enough.
3. `Spectra.iterate_fiducial()` moves the matrix `C_ℓ` over the slots (T, E, B, ...) as

       C_ℓ → C_ℓ^½ exp( Σ_k A_k P_k(ln ℓ) ) C_ℓ^½

   with 4 Legendre polynomials, by Newton (Fisher scoring) steps in the symmetric
   `A_k`. It is a valid covariance for any spins, cross-spectra and binning. A
   prior of width 2 keeps directions without information at the start, and a step
   changes `ln C` by at most 1.5. A start far below the data is first rescaled.
4. `update=` replaces the rule by the user's own. `output_smoothing`, the ECLIPSE
   rule, is ready to use but not the default, because of the table above. The paper
   does not say how to keep a covariance: autos are held above 2% of their error,
   and all cross-spectra at a multipole are reduced together where needed.
5. `Fisher.get_fisher_matrix_at(cls)` gives F at a fitted theory without a new run,
   by scaling F as on the full sky, `F ∝ (C_b + N_b)⁻²` and its matrix form
   (Hamimeche & Lewis 2008), with `C_b + N_b = F⁻¹ ½tr(P_b C⁻¹)`. In the test above
   it removes the bias of the fit (EE 0.000 ± 0.001, BB 0.003 ± 0.001, 16 skies), as
   the exact `set_fiducial(theory)` does.

## Consequences

- The default run does not change: iterating is an explicit call.
- Started from the truth, the estimates move by 0.04σ (EE) and 0.09σ (BB) rms per
  multipole, with zero mean: the noise of the four coefficients.
- The fiducial follows the mean of the `nsims` maps. `get_score` refuses when
  another `Spectra` moved a shared `Fisher`.
- `set_fiducial` refuses spectra that are not a covariance, before changing
  anything. The harmonic path would otherwise return meaningless errors.
- Signal outside `[lmin, lmax]` stays as in the first run on every path.
- A fit should take F at the fitted theory. Where noise dominates and the amplitude
  itself is poorly known (BB at 50 µK·arcmin), that is unstable with
  `get_fisher_matrix_at`: use a fixed fiducial there.
- `do_cross=True` has no score, so only `set_fiducial` and custom rules work there.
  `get_fisher_matrix_at` refuses it too.
