Iterating the Fiducial Spectra
==============================

QML needs a fiducial spectrum. If it is wrong, the estimates stay unbiased but are
noisier than they could be, and their quoted errors are wrong. QUBE lets you pass new
spectra to a completed run, or brings the fiducial to the data for you.

Passing new spectra
-------------------

``set_fiducial`` takes a dictionary of spectra and redoes the estimate with them. The
result equals a fresh run, without setting up the geometry and the noise again:

.. code-block:: python

   import numpy as np
   from qube import Fisher, Spectra

   fisher = Fisher("config.yaml")
   fisher.run()
   spectra = Spectra("config.yaml", fisher=fisher)
   spectra.run()

   ell = np.arange(3 * 16)                      # from ell = 0, at least up to lmax
   dl_to_cl = 2 * np.pi / np.maximum(ell * (ell + 1), 1)
   new = {
       "EE": 1e-2 * dl_to_cl,
       "BB": 1e-3 * dl_to_cl,
   }
   spectra.set_fiducial(new)

   cl = spectra.get_power_spectra()             # computed with the new spectra
   err = spectra.get_error_bars()

* The keys are the spectrum labels of your configuration; ``spectra.fiducial_spectra``
  shows them all with their current values. A label you leave out keeps its spectrum.
* The values are :math:`C_\ell`, never :math:`D_\ell`, before the beam. The array index
  is ℓ, so entry 0 is ℓ = 0.
* Only ``lmin <= ℓ <= lmax`` is read. The signal outside stays as in the first run, so
  give that run a realistic spectrum above ``lmax``: its power leaks into the estimates.
* The spectra must be a valid covariance at each ℓ: no negative auto-spectrum, no
  cross-spectrum larger than its auto-spectra allow. Otherwise ``ValueError`` is raised and
  nothing changes.

Letting QUBE iterate
--------------------

.. code-block:: python

   spectra.iterate_fiducial()

   cl = spectra.get_power_spectra()    # computed with the last fiducial
   err = spectra.get_error_bars()
   fid = spectra.fiducial_spectra      # {"EE": C_ell, ...}

The starting spectra are multiplied by a few smooth functions of ℓ, whose
coefficients follow the gradient of the likelihood. Nothing is assumed about the
fields: any spins, cross-spectra and binning work. Any positive start works, for example a
flat spectrum. Within a factor of 10 of the data it converges best; from 100 times too high
the last fiducial can stay 10% high, and calling ``iterate_fiducial`` again helps. A
spectrum too weak to be detected may stay at its start. A cross-spectrum that is zero at
every ℓ stays zero.

The fiducial follows the **mean** of the ``nsims`` maps. To treat each map on its own, run
one ``Fisher`` and ``Spectra`` per map, because the iteration changes the ``Fisher``.

.. warning::

   F at an iterated fiducial remembers the fluctuations of the data: a bin that fluctuated
   low looks more precise than it is, and a theory fit that uses this F comes out low (see
   the numbers below). See :ref:`fitting-after-iterating`.

Smoothing the output
--------------------

The estimated spectra, smoothed, can be the next fiducial, as in ECLIPSE
(`Bilbao-Ahedo et al. 2021 <https://arxiv.org/abs/2104.08528>`_, app. C):

.. code-block:: python

   from qube import output_smoothing

   spectra.iterate_fiducial(output_smoothing)

Negative estimates are lifted to a small positive value and cross-spectra are reduced where
they exceed the auto-spectra. This fiducial follows the data more closely than the default,
so a fit with its F is more biased: 9% low in EE and 19% in BB, against 2% and 4% with the
default (QU, 28 multipoles, 3 µK·arcmin).

.. _fitting-after-iterating:

Fitting a theory afterwards
---------------------------

You need this only if you fit a theory, for example r or τ, to the iterated spectra. To
estimate the spectra, skip it.

**The problem.** In the fit, F sets the weight of each multipole, roughly
:math:`1/(C_\ell + N_\ell)^2` with :math:`C_\ell` the fiducial. After iterating, the fiducial comes
from the data and partly follows its fluctuations. A multipole that fluctuated low gets too much
weight, one that fluctuated high gets too little, and the fitted amplitude comes out low: by 3% in
EE and 5% in BB in our test.

**The solution.** Compute the weights with the theory you are fitting. It is smooth, so it does not
follow the fluctuations of single multipoles. You supply the theory: the :math:`C_\ell` of your
model, for example from CAMB. QUBE returns the F that goes with it, and neither chooses nor fits a
model.

There are two ways to get that F:

* ``spectra.set_fiducial(theory)`` computes it again. It is exact, takes seconds or more, and also
  updates the estimated spectra. Prefer it when you fit one map.
* ``fisher.get_fisher_matrix_at(theory)`` rescales the F you have. It is approximate, takes
  milliseconds, and leaves the estimated spectra as they are. It is meant for many fits, for
  example one per simulation or per model.

Start from a reasonable theory, fit with its F, take F at the best fit, and repeat until stable:

.. code-block:: python

   labels = [spectra.collection.spectra_manager.label_for_key(k)
             for k in fisher.spectra_list]
   q = spectra.get_power_spectra().ravel()
   t = np.concatenate([shape[k][lmin:lmax + 1] for k in labels])  # shape: your C_ell

   A = 1.0
   for _ in range(10):
       F = fisher.get_fisher_matrix_at({k: A * shape[k] for k in shape})
       A = (t @ F @ q) / (t @ F @ t)                              # delta_ell = 1

In our test both ways bring the bias on the amplitude below 0.5% in EE and BB.

Keep F fixed during each fit, as above. In an MCMC chain, use F at the best fit for the whole
chain. If F changes with the theory inside a plain :math:`\chi^2`, theories with more power are
favoured only because their errors are larger, and the amplitude comes out high: by 7% to 21% in a
full-sky toy with :math:`2 \le \ell \le 24`.

Where noise
dominates and the amplitude itself is poorly known, the loop is unstable: keep F at a fixed
fiducial there.

How F is rescaled
~~~~~~~~~~~~~~~~~

The mask and the noise do not change, only :math:`C_\ell` does. So the F you have is multiplied by
the ratio of the old and new total power, :math:`T = C + N`. For one field:

.. math::

   F'_{bb'} = F_{bb'}\; \frac{T_b}{T'_b}\; \frac{T_{b'}}{T'_{b'}}

where :math:`T` is the total power in the bin with the old fiducial and :math:`T'` with the new
theory. With T, E and B together the ratios become matrices. The rest of this section derives that.

Write the signal covariance as :math:`Y \Lambda Y^T`, with the modes :math:`a_{\ell m}` of all
fields in the columns of :math:`Y`. When every mode is measured, the exact Fisher matrix is

.. math::

   F_{ij} = \tfrac12 \mathrm{tr}\left[E_i\, T^{-1} E_j\, T^{-1}\right], \qquad
   T = \Lambda + N_h, \qquad N_h = (Y^T N^{-1} Y)^{-1},

where :math:`E_i = \partial\Lambda/\partial q_i`. The mask enters only through :math:`N_h`. On the
full sky with uniform noise, :math:`T` is one small matrix :math:`T_\ell = C_\ell + N_\ell` over the
fields (T, E, B), repeated for each :math:`m`. For new spectra :math:`T' = T + C' - C`, take

.. math::

   G = T^{1/2}\, T'^{-1/2} \quad\Rightarrow\quad G^T T^{-1} G = T'^{-1}
   \quad\Rightarrow\quad
   F'[E_i, E_j] = F[G E_i G^T,\; G E_j G^T].

So the new F is the old one between transformed derivatives. Since :math:`G E_i G^T` is a
combination of the spectra of the same bin, this is a matrix product, :math:`F' = B^T F B`. For one
field this is the formula above.

On a cut sky :math:`N_h` couples multipoles and fields. ``get_fisher_matrix_at`` keeps the F of your
run, with its couplings, and applies the same :math:`B` with one :math:`T_b` per bin,

.. math::

   T_b = \left(F^{-1} y\right)_b, \qquad
   y_b = \tfrac12 \mathrm{tr}\left[P_b C^{-1}\right],

the mean of the QML estimate before the noise bias is subtracted: :math:`C_b` plus the noise in
bin :math:`b`.

The result is exact at the fiducial of the run, on the full sky with uniform noise and
:math:`\Delta\ell = 1`, and wherever :math:`N_h` is negligible. Elsewhere it is an approximation. At
:math:`N_{side} = 8` and :math:`\ell \le 12`, with all spectra 30% higher, the diagonal of F is off by up
to 1% in EE and 7% in BB on 40% of the sky. It misses E-to-B leakage: there, with only EE 30%
higher, the exact :math:`F_{BB}` falls by up to 14% while the rescaled one stays put. On small
patches, or when the new spectra are far from the old ones, use ``set_fiducial``.

Using your own rule
-------------------

A rule receives the ``Spectra`` and returns the next fiducial. For example, a
model fitted to the current bandpowers (``fit_model`` is yours):

.. code-block:: python

   def refit(spectra):
       return fit_model(spectra.get_power_spectra(), spectra.get_covariance())

   spectra.iterate_fiducial(refit)

The raw bandpowers are often not a valid covariance, because some are negative.
``spectra.get_score()`` gives the gradient of the log-likelihood in each bandpower, and
``F⁻¹`` times it is the Newton step. With ``do_cross=True`` there is no score, so only your
own rule and ``set_fiducial`` work.
