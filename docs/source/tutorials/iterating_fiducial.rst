Iterating the Fiducial Spectra
==============================

QML needs a fiducial spectrum. If it is wrong, the estimates stay unbiased but are
noisier than they could be, and their quoted errors are wrong. QUBE can bring the
fiducial to the data. The design is recorded in ADR-0024, under ``docs/adr/``.

There are three ways, from the most manual to the most automatic: pass new spectra
yourself, let QUBE iterate, or let it iterate with a rule of your choice.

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

* The keys are the spectrum labels of your configuration; ``spectra.fiducial_cls`` shows
  them all with their current values. A label you leave out keeps its spectrum, and
  ``"TE"`` also sets ``"ET"``.
* The values are :math:`C_\ell`, never :math:`D_\ell`, before the beam. The array index
  is ℓ, so entry 0 is ℓ = 0.
* Only ``lmin <= ℓ <= lmax`` is read. The signal outside stays at the first fiducial.
* The spectra must be a valid covariance at each ℓ: no negative auto-spectrum, no
  cross-spectrum larger than its auto-spectra allow. Otherwise ``ValueError`` is raised and
  nothing changes.

Without a model
---------------

.. code-block:: python

   spectra.iterate_fiducial()

   cl = spectra.get_power_spectra()    # computed with the last fiducial
   err = spectra.get_error_bars()
   fid = spectra.fiducial_cls          # {"EE": C_ell, ...}

The starting spectra are multiplied by a few smooth functions of ℓ, whose
coefficients follow the gradient of the likelihood. Nothing is assumed about the
fields: any spins, cross-spectra and binning work, and the fiducial stays a valid
covariance. Any positive start works, for example a flat spectrum; if it is far below
the data, the first update rescales it. A zero
auto-spectrum is refused, because no factor can lift it; a cross-spectrum that is
zero at every ℓ stays zero.

Two things to know:

* the fiducial follows the **mean** of the ``nsims`` maps. To treat each map on its
  own, run one ``Fisher`` and ``Spectra`` per map, because the iteration changes the
  ``Fisher`` it was given;
* only ``lmin <= ℓ <= lmax`` moves. The signal outside stays at the first fiducial, so give
  a realistic spectrum above ``lmax``: its power leaks into the estimates.

Fitting a theory afterwards
---------------------------

F at an iterated fiducial still remembers the fluctuations of the data: a bin that
fluctuated low looks more precise than it is. A fit that uses it comes out low: by a
few per cent of the amplitude in our test with 28 multipoles, by 40% with only 7. This cannot be cured without a theory, but
in a fit you have one. Evaluate F there, and repeat until the fit is stable:

.. code-block:: python

   import numpy as np

   labels = [spectra.collection.spectra_manager.label_for_key(k)
             for k in fisher.spectra_list]
   q = spectra.get_power_spectra().ravel()

   A = 1.0
   for _ in range(10):
       theory = {k: A * shape[k] for k in shape}          # shape: your C_ell
       F = fisher.get_fisher_matrix_at(theory)
       t = np.concatenate([shape[k][lmin:lmax + 1] for k in labels])
       A = (t @ F @ q) / (t @ F @ t)                      # delta_ell = 1

Where noise dominates and the amplitude itself is poorly known, this loop is unstable:
keep F at a fixed fiducial there.

Smoothing the output
--------------------

The estimated spectra, smoothed, can be the next fiducial, as in ECLIPSE
(`Bilbao-Ahedo et al. 2021 <https://arxiv.org/abs/2104.08528>`_, app. C):

.. code-block:: python

   from qube import OutputSmoothing

   spectra.iterate_fiducial(OutputSmoothing())
   spectra.iterate_fiducial(OutputSmoothing(strength=2))   # smoother

Any spins, cross-spectra, binning and output convention work. Negative estimates are
lifted to a small positive value and cross-spectra are reduced where they exceed the
auto-spectra, so the fiducial stays a valid covariance. An auto-spectrum may start from
zero inside ``[lmin, lmax]``; a cross-spectrum that is zero at every ℓ stays zero.

The curve stays within 3 errors of each estimate, a limit ECLIPSE does not have.

The estimates are as good as with the default update, but this fiducial follows the
fluctuations of the data more closely. A fit with F at this fiducial is therefore more
biased. The amplitude came out low by (QU, 28 multipoles, 3 µK·arcmin):

.. list-table::
   :header-rows: 1

   * - Update
     - EE
     - BB
   * - default
     - 2%
     - 4%
   * - ``OutputSmoothing()``
     - 9%
     - 19%

In both cases take F at the fitted theory, as above.

With your own rule
------------------

``update`` receives the ``Spectra`` and returns the next fiducial. For example, a
model fitted to the current bandpowers (``fit_model`` is yours):

.. code-block:: python

   def refit(spectra):
       return fit_model(spectra.get_power_spectra(), spectra.get_covariance())

   spectra.iterate_fiducial(refit)

The rule must return a valid covariance, or
``ValueError`` is raised: the raw bandpowers are often not one, because some are negative.
``fiducial_cls`` is read-only, so build a new dict. Under MPI the rule runs on rank 0 while
the others wait, so it must not call a collective method: if the fit needs the bandpower
window, take ``fisher.get_bandpower_window_function()`` before the iteration.

For full control, write the loop yourself around ``spectra.set_fiducial(cls)``. ``spectra.get_score()`` gives the gradient of the
log-likelihood in each bandpower, and ``F⁻¹`` times it is the Newton step.
