Iterating the Fiducial Spectra
==============================

QML needs a fiducial spectrum. If it is wrong, the estimates stay unbiased but are
noisier than they could be, and their quoted errors are wrong. QUBE can bring the
fiducial to the data. The design is recorded in ADR-0024, under ``docs/adr/``.

Without a model
---------------

.. code-block:: python

   from qube import Fisher, Spectra

   fisher = Fisher("config.yaml")
   fisher.run()
   spectra = Spectra("config.yaml", fisher=fisher)
   spectra.run()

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
* only ``lmin <= ℓ <= lmax`` moves. The signal outside stays at the first fiducial.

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

With your own rule
------------------

``update`` receives the ``Spectra`` and returns the next fiducial. For example, a
model fitted to the current bandpowers (``fit_model`` is yours):

.. code-block:: python

   def refit(spectra):
       return fit_model(spectra.get_power_spectra(), spectra.get_covariance())

   spectra.iterate_fiducial(refit)

or, as in ECLIPSE (`Bilbao-Ahedo et al. 2021 <https://arxiv.org/abs/2104.08528>`_), the
estimated spectra after a smoothing. The rule must return a valid covariance, or
``ValueError`` is raised: the raw bandpowers are often not one, because some are negative.
``fiducial_cls`` is read-only, so build a new dict. Under MPI the rule runs on rank 0 while
the others wait, so it must not call a collective method: if the fit needs the bandpower
window, take ``fisher.get_bandpower_window_function()`` before the iteration.

For full control, write the loop yourself around ``spectra.set_fiducial(cls)``, which
equals a fresh run with those spectra. ``spectra.get_score()`` gives the gradient of the
log-likelihood in each bandpower, and ``F⁻¹`` times it is the Newton step.
