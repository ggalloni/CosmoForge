ALMSLike Class
==============

.. currentmodule:: picslike.almslike

``ALMSLike`` (Alm-based Lossless Masked-Sky Likelihood) evaluates the Gaussian likelihood on the harmonic modes kept by
the computation basis instead of on pixels. With ``M = V N⁻¹ Vᵀ`` the maps are
compressed once to the generalised-least-squares estimate

.. math::

   \hat a = N_h V N^{-1} d, \qquad N_h = M^{-1},

whose covariance is :math:`\Lambda(\theta) + N_h`. Each grid point then costs one
``n_modes`` Cholesky factorisation. The spectrum-independent terms are added
back, so ``χ²`` and ``ln L`` equal those of
:class:`picslike.picslike.PICSLike` with ``basis="harmonic"``.

The estimate exists only when ``M`` is positive definite: no more modes than
active pixels, and no mode removed by the mask or a ``pixel_filter``.
Otherwise ``ALMSLike`` raises ``ValueError`` (ADR-0021).

.. code-block:: python

   from picslike import ALMSLike

   like = ALMSLike(params="config.yaml")  # basis="harmonic" by default
   like.run()
   alm, N_h = like.get_alm(), like.get_N_h()

Marginal and conditional likelihoods
------------------------------------

``target`` keeps a subset of modes and integrates the rest out exactly:

.. code-block:: python

   like = ALMSLike(params="config.yaml", target="B")                  # B only
   like = ALMSLike(params="config.yaml", target={"labels": ["E", "B"], "ell": (2, 12)})

   like = ALMSLike(params="config.yaml", target="B", condition_on="E")  # B | E

With ``condition_on`` the likelihood is the conditional of ``target`` given the
observed ``condition_on`` modes; terms that depend only on the conditioning
sector are cached while the grid leaves it unchanged.

Labels are the config's ``labels``; ``get_mode_table()`` lists the label,
``ell`` and ``m`` of every mode. Only multipoles the basis keeps can be
selected. Marginal and conditional values are on their own scale, not PICSLike's.

Saving and reloading the compressed data
----------------------------------------

The costly step is the compression (``N⁻¹`` and ``V N⁻¹ Vᵀ``). Do it once and
save the result; later runs read it back and rebuild only ``Λ(θ)``:

.. code-block:: python

   like = ALMSLike(params="config.yaml")
   like.run()
   like.save_data("alm.npz")  # â, N_h, offsets, mode table

   again = ALMSLike(params="config.yaml", alm_data="alm.npz", target="B")
   again.run()  # no maps, mask, noise covariance or basis

The file is a plain ``.npz`` read without pickle. The config must declare the
same labels, spins, ``nside`` and ``do_cross``; spectra, beam and the parameter
grid come from the config, so they must use the beam (and pixel window) the
data were made with. Multipoles outside the basis range stay folded into
``N_h`` at the fiducial used when the file was written.

.. autoclass:: ALMSLike
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
