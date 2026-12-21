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

.. autoclass:: ALMSLike
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
