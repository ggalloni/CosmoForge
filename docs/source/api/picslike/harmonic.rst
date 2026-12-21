HarmonicLike Class
==================

.. currentmodule:: picslike.harmonic

``HarmonicLike`` evaluates the Gaussian likelihood on the harmonic modes kept by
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
Otherwise ``HarmonicLike`` raises ``ValueError`` (ADR-0021).

.. code-block:: python

   from picslike import HarmonicLike

   like = HarmonicLike(params="config.yaml")   # basis="harmonic" by default
   like.run()
   alm, N_h = like.get_alm(), like.get_N_h()

.. autoclass:: HarmonicLike
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
