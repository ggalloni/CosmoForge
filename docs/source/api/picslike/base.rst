BaseLikelihood Class
====================

.. currentmodule:: picslike.base

``BaseLikelihood`` holds the workflow every grid-based likelihood shares:
configuration, map loading, the parameter grid, the MPI scan over grid points,
result collection and saving. It does not know which data space the
likelihood is evaluated in. :class:`picslike.picslike.PICSLike` is the
pixel-space subclass.

A subclass implements ``_compute_likelihood_point(param_point)``, returning
``(chi_squared, log_likelihood)`` as arrays over simulations, and overrides
``_invalidate_data_cache()`` if it caches anything derived from the maps or the
computation basis.

.. autoclass:: BaseLikelihood
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
