ALMSLike Class
==============

.. currentmodule:: picslike.almslike

``ALMSLike`` (Alm-based Lossless Masked-Sky Likelihood) evaluates the Gaussian likelihood on the harmonic modes kept by
the computation basis instead of on pixels. The maps are compressed once to
``b = V N⁻¹ d`` and ``M = V N⁻¹ Vᵀ``. Each grid point then costs one ``n_modes``
Cholesky factorisation, and ``χ²`` and ``ln L`` equal those of
:class:`picslike.picslike.PICSLike` with ``basis="harmonic"``, for any mask.

The same data give the generalised-least-squares estimate

.. math::

   \hat a = N_h b, \qquad N_h = M^{-1},

whose covariance is :math:`\Lambda(\theta) + N_h`. It can be computed only when
``M`` is well conditioned. That depends on the mask and ``lmax`` together: the
higher ``lmax``, the more modes fit almost entirely behind the mask. Otherwise
``get_alm()`` and ``get_N_h()`` raise ``ValueError``; lower ``lmax`` to get them.
The likelihoods below do not use ``N_h`` and work far beyond that point; they
raise when some modes have no data at all, for example with more modes than
active pixels (ADR-0021).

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
   like.save_data("alm.fits")  # compressed data and mode table

   again = ALMSLike(params="config.yaml", alm_data="alm.fits", target="B")
   again.run()  # no maps, mask, noise covariance or basis

The file is FITS: HDUs ``A`` (triangular,
``AᵀA = M``), ``Z1`` (and ``Z2``; ``AᵀZ1 = b``), ``DND`` (``dᵀN⁻¹d``) and
``MODES``, with the config identity and the alm convention in the primary
header, so it can be read outside CosmoForge (open it with ``memmap=True`` to
read only part of ``A``). The config must declare the
same labels, spins, ``nside`` and ``do_cross``; spectra, beam and the parameter
grid come from the config, so they must use the beam (and pixel window) the
data were made with. Multipoles outside the basis range stay folded into
``N`` at the fiducial used when the file was written.

In healpy's convention
----------------------

``â`` rows are real alm (``m = 0``, then a cosine and a sine row per ``|m|``),
and the basis's E and B are minus healpy's. ``get_healpy_alm()`` returns
complex ``a_ℓm`` per label, ready for ``hp.alm2map``; ``get_healpy_N_h()``
returns the covariance of ``[Re a_ℓm, Im a_ℓm]``, and
``get_healpy_N_h(complex_pair=True)`` the pair ``⟨a a*⟩``, ``⟨a a⟩`` (both are
needed on a masked sky). The same conversions work on a saved file through
``cosmocore.basis.real_alm_to_healpy`` and friends, given its ``MODES`` table.

.. autoclass:: ALMSLike
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
