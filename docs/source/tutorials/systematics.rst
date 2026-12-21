Systematics and Foregrounds
===========================

CosmoForge has no function per systematic. It has one data model,

.. code-block:: text

   d = F [ A(β) (s + f) + B(β) n + t(β) + u ],      u ~ N(0, Σ)

and every term of it maps onto an input you already have: the filter ``F`` is
``pixel_filter=``, a fixed pattern ``t`` with a flat prior on its amplitude is
``Filter.from_deprojection(T)``, a random additive systematic ``u`` goes into
``noise_cov``, an isotropic operator on the signal is a spectrum transform, an
anisotropic one is ``signal_operator=`` (below). The model, the conditions under
which QML stays unbiased and optimal, and what lies outside it are recorded in ADR-0022 under ``docs/adr/``.

What the library gives you instead of a bias tool is the estimator itself, so
that the impact of *your* systematic is a few lines of numpy. This page shows
those lines.

Analysis coordinates
--------------------

Every QML path weights the data before forming the quadratic estimator:
``z = Q d``, with ``Q = C⁻¹`` (traditional), ``C_c⁻¹ Uᵀ`` (pixel basis) or
``V C⁻¹`` (harmonic basis). In those coordinates the raw bandpower is
``y_b = z₁ᵀ E_b z₂`` and the data have covariance ``K`` under the fiducial
model. A ``Fisher`` that has run gives you all of it:

* :meth:`~qube.fisher.Fisher.to_analysis_space` maps a pixel-space map ``x`` to
  ``Q x`` and a pixel-space covariance ``X`` to ``Q X Qᵀ``, applying the filter
  and basis exactly as for the data. Inputs are reduced to the active pixels,
  like ``maps1`` and ``noise_cov1``;
* :meth:`~qube.fisher.Fisher.get_qml_kernel` gives ``E_b`` for a spectrum label
  and a bin;
* :meth:`~qube.fisher.Fisher.get_model_covariance` gives ``K``;
* :meth:`~qube.fisher.Fisher.get_derivative` gives ``P_b = 2 E_b``.

They carry the Fisher normalisation (beam, bandpower shape weight), so
``2 tr(E_b K E_b' K)`` is exactly ``get_fisher_matrix()``, and anything built
from them is in the units of the deconvolved bandpowers of ``Spectra``. They
compute on every MPI rank and return on rank 0 only.

The recipe
----------

Take a fixed pattern ``t`` (a sidelobe pickup, a mean foreground residual) and a
random systematic with covariance ``dC`` (a random pickup, ``A S Aᵀ − S`` for an
operator on the signal with the fiducial ``S``, ``N_true − N`` for a
mis-modelled noise). Either can be zero.

.. code-block:: python

   import numpy as np
   from qube import Fisher

   fisher = Fisher("config.yaml")
   fisher.run()

   F = fisher.get_fisher_matrix()
   Finv = np.linalg.inv(F)
   K = fisher.get_model_covariance()
   E = [
       fisher.get_qml_kernel(label, b)
       for label in fisher.get_bandpower_slices()
       for b in range(fisher.bins.nbins)
   ]

   t_z = fisher.to_analysis_space(t)    # Q t
   dK = fisher.to_analysis_space(dC)    # Q dC Qᵀ
   Kv = K + dK

   # Bias of the deconvolved bandpowers: exact, Gaussian or not.
   bias = Finv @ np.array([t_z @ Eb @ t_z + np.sum(Eb * dK) for Eb in E])

   # Their true covariance (sandwich): exact for Gaussian systematics.
   EKv = [Eb @ Kv for Eb in E]
   Et = [Eb @ t_z for Eb in E]
   G = np.array([
       [2 * np.sum(a * b.T) + 4 * Et[i] @ Kv @ Et[j] for j, b in enumerate(EKv)]
       for i, a in enumerate(EKv)
   ])
   cov_true = Finv @ G @ Finv     # what the bandpowers actually scatter by
   cov_believed = Finv            # what the analysis reports

Compare ``bias`` with ``np.sqrt(np.diag(cov_believed))`` to decide whether the
systematic needs marginalising, and ``cov_true`` with ``cov_believed`` to see how
much the analysis under-reports its own error bars.

For parameters, with the bandpower Jacobian ``J = ∂C_b/∂θ`` (from your Boltzmann
code, binned like the bandpowers), the same Gaussian bandpower likelihood gives

.. code-block:: python

   A = np.linalg.solve(J.T @ F @ J, J.T @ F)
   dtheta = A @ bias
   cov_theta_true = A @ cov_true @ A.T
   cov_theta_believed = np.linalg.inv(J.T @ F @ J)

An operator on the signal
-------------------------

The recipe above measures what an ignored gain, polarisation angle or T→P
leakage does to your bandpowers. To put a known one *into the model*, with a
value per pixel, pass it as a matrix ``A`` with one row per active pixel (same
order as ``noise_cov1``):

.. code-block:: python

   import numpy as np

   # Per-pixel gain g, angle psi (radians) and T→Q/U leakage on [T | Q | U],
   # all on the same n active pixels.
   c, s = np.diag(g * np.cos(2 * psi)), np.diag(g * np.sin(2 * psi))
   zero = np.zeros((n, n))
   A = np.block([
       [np.diag(g),   zero, zero],
       [np.diag(l_q), c,    s],
       [np.diag(l_u), -s,   c],
   ])

   fisher = Fisher("config.yaml", basis="harmonic", signal_operator=A)
   fisher.run()
   spectra = Spectra("config.yaml", fisher=fisher)
   spectra.run()

The covariance becomes ``A S Aᵀ + N`` and the derivatives ``A P_b Aᵀ``. Maps and
noise stay as they are; do not correct them. The sign of ``s`` follows your
angle convention.

**Order.** The signal in the data is ``F A (beam · s)``: the circular beam and
pixel window stay in the spectra, ``A`` acts on the smoothed sky, and
``pixel_filter`` acts last. To put the whole beam into ``A``, configure a unit
beam, or it is applied twice.

**Reading outside the mask.** ``A`` can also have the full sky as columns:
``[T | Q | U]`` maps at any ``nside_src >= nside``, in the ``ordering`` of the
config. An asymmetric beam then sees the sky beyond the mask edge. Use
``basis="harmonic"``: the other paths build the signal covariance on every
source pixel.

**Unknown parameters.** If ``A`` depends on a parameter β, run ``PICSLike`` once
per value. The results are directly comparable:

.. code-block:: python

   lnL = []
   for beta in betas:
       like = PICSLike("config.yaml", signal_operator=build_operator(beta))
       like.run()
       lnL.append(like.get_log_likelihood())

Add the log-prior on β, then marginalise over it. Do not scan β with
``ALMSLike(target=...)``, whose compressed data depend on ``A``.

**The inverse recipe.** With ``do_cross``, one ``A`` acts on both map sets. If
they have different, invertible ones, drop the kwarg and transform the inputs of
each set instead, which is exactly equivalent:

.. code-block:: python

   A1inv = np.linalg.inv(A1)
   N1 = A1inv @ noise_cov1 @ A1inv.T
   N1 = 0.5 * (N1 + N1.T)
   d1 = A1inv @ maps1                    # and the same for set 2

Always transform the maps **and** the noise. In a likelihood scan over β this
form also needs ``- np.linalg.slogdet(A)[1]``; the kwarg does not.

``compress=True`` and pixel compression (``epsilon``, ``mode_fraction``) are
refused with ``signal_operator``. T→P leakage needs T among the fields. The
reasons are in ADR-0023.

Limits
------

* The covariance assumes Gaussian or deterministic systematics. A systematic
  drawn at random per detector or scan, or an uncertain foreground residual,
  still has the right bias, but its variance needs fourth moments: simulate it.
* The parameter step is a linear propagation through a Gaussian bandpower
  likelihood. For a large shift, evaluate ``PICSLike`` instead.
* For a cross-spectrum the bias follows the same way, with ``t̃₁ᵀ E_b t̃₂`` for
  patterns mapped with their own ``map_set`` and the mixed
  ``dK₁₂ = Q₁ dC₁₂ Q₂ᵀ`` for the systematic's cross-covariance between the two
  map sets. ``to_analysis_space`` does not build that mixed form: it applies one
  map set on both sides. On the traditional cross path it is
  ``K₁ @ dC₁₂ @ K₂`` with ``Kᵢ = get_model_covariance(MapSet.ONE / TWO)``. The
  cross covariance also needs ``Cov(z₁, z₂)``, which is not exposed.
* Harmonic m-block compression (``compress=True``) is refused by the
  accessors: its ``K`` is an approximation that is not the covariance of the
  weighted data on a masked sky.

The test ``src/cosmoforge.qube/tests/test_qml_accessors.py`` checks this recipe
against 20000 simulations with an injected pattern and random systematic. The
``test_signal_operator.py`` files of ``qube`` and ``picslike`` check the
operator against dense algebra.
