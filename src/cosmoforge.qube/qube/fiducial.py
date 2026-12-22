"""Model-free updates of the fiducial spectra (ADR-0024).

They treat the spectra at one multipole (or bin) as a symmetric matrix over the
**slots**, the labels of ``params.labels`` (T, E, B, a second map's T, ...), so
any set of fields and cross-spectra follows the same algebra.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

#: Prior width on ln(C / C_start) for each smooth function: a direction the
#: data do not constrain stays at the starting spectrum.
PRIOR_WIDTH = 2.0
#: Largest change of ln C in one step.
MAX_LOG_STEP = 1.5


class SlotLayout:
    """Where each spectrum sits in the slot matrices, and how multipoles bin."""

    def __init__(self, fisher):
        params = fisher.params
        manager = fisher.collection.spectra_manager
        names = [name.upper() for name in params.labels]
        slots = {a + b: (i, j) for i, a in enumerate(names) for j, b in enumerate(names)}
        self.n_slots = len(names)
        self.labels = [manager.label_for_key(key) for key in fisher.spectra_list]
        self.entries = [[slots[label]] for label in self.labels]
        # SYMMETRIC folds E_i B_j and B_i E_j into one spectrum: two entries.
        for key, entry in zip(fisher.spectra_list, self.entries):
            if key.kind.name == "GC" and key.comp_i != key.comp_j:
                i, j = entry[0][0] + 1, entry[0][1] - 1
                if names[i] + names[j] not in self.labels:
                    entry.append((i, j))
        self.ells = np.arange(params.lmin, params.lmax + 1)
        self.bins = fisher.bins
        w = self.bins.shape_weights(getattr(params, "output_convention", "Cl"))
        self.shape_w = w[np.minimum(self.ells, len(w) - 1)]  # w ends at the last bin

    def values(self, cls: dict) -> np.ndarray:
        """``(n_ell, n_spectra)`` over the inference window."""
        return np.stack([cls[label][self.ells] for label in self.labels], axis=-1)

    def pack(self, values: np.ndarray, cls: dict) -> dict[str, np.ndarray]:
        """Inverse of :meth:`values`; the other multipoles come from ``cls``."""
        out = {label: cl.copy() for label, cl in cls.items()}
        for label, column in zip(self.labels, values.T):
            out[label][self.ells] = column
        return out

    def matrices(self, values: np.ndarray) -> np.ndarray:
        """``(..., n_spectra)`` to slot matrices ``(..., n_slots, n_slots)``."""
        M = np.zeros(values.shape[:-1] + (self.n_slots, self.n_slots))
        for s, entry in enumerate(self.entries):
            for a, b in entry:
                M[..., a, b] = M[..., b, a] = values[..., s]
        return M

    def spectra(self, M: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`matrices`."""
        return np.stack(
            [np.mean([M[..., a, b] for a, b in entry], axis=0) for entry in self.entries],
            axis=-1,
        )

    def check_covariance(self, cls: dict) -> None:
        """Raise unless the spectra are a covariance at every multipole."""
        M = self.matrices(self.values(cls))
        bad = self.ells[_min_correlation_eigenvalue(M) < -1e-8]
        if len(bad):
            raise ValueError(
                "The fiducial spectra are not a valid covariance (a negative "
                f"auto-spectrum, or |C_XY| > sqrt(C_XX C_YY)) at ell = {list(bad)[:5]}."
            )

    def bandpowers(self, per_ell: np.ndarray) -> np.ndarray:
        """``(n_ell, ...)`` to ``(n_bins, ...)``: the amplitude of the bin shape."""
        scaled = per_ell / self.shape_w.reshape((-1,) + (1,) * (per_ell.ndim - 1))
        lmin = self.ells[0]
        return np.stack(
            [
                scaled[lo - lmin : hi - lmin + 1].mean(axis=0)
                for lo, hi in zip(self.bins.lmins, self.bins.lmaxs)
            ]
        )

    def binned_vector(self, cls: dict) -> np.ndarray:
        """Bandpowers of ``cls`` on the flat Fisher axis (spectrum-major)."""
        return self.bandpowers(self.values(cls)).T.ravel()


def _min_correlation_eigenvalue(M: np.ndarray) -> np.ndarray:
    """Smallest eigenvalue at each ell, with the diagonal scaled to +-1."""
    d = np.sqrt(np.abs(np.einsum("laa->la", M)))
    d[d == 0] = 1.0
    return np.linalg.eigvalsh(M / (d[:, :, None] * d[:, None, :])).min(axis=1)


class SmoothScaling:
    """Newton step on a few smooth functions of ln(ell) that rescale the fiducial.

    At each multipole the slot matrix becomes ``R exp(D_l) R`` with ``R = C_l^½``
    and ``D_l = sum_k A_k P_k(ln l)``, ``P_k`` Legendre polynomials and ``A_k``
    symmetric. The coefficients take a Fisher-scoring step on the likelihood
    score. For a single spectrum this is ``C_l exp(sum_k a_k P_k)``.

    The result is a valid covariance for any set of fields, whatever the sign of
    the cross-spectra. A cross-spectrum that is zero at every multipole stays zero.

    A start far below the data is first rescaled by the amplitude the data give
    it: the prior would hold it there. From far above, the steps do the work.
    """

    def __init__(self, n_functions: int = 4):
        if n_functions < 1:
            raise ValueError(f"n_functions must be >= 1, got {n_functions}")
        self.n_functions = n_functions
        self._total = None

    def __call__(self, spectra) -> dict[str, np.ndarray]:
        layout = SlotLayout(spectra.fisher_instance)
        cls = spectra.fiducial_spectra
        values = layout.values(cls)
        self._check(values, layout)
        M = layout.matrices(values)

        F = spectra.fisher_instance.get_fisher_matrix()
        score = spectra.get_score().mean(axis=0)
        if self._total is None:
            self._total = 0.0
            scale = self._start_amplitude(layout, M, F, score)
            if (scale != 1).any():
                return layout.pack(layout.spectra(M * scale[:, None] * scale), cls)

        # Constant beyond the bins, where no data constrain the functions.
        low, high = min(layout.bins.lmins), max(layout.bins.lmaxs)
        x = np.log(np.maximum(np.clip(layout.ells, low, high), 1))
        x = 2 * (x - x[0]) / max(x[-1] - x[0], 1e-12) - 1
        phi = np.polynomial.legendre.legvander(x, self.n_functions - 1)

        e, U = np.linalg.eigh(M)
        R = (U * np.sqrt(np.maximum(e, 0.0))[:, None, :]) @ np.swapaxes(U, -1, -2)
        used = values.any(axis=0)
        generators = layout.matrices(np.eye(len(used)))[used]
        J = np.stack(
            [
                layout.bandpowers(layout.spectra(R @ E @ R) * phi[:, k : k + 1]).T.ravel()
                for E in generators
                for k in range(self.n_functions)
            ],
            axis=1,
        )

        step = np.linalg.solve(
            J.T @ F @ J + np.eye(J.shape[1]) / PRIOR_WIDTH**2,
            J.T @ score - self._total / PRIOR_WIDTH**2,
        )
        D = np.einsum(
            "lk,gk,gab->lab", phi, step.reshape(-1, self.n_functions), generators
        )
        shrink = max(1.0, np.abs(np.linalg.eigvalsh(D)).max() / MAX_LOG_STEP)
        # Folding E_i B_j with B_i E_j can leave the covariances: go less far.
        for _ in range(30):
            e, U = np.linalg.eigh(D / shrink)
            new = R @ ((U * np.exp(e)[:, None, :]) @ np.swapaxes(U, -1, -2)) @ R
            new = layout.spectra(new) * used
            lowest = _min_correlation_eigenvalue(layout.matrices(new))
            if (lowest > -1e-9).all():  # 0: one sky, two maps
                break
            shrink *= 2
        self._total = self._total + step / shrink
        return layout.pack(new, cls)

    @staticmethod
    def _start_amplitude(layout, M, F, score) -> np.ndarray:
        """Square root of the factor each slot's start needs, 1 if near or unclear."""
        nbins = layout.bins.nbins
        scale = np.ones(layout.n_slots)
        for s, ((a, b), *_) in enumerate(layout.entries):
            if a != b:
                continue
            rows = slice(s * nbins, (s + 1) * nbins)
            t = layout.bandpowers(M[:, a, a])
            weight = t @ F[rows, rows] @ t
            amplitude = 1 + (t @ score[rows]) / weight
            if amplitude * np.sqrt(weight) > 3 and abs(np.log(amplitude)) > MAX_LOG_STEP:
                scale[a] = np.sqrt(amplitude)
        return scale

    @staticmethod
    def _check(values, layout):
        for label, column, ((a, b), *_) in zip(layout.labels, values.T, layout.entries):
            bad = layout.ells[column <= 0] if a == b else ()
            if len(bad):
                raise ValueError(
                    f"The starting {label} is not positive at ell = {list(bad)[:5]}, "
                    "and a rescaling cannot lift it. Start from any positive "
                    "spectrum, for example a flat one."
                )


def _smoothing_cost(q, D, e, w):
    """Eqs. C.1-C.3 of Bilbao-Ahedo et al. 2021."""
    r2 = ((q - D) / e) ** 2
    length = np.diff(q) ** 2 / (e[1:] ** 2 + e[:-1] ** 2) + 1
    return length @ (w + 0.5 * (r2[1:] + r2[:-1]))


def output_smoothing(spectra) -> dict[str, np.ndarray]:
    """The estimated spectra, smoothed, as the next fiducial (as in ECLIPSE).

    An ``update`` for :meth:`qube.Spectra.iterate_fiducial`. Each spectrum is
    smoothed as ``D_l`` by the rule of Bilbao-Ahedo et al. 2021 (app. C), which
    trades the length of the curve against its distance from the estimates. The
    curve stays within 3 errors of each estimate, a limit the paper does not have.
    Bins are joined by straight lines in ``D_l``.

    To keep a valid covariance, which the paper leaves open, an auto-spectrum is
    held above 2% of its error, and at a multipole where cross-spectra exceed
    the auto-spectra, all of them are reduced by one factor. A cross-spectrum that
    is zero at every multipole stays zero.

    F at this fiducial follows the fluctuations of the data more closely than with
    the default update, so it biases a later fit more.
    """
    spectra._require_invertible_fisher()
    layout = SlotLayout(spectra.fisher_instance)
    cls, ells = spectra.fiducial_spectra, layout.ells
    nbins = layout.bins.nbins
    F, score = spectra.fisher_instance.get_fisher_matrix(), spectra.get_score()
    covariance = np.linalg.inv(F) / len(score)  # of the mean over the maps
    q = layout.binned_vector(cls) + np.linalg.solve(F, score.mean(axis=0))

    to_dl = np.maximum(ells * (ells + 1), 1) / (2 * np.pi)
    # D_b such that a flat D_l = D_b in the bin has the bandpower q_b.
    factor = 1 / layout.bandpowers(1 / to_dl)
    center = layout.bandpowers(ells * layout.shape_w)
    D = q.reshape(-1, nbins) * factor
    e = np.sqrt(np.diag(covariance)).reshape(-1, nbins) * factor
    w = np.linspace(0.5, 7, nbins - 1)  # the paper's weights

    smooth = np.empty_like(D)
    for s, ((a, b), *_) in enumerate(layout.entries):
        unit = np.median(e[s])
        args = (D[s] / unit, e[s] / unit, w)
        smooth[s] = minimize(_smoothing_cost, args[0], args).x * unit
        # The rule prefers a short curve to the points where D_l is steep and
        # well measured, by many sigma.
        smooth[s] = np.clip(smooth[s], D[s] - 3 * e[s], D[s] + 3 * e[s])
        if a == b:
            smooth[s] = np.maximum(smooth[s], 0.02 * e[s])

    M = layout.matrices(smooth.T * layout.values(cls).any(axis=0))
    low = np.minimum(_min_correlation_eigenvalue(M), 0)[:, None, None]
    M = np.where(np.eye(layout.n_slots, dtype=bool), M, M / (1 - low))
    # A straight line between two covariances is made of covariances.
    new = [np.interp(ells, center, column) for column in layout.spectra(M).T]
    return layout.pack(np.transpose(new) / to_dl[:, None], cls)


def _power(M: np.ndarray, power: float) -> np.ndarray:
    e, U = np.linalg.eigh(M)
    return (U * e[..., None, :] ** power) @ np.swapaxes(U, -1, -2)


def fisher_at(fisher, cls: dict) -> np.ndarray:
    """See :meth:`qube.Fisher.get_fisher_matrix_at`."""
    layout = SlotLayout(fisher)
    F, n_spec = fisher.fisher, len(layout.entries)

    def per_bin(vector):
        return layout.matrices(vector.reshape(n_spec, -1).T)

    # F^-1 E[y] is signal plus noise in the bandpowers, at the fiducial.
    total = np.linalg.solve(F, fisher.expected_y)
    shift = layout.binned_vector(cls) - layout.binned_vector(fisher.fiducial_spectra)
    T_fid, T_new = per_bin(total), per_bin(total + shift)
    bad = np.linalg.eigvalsh(np.stack([T_fid, T_new])).min(axis=(0, 2)) <= 0
    if bad.any():
        raise ValueError(
            f"Signal plus noise is not positive in bins {list(np.flatnonzero(bad))[:5]}: "
            "the data hardly constrain them, or the spectra are too low there. F "
            "cannot be rescaled; use set_fiducial(cls) instead."
        )

    # G^T T_fid^-1 G = T_new^-1, so F_new[E, E'] = F_fid[G E G^T, G E' G^T].
    G = _power(T_fid, 0.5) @ _power(T_new, -0.5)
    E = layout.matrices(np.eye(n_spec))[:, None]
    image = layout.spectra(G @ E @ np.swapaxes(G, -1, -2))  # (spectrum, bin, spectrum)
    B = np.block(
        [[np.diag(image[s, :, t]) for s in range(n_spec)] for t in range(n_spec)]
    )
    return B.T @ F @ B
