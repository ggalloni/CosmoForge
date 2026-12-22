"""Model-free updates of the fiducial spectra, and F carried to another theory (ADR-0024).

Both treat the spectra at one multipole (or bin) as a symmetric matrix over the
**slots**, the labels of ``params.labels`` (T, E, B, a second map's T, ...), so
any set of fields and cross-spectra follows the same algebra.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from cosmocore.conventions.cmb import _SLOT_INDEX_WITHIN_COMPONENT, _slot_offsets

#: Prior width on ln(C / C_start) for each smooth function: a direction the
#: data do not constrain stays at the starting spectrum.
PRIOR_WIDTH = 2.0
#: Largest change of ln C in one step.
MAX_LOG_STEP = 1.5


class SlotLayout:
    """Where each spectrum sits in the slot matrices, and how multipoles bin."""

    def __init__(self, fisher):
        params = fisher.params
        offsets = _slot_offsets(tuple(params.spins))
        self.n_slots = len(params.labels)
        self.label_slots = {
            (a + b).upper(): (i, j)
            for i, a in enumerate(params.labels)
            for j, b in enumerate(params.labels)
            if (a + b).upper() in fisher.fiducial_cls  # BE is not always there
        }
        self.ells = np.arange(params.lmin, params.lmax + 1)
        self.bins = fisher.bins
        w = self.bins.shape_weights(getattr(params, "output_convention", "Cl"))
        self.shape_w = w[np.minimum(self.ells, len(w) - 1)]  # w ends at the last bin

        def slots(key):
            return tuple(
                offsets[comp] + _SLOT_INDEX_WITHIN_COMPONENT[slot]
                for comp, slot in zip((key.comp_i, key.comp_j), key.kind.slots)
            )

        # SYMMETRIC folds E_i B_j and B_i E_j into one spectrum: two entries.
        listed = {slots(k) for k in fisher.spectra_list}
        self.entries = []
        for key in fisher.spectra_list:
            entry = [slots(key)]
            if key.kind.name == "GC" and key.comp_i != key.comp_j:
                a, b = entry[0]
                folded = (a + 1, b - 1)
                if folded not in listed:
                    entry.append(folded)
            self.entries.append(entry)

    def same_spectrum(self, given) -> list[tuple[str, list[str]]]:
        """``(label, labels it also sets)`` for each label in ``given``.

        TE also sets ET; where E_i B_j and B_i E_j are folded, one sets the other.
        """
        out, done = [], set(given)
        folded = [entry for entry in self.entries if len(entry) > 1]
        for groups in ([[slot] for slot in self.label_slots.values()], folded):
            for group in groups:
                names = [
                    label
                    for label, (a, b) in self.label_slots.items()
                    if (a, b) in group or (b, a) in group
                ]
                known = [label for label in names if label in done]
                if known and len(known) < len(names):
                    out.append((known[0], [n for n in names if n not in done]))
                    done.update(names)
        return out

    def check_covariance(self, M: np.ndarray) -> None:
        """Raise unless the slot matrices are positive semi-definite."""
        bad = self.ells[_min_correlation_eigenvalue(M) < -1e-8]
        if len(bad):
            raise ValueError(
                "The fiducial spectra are not a valid covariance (a negative "
                f"auto-spectrum, or |C_XY| > sqrt(C_XX C_YY)) at ell = {list(bad)[:5]}."
            )

    def matrices(self, cls: dict) -> np.ndarray:
        """``(n_ell, n_slots, n_slots)`` over the inference window."""
        M = np.zeros((len(self.ells), self.n_slots, self.n_slots))
        for label, (a, b) in self.label_slots.items():
            M[:, a, b] = M[:, b, a] = np.asarray(cls[label], dtype=float)[self.ells]
        return M

    def pack(self, M: np.ndarray, cls: dict) -> dict[str, np.ndarray]:
        """Inverse of :meth:`matrices`; the other multipoles come from ``cls``."""
        out = {label: values.copy() for label, values in cls.items()}
        for label, (a, b) in self.label_slots.items():
            out[label][self.ells] = M[:, a, b]
        return out

    def spectra(self, M: np.ndarray) -> np.ndarray:
        """Slot matrices ``(..., n_slots, n_slots)`` to ``(..., n_spectra)``."""
        return np.stack(
            [np.mean([M[..., a, b] for a, b in entry], axis=0) for entry in self.entries],
            axis=-1,
        )

    def to_matrices(self, values: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`spectra`."""
        M = np.zeros(values.shape[:-1] + (self.n_slots, self.n_slots))
        for s, entry in enumerate(self.entries):
            for a, b in entry:
                M[..., a, b] = M[..., b, a] = values[..., s]
        return M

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
        return self.bandpowers(self.spectra(self.matrices(cls))).T.ravel()


def _sqrtm(M: np.ndarray, power: float = 0.5) -> np.ndarray:
    e, U = np.linalg.eigh(M)
    return (U * np.maximum(e, 0.0)[..., None, :] ** power) @ np.swapaxes(U, -1, -2)


def _min_correlation_eigenvalue(M: np.ndarray) -> np.ndarray:
    """Smallest eigenvalue at each ell, with the diagonal scaled to +-1."""
    d = np.sqrt(np.abs(np.einsum("laa->la", M)))
    d[d == 0] = 1.0
    return np.linalg.eigvalsh(M / (d[:, :, None] * d[:, None, :])).min(axis=1)


def _blocks(M: np.ndarray) -> list[list[int]]:
    """Groups of slots linked by a non-zero cross-spectrum."""
    d = np.sqrt(np.einsum("laa->la", M))
    # Relative cut: rounding must not link slots that no spectrum links.
    linked = np.any(np.abs(M) > 1e-10 * d[:, :, None] * d[:, None, :], axis=0)
    linked |= np.eye(len(linked), dtype=bool)  # also a slot with no power yet
    for _ in range(len(linked)):
        linked = (linked.astype(int) @ linked.astype(int)) > 0
    return [list(g) for g in sorted({tuple(np.flatnonzero(row)) for row in linked})]


class SmoothScaling:
    """Newton step on a few smooth functions of ln(ell) that rescale the fiducial.

    At each multipole the slot matrix becomes ``R exp(D_l) R`` with ``R = C_l^½``
    and ``D_l = sum_k A_k P_k(ln l)``, ``P_k`` Legendre polynomials and ``A_k``
    symmetric. The coefficients take a Fisher-scoring step on the likelihood
    score. For a single spectrum this is ``C_l exp(sum_k a_k P_k)``.

    The result is a valid covariance for any set of fields, whatever the sign of
    the cross-spectra. A cross-spectrum that is zero at every multipole, and does
    not link two slots through a third, stays zero.

    A start far below the data is first rescaled by the amplitude the data give
    it: the prior would hold it there. From far above, the steps do the work.
    """

    def __init__(self, n_functions: int = 4):
        if n_functions < 1:
            raise ValueError(f"n_functions must be >= 1, got {n_functions}")
        self.n_functions = n_functions
        self._total = 0.0

    def __call__(self, spectra) -> dict[str, np.ndarray]:
        layout = SlotLayout(spectra.fisher_instance)
        cls = spectra.fiducial_cls
        M = layout.matrices(cls)
        self._check(M, layout, cls)

        F = spectra.fisher_instance.get_fisher_matrix()
        score = spectra.get_score().mean(axis=0)
        if isinstance(self._total, float):  # first call
            scale = self._start_amplitude(layout, M, F, score)
            if (scale != 1).any():
                return layout.pack(M * scale[:, None] * scale, cls)

        # Constant beyond the bins, where no data constrain the functions.
        low, high = min(layout.bins.lmins), max(layout.bins.lmaxs)
        x = np.log(np.maximum(np.clip(layout.ells, low, high), 1))
        x = 2 * (x - x[0]) / max(x[-1] - x[0], 1e-12) - 1
        phi = np.polynomial.legendre.legvander(x, self.n_functions - 1)

        R = _sqrtm(M)
        generators = []
        for block in _blocks(M):
            for i, a in enumerate(block):
                for b in block[i:]:
                    E = np.zeros((layout.n_slots, layout.n_slots))
                    E[a, b] = E[b, a] = 1.0
                    generators.append(E)
        generators = np.array(generators)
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
            new = layout.to_matrices(layout.spectra(new))
            if (_min_correlation_eigenvalue(new) > -1e-9).all():  # 0: one sky, two maps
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
    def _check(M, layout, cls):
        for label, (a, b) in layout.label_slots.items():
            bad = layout.ells[M[:, a, a] <= 0] if a == b else ()
            if len(bad):
                raise ValueError(
                    f"The starting {label} is not positive at ell = {list(bad)[:5]}, "
                    "and a rescaling cannot lift it. Start from any positive "
                    "spectrum, for example a flat one."
                )
        layout.check_covariance(M)


def _smoothing_cost(q, D, e, w):
    """Eqs. C.1-C.3 of Bilbao-Ahedo et al. 2021, and the gradient in ``q``."""
    step, r = np.diff(q), (q - D) / e
    s = e[1:] ** 2 + e[:-1] ** 2
    length = step**2 / s + 1
    misfit = w + 0.5 * (r[1:] ** 2 + r[:-1] ** 2)
    along = 2 * step / s * misfit
    gradient = np.zeros_like(q)
    gradient[1:] += along + length * r[1:] / e[1:]
    gradient[:-1] += -along + length * r[:-1] / e[:-1]
    return length @ misfit, gradient


def _reduce_crosses(C, signal_to_noise):
    """Make ``C`` positive by reducing the cross-spectra of the noisiest slots.

    Slots enter from the best measured on. Each one's crosses with those already
    in are scaled down, if needed, to a multiple correlation of 0.999.
    """
    d = np.sqrt(np.diag(C))
    K = C / np.outer(d, d)
    order = np.argsort(-signal_to_noise)
    for n in range(1, len(order)):
        new, known = order[n], order[:n]
        row = K[new, known]
        squared = row @ np.linalg.solve(K[np.ix_(known, known)], row)
        if squared > 0.999:
            K[new, known] = K[known, new] = row * np.sqrt(0.999 / squared)
    return K * np.outer(d, d)


class OutputSmoothing:
    """The estimated spectra, smoothed, as the next fiducial (as in ECLIPSE).

    An ``update`` for :meth:`qube.Spectra.iterate_fiducial`. Each spectrum is
    smoothed as ``D_l`` by the rule of Bilbao-Ahedo et al. 2021 (app. C), which
    trades the length of the curve against its distance from the estimates. The
    curve stays within 3 errors of each estimate, a limit the paper does not have.
    Bins are joined by straight lines in ``D_l``.

    To keep a valid covariance, which the paper leaves open, an auto-spectrum is
    held above 2% of its error, and cross-spectra are reduced where they exceed
    the auto-spectra, those of the noisiest field first. A cross-spectrum that is
    zero at every multipole stays zero.

    The result follows the estimates more closely than the default update, so F at
    this fiducial biases a later fit more. See
    :meth:`qube.Fisher.get_fisher_matrix_at`.

    Parameters
    ----------
    strength : float
        Multiplies the weights of the paper, which grow from 0.5 at the lowest
        multipole to 7 at the highest. Larger is smoother; 0 only fits the points.
    """

    def __init__(self, strength: float = 1.0):
        if not strength >= 0:
            raise ValueError(f"strength must be >= 0, got {strength}")
        self.strength = strength

    def __call__(self, spectra) -> dict[str, np.ndarray]:
        spectra._require_invertible_fisher()
        layout = SlotLayout(spectra.fisher_instance)
        cls, ells = spectra.fiducial_cls, layout.ells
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
        w = self.strength * np.linspace(0.5, 7, nbins - 1)

        smooth = np.empty_like(D)
        signal_to_noise = np.empty((nbins, layout.n_slots))
        for s, ((a, b), *_) in enumerate(layout.entries):
            unit = np.median(e[s])
            args = (D[s] / unit, e[s] / unit, w)
            smooth[s] = minimize(_smoothing_cost, args[0], args, jac=True).x * unit
            # The rule prefers a short curve to the points where D_l is steep and
            # well measured, by many sigma.
            smooth[s] = np.clip(smooth[s], D[s] - 3 * e[s], D[s] + 3 * e[s])
            if a == b:
                smooth[s] = np.maximum(smooth[s], 0.02 * e[s])
                signal_to_noise[:, a] = smooth[s] / e[s]

        linked = np.zeros((layout.n_slots, layout.n_slots), dtype=bool)
        for block in _blocks(layout.matrices(cls)):
            linked[np.ix_(block, block)] = True
        noisy = layout.to_matrices(smooth.T) * linked
        valid = np.array([_reduce_crosses(*x) for x in zip(noisy, signal_to_noise)])
        # Folding E_i B_j with B_i E_j again can undo it: then reduce all alike.
        valid = layout.to_matrices(layout.spectra(valid))
        low = np.minimum(_min_correlation_eigenvalue(valid), 0)[:, None, None]
        valid = np.where(np.eye(layout.n_slots, dtype=bool), valid, valid / (1 - low))

        # A straight line between two covariances is made of covariances.
        x = np.clip(ells, center[0], center[-1])
        right = np.clip(np.searchsorted(center, x), min(1, nbins - 1), nbins - 1)
        left = np.maximum(right - 1, 0)
        t = ((x - center[left]) / np.maximum(center[right] - center[left], 1e-12))[
            :, None, None
        ]
        new = (1 - t) * valid[left] + t * valid[right]
        return layout.pack(new / to_dl[:, None, None], cls)


def fisher_at(fisher, cls: dict) -> np.ndarray:
    """See :meth:`qube.Fisher.get_fisher_matrix_at`."""
    layout = SlotLayout(fisher)
    F, nbins = fisher.fisher, layout.bins.nbins

    def per_bin(vector):
        return layout.to_matrices(vector.reshape(-1, nbins).T)

    # F^-1 E[y] is signal plus noise in the bandpowers, at the fiducial.
    total = np.linalg.solve(F, fisher.expected_y)
    shift = layout.binned_vector(cls) - layout.binned_vector(fisher.fiducial_cls)
    T_fid, T_new = per_bin(total), per_bin(total + shift)
    for name, T in (("fiducial", T_fid), ("requested", T_new)):
        bad = np.flatnonzero(np.linalg.eigvalsh(T).min(axis=1) <= 0)
        if len(bad):
            raise ValueError(
                f"Signal plus noise is not positive in bins {list(bad)[:5]} for the "
                f"{name} spectra, so F cannot be rescaled there."
            )

    # G^T T_fid^-1 G = T_new^-1, so F_new[E, E'] = F_fid[G E G^T, G E' G^T].
    G = _sqrtm(T_fid) @ _sqrtm(T_new, -0.5)
    n_spec = len(layout.entries)
    B = np.zeros_like(F)
    for s in range(n_spec):
        E = layout.to_matrices(np.eye(n_spec)[s])
        image = layout.spectra(G @ E @ np.swapaxes(G, -1, -2))
        for t in range(n_spec):
            idx = np.arange(nbins)
            B[t * nbins + idx, s * nbins + idx] = image[:, t]
    return B.T @ F @ B
