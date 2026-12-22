"""Model-free updates of the fiducial spectra, and F carried to another theory (ADR-0024).

Both treat the spectra at one multipole (or bin) as a symmetric matrix over the
**slots**, the labels of ``params.labels`` (T, E, B, a second map's T, ...), so
any set of fields and cross-spectra follows the same algebra.
"""

from __future__ import annotations

import numpy as np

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
        self.shape_w = self.bins.shape_weights(getattr(params, "output_convention", "Cl"))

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
        w = self.shape_w[np.minimum(self.ells, len(self.shape_w) - 1)]
        scaled = per_ell / w.reshape((-1,) + (1,) * (per_ell.ndim - 1))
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
                return self._pack(M * scale[:, None] * scale, layout, cls)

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
        return self._pack(new, layout, cls)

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
    def _pack(new, layout, cls) -> dict[str, np.ndarray]:
        out = {label: values.copy() for label, values in cls.items()}
        for label, (a, b) in layout.label_slots.items():
            out[label][layout.ells] = new[:, a, b]
        return out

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
