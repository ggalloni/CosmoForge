"""
ALMSLike: Alm-based Lossless Masked-Sky Likelihood.

The harmonic-space (alm) form of the Gaussian likelihood.

The pixel likelihood with ``C = N + Vᵀ Λ V`` is rewritten on the harmonic
modes kept by the computation basis. With ``M = V N⁻¹ Vᵀ`` and
``b = V N⁻¹ d``, the generalised-least-squares harmonic estimate

    â = N_h b,      N_h = M⁻¹

is Gaussian with covariance ``Λ + N_h``, and

    dᵀ C⁻¹ d + ln|C| = âᵀ (Λ + N_h)⁻¹ â + ln|Λ + N_h|
                       + [dᵀ N⁻¹ d − bᵀ N_h b + ln|N| + ln|M|].

The bracket does not depend on the spectra.
``N`` is the basis's effective noise (it includes ``S_fixed`` when the basis
splits the multipole range).

``â`` and ``N_h`` can be computed only when ``M`` is well conditioned, which
depends on the mask and ``lmax`` together. The likelihoods do not need them.
With ``R = Λ^{1/2}``, the same number is

    dᵀ C⁻¹ d + ln|C| = dᵀ N⁻¹ d − (R b)ᵀ (I + R M R)⁻¹ (R b)
                       + ln|N| + ln|I + R M R|,

which only needs ``M`` and ``b`` and holds for a singular ``M``. :class:`ALMSLike`
evaluates this form; ``â`` and ``N_h`` are derived only when asked for. Marginals
over a subset of modes come from a triangular root of ``M`` and stay exact where
``N_h`` cannot be computed. Its ``χ²`` and ``ln L`` equal
:class:`picslike.PICSLike`'s on the same harmonic basis.
"""

from __future__ import annotations

from itertools import accumulate
from types import SimpleNamespace

import healpy as hp
import numpy as np
from astropy.io import fits
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpocon, dtrcon
from scipy.sparse import csr_matrix

from cosmocore import cholesky_factor, cholesky_solve, mask_fingerprint
from cosmocore.basis import (
    mode_table,
    real_alm_to_healpy,
    real_cov_to_healpy,
    real_cov_to_healpy_complex,
)
from cosmocore.basis.harmonic_basis import HarmonicBasisBuilder

from .base import BaseLikelihood


def _triangularise(white: np.ndarray, n: int, k: int) -> tuple:
    """QR of ``[A | z1 | (z2)]``: triangular ``A`` and rotated ``z``, same products."""
    root = np.linalg.qr(white, mode="r")[:n]
    return root[:, :n], root[:, n : n + k], root[:, -k:]


class ALMSLike(BaseLikelihood):
    """
    ALMSLike: Alm-based Lossless Masked-Sky Likelihood.

    The Gaussian likelihood evaluated on harmonic coefficients. Lossless: it
    equals the pixel likelihood exactly on a masked sky.

    Takes the same arguments as :class:`picslike.PICSLike`; ``basis`` must
    select the harmonic method (the default here). After setup,
    :meth:`get_alm` and :meth:`get_N_h` return the alm estimate and its noise
    covariance, when the mask lets them exist.

    ``target`` turns it into the **marginal** likelihood of a subset of modes:
    every other mode is integrated out, which for a Gaussian means keeping the
    ``target`` block of ``â`` and of ``Λ + N_h``. Adding ``condition_on`` gives
    the **conditional** likelihood of ``target`` given the observed
    ``condition_on`` modes (anything in neither set is integrated out), so
    ``ln L(t, g) = ln L_marginal(g) + ln L_conditional(t | g)``. Values are then
    on their own scale, not PICSLike's. See :meth:`select_modes` for the
    selector forms and :meth:`get_mode_table` for what each mode is.

    :meth:`save_data` writes a triangular root of ``M``, ``dᵀN⁻¹d``, ``ln|N|`` and the
    mode table to a FITS file. ``alm_data=<file>`` reads them back instead of building
    them: no maps, mask, noise covariance or basis are needed, only the
    config's fields, spectra, beam and parameter grid. A ``pixel_filter`` or
    ``signal_operator`` is already inside the saved data, so neither can be
    given again.
    """

    _DATA_VERSION = 2
    _MIN_RCOND = 1e-12  # reciprocal condition number an inversion must have

    def __init__(
        self,
        params=None,
        basis=None,
        *args,
        target=None,
        condition_on=None,
        alm_data=None,
        **kwargs,
    ) -> None:
        if basis is None:
            basis = "harmonic"
        if condition_on is not None and target is None:
            raise ValueError("condition_on needs a target to condition.")
        self._target = target
        self._condition_on = condition_on
        self._invalidate_data_cache()
        super().__init__(params, basis, *args, **kwargs)
        if (self._basis_config or {}).get("method") != "harmonic":
            raise ValueError(f"ALMSLike needs basis method 'harmonic'; got {basis!r}.")
        if alm_data is not None and not (
            self.signal_operator is None and self.pixel_filter is None
        ):
            raise ValueError(
                "signal_operator and pixel_filter cannot be used with alm_data: the "
                "saved data already contain the ones of the run that wrote them."
            )
        self._alm_file = alm_data
        if alm_data is not None and self._injected_mask is None:
            # The fields need a mask, but nothing read from the file depends on it.
            npix = hp.nside2npix(self.params.nside)
            self._injected_mask = np.ones((npix, self.params.nfields))

    def _invalidate_data_cache(self) -> None:
        self._root_cache = None
        self._info_cache = None
        self._alm_cache = None
        self._target_idx = None
        self._given_idx = None
        self._mode_groups = {}
        self._sector_cache = {}
        self._cond_cache = None

    def _root_data(self) -> tuple:
        """Return ``(A, z1, z2, dᵀN⁻¹d, ln|N|)``, cached. Exists for any mask.

        ``A`` is triangular with ``AᵀA = M`` and ``Aᵀz = b``, from the QR
        factorisation of the noise-whitened ``Vᵀ``. Its condition number is the
        square root of ``M``'s, so modes the mask hides keep their digits.
        """
        if self._root_cache is not None:
            return self._root_cache
        if getattr(self, "_alm_file", None) is not None:
            return self._read_data()
        bm = self.basis_manager
        whiten = [bm._V.T, self.maps1]
        if self.params.do_cross:
            whiten.append(self.maps2)
        white = solve_triangular(bm._N_chol[0], np.hstack(whiten), lower=True)
        n, k = len(bm._V), self.maps1.shape[1]
        w1, w2 = white[:, n : n + k], white[:, -k:]
        d_Ninv_d = np.einsum("in,in->n", w1, w2)
        A, z1, z2 = _triangularise(white, n, k)
        self._root_cache = (A, z1, z2, d_Ninv_d, float(bm._log_det_N))
        return self._root_cache

    def _info_data(self) -> tuple:
        """Return ``(M, b1, b2, dᵀN⁻¹d, ln|N|)``, cached. Exists for any mask."""
        if self._info_cache is None:
            A, z1, z2, d_Ninv_d, log_det_N = self._root_data()
            self._info_cache = (A.T @ A, A.T @ z1, A.T @ z2, d_Ninv_d, log_det_N)
        return self._info_cache

    def _marginal_data(self, keep: np.ndarray) -> tuple:
        """:meth:`_info_data` of the modes ``keep``, every other mode integrated out.

        A QR factorisation with the other modes first leaves ``keep``'s own ``A``
        in the last block, so neither ``M`` nor ``N_h`` is inverted.
        """
        A, z1, z2, _, _ = self._root_data()
        n, k = A.shape[1], z1.shape[1]
        drop = np.setdiff1d(np.arange(n), keep)
        rcond = 0.0
        if len(A) == n:
            A, z1, z2 = _triangularise(np.hstack([A[:, drop], A[:, keep], z1, z2]), n, k)
            rcond = dtrcon(A / np.linalg.norm(A, axis=0))[0]  # noise-unit free
        if rcond < self._MIN_RCOND:
            raise ValueError(
                f"The mask or pixel_filter leaves some of the {n} modes the basis "
                f"keeps without any data (1/cond = {rcond:.0e}), so target cannot "
                "separate them from the others. Lower lmax or widen the mask; the "
                "full likelihood (no target) does not need this."
            )
        q = len(drop)
        A, z1, z2 = A[q:, q:], z1[q:], z2[q:]
        log_det_M = 2.0 * float(np.sum(np.log(np.abs(np.diag(A)))))
        chi2 = np.einsum("in,in->n", z1, z2)
        return A.T @ A, A.T @ z1, A.T @ z2, chi2, -log_det_M

    def _alm_data(self) -> tuple:
        """Return ``(â1, â2, N_h, chi2_offset, logdet_offset)``, cached.

        Raises ``ValueError`` when ``M`` cannot be inverted.
        """
        if self._alm_cache is not None:
            return self._alm_cache
        M, b1, b2, d_Ninv_d, log_det_N = self._info_data()
        why = (
            "the alm estimate and N_h cannot be computed reliably. This depends on "
            "the mask and lmax together: lower lmax or widen the mask. The "
            "likelihoods, target and condition_on included, do not need them."
        )
        if getattr(self, "_alm_file", None) is None and len(M) > len(self.maps1):
            raise ValueError(
                f"n_modes ({len(M)}) exceeds n_pix ({len(self.maps1)}): {why}"
            )
        try:
            M_chol = cholesky_factor(M)
            rcond = dpocon(M_chol[0], np.linalg.norm(M, 1), uplo="L")[0]
        except np.linalg.LinAlgError:
            rcond = 0.0
        if rcond < self._MIN_RCOND:
            raise ValueError(
                f"V N^-1 V^T is not positive definite to working precision (1/cond = "
                f"{rcond:.0e}), because the mask or pixel_filter hides almost all "
                f"of some modes the basis keeps: {why}"
            )
        N_h = cholesky_solve(M_chol, np.eye(len(M)))
        log_det_M = 2.0 * float(np.sum(np.log(np.diag(M_chol[0]))))
        alm1 = cholesky_solve(M_chol, b1)
        alm2 = cholesky_solve(M_chol, b2) if self.params.do_cross else alm1
        chi2_offset = d_Ninv_d - np.einsum("in,in->n", b1, alm2)
        self._alm_cache = (alm1, alm2, N_h, chi2_offset, log_det_N + log_det_M)
        return self._alm_cache

    def _labels_and_spins(self) -> tuple[list[str], list[int]]:
        fields = self.collection.fields
        return [lab for f in fields for lab in f.labels], [f.spin for f in fields]

    def save_data(self, path) -> None:
        """Write the compressed data and the mode table to a FITS file.

        HDUs: ``A`` (triangular, ``AᵀA = M = V N⁻¹ Vᵀ``), ``Z1``
        (``AᵀZ1 = b = V N⁻¹ d``; and ``Z2`` when cross), ``DND`` (``dᵀN⁻¹d``, one per
        simulation) and ``MODES`` (label, spin, ell, m per row);
        the primary header holds ``ln|N|``, the config identity and the alm convention
        (see :mod:`cosmocore.basis.healpy_alm`). They exist for any mask; when ``M`` is
        invertible, ``N_h = M⁻¹`` and ``â = N_h b``. Read it back with
        ``ALMSLike(config, alm_data=path)``. Only rank 0 writes.
        """
        data = self._root_data()
        if self.rank == 0:
            self._write_fits(path, *data)
        self.comm.Barrier()  # nobody reads the file before it is complete

    def _write_fits(self, path, A, z1, z2, d_Ninv_d, log_det_N) -> None:
        labels, spins = self._labels_and_spins()
        if getattr(self, "_alm_file", None) is None:
            bm = self.basis_manager
            layout = (bm._lmin_smw, bm._lmax_smw, bm._lmin_signal, bm.lmax_signal)
            has_operator = self.signal_operator is not None
        else:
            layout = self._file_layout
            has_operator = self._file_has_operator
        head = fits.Header()
        head["CFVERS"] = (self._DATA_VERSION, "ALMSLike data format version")
        head["NSIDE"] = self.params.nside
        head["DOCROSS"] = bool(self.params.do_cross)
        head["LABELS"] = ",".join(labels)
        head["SPINS"] = ",".join(map(str, spins))
        head["LOGDETN"] = (log_det_N, "ln|N|, spectrum independent")
        head["SIGNALOP"] = (has_operator, "signal_operator is inside Z1 and A")
        head["LMIN"], head["LMAX"] = (
            (int(layout[0]), "basis lmin"),
            (int(layout[1]), "basis lmax"),
        )
        head["LMINSIG"] = (",".join(str(int(x)) for x in layout[2]), "lmin per field")
        head["LMAXSIG"] = (int(layout[3]), "lmax of the signal model")
        if getattr(self, "_alm_file", None) is None:
            head["MASKFP"] = (mask_fingerprint(self.mask).hex(), "active-pixel digest")
        head["COMMENT"] = "Rows are real alm: m=0, then cos and sin rows per |m|."
        head["COMMENT"] = "healpy: a_l0 = s r_l0, a_lm = s (r_cos - i r_sin)/sqrt(2),"
        head["COMMENT"] = "s = +1 for spin 0, -1 for E and B."
        head["COMMENT"] = "A^T A = M = V N^-1 V^T, A^T Z1 = b = V N^-1 d."
        head["COMMENT"] = "DND = d^T N^-1 d."
        head["COMMENT"] = "If M is invertible: N_h = M^-1 is cov(noise) of a = N_h b."
        hdus = [fits.PrimaryHDU(header=head), fits.ImageHDU(z1, name="Z1")]
        if self.params.do_cross:
            hdus.append(fits.ImageHDU(z2, name="Z2"))
        hdus += [
            fits.ImageHDU(A, name="A"),
            fits.ImageHDU(np.asarray(d_Ninv_d), name="DND"),
            fits.BinTableHDU(self.get_mode_table(), name="MODES"),
        ]
        fits.HDUList(hdus).writeto(path, overwrite=True)

    def _read_data(self) -> tuple:
        """Load :meth:`save_data`'s file and check it fits the config."""
        with fits.open(self._alm_file, memmap=True) as hdul:
            head = hdul[0].header
            if head.get("CFVERS") != self._DATA_VERSION:
                raise ValueError(
                    f"Unsupported ALMSLike data version {head.get('CFVERS')}; "
                    "write the file again with save_data."
                )
            labels, spins = self._labels_and_spins()
            found = (
                head["LABELS"].split(","),
                [int(x) for x in head["SPINS"].split(",")],
                head["NSIDE"],
            )
            if found != (labels, spins, self.params.nside):
                raise ValueError(
                    f"{self._alm_file} holds labels, spins, nside {found}; the "
                    f"config has {(labels, spins, self.params.nside)}."
                )
            if bool(self.params.do_cross) != head["DOCROSS"]:
                raise ValueError(f"do_cross does not match {self._alm_file}.")
            modes = hdul["MODES"].data
            self._file_mode_table = np.array(
                list(zip(modes["label"], modes["spin"], modes["ell"], modes["m"])),
                dtype=self._mode_dtype(),
            )
            z1 = hdul["Z1"].data.astype(np.float64)
            if z1.shape[1] != self.params.nsims:
                raise ValueError(
                    f"{self._alm_file} holds {z1.shape[1]} simulations; the config "
                    f"has nsims={self.params.nsims}."
                )
            # Files written before the operator existed have no such key.
            self._file_has_operator = head.get("SIGNALOP", False)
            self._file_layout = (
                head["LMIN"],
                head["LMAX"],
                [int(x) for x in head["LMINSIG"].split(",")],
                head["LMAXSIG"],
            )
            self._root_cache = (
                hdul["A"].data.astype(np.float64),
                z1,
                hdul["Z2"].data.astype(np.float64) if head["DOCROSS"] else z1,
                hdul["DND"].data.astype(np.float64),
                float(head["LOGDETN"]),
            )
        return self._root_cache

    def _mode_dtype(self) -> list:
        width = max(len(lab) for lab in self._labels_and_spins()[0])
        return [("label", f"U{width}"), ("spin", int), ("ell", int), ("m", int)]

    def _lambda_builder(self):
        """The basis's ``Λ`` builder, rebuilt from the file's layout (no V, no N)."""
        if getattr(self, "_file_builder", None) is None:
            lmin, lmax, lsig, lmax_signal = self._file_layout
            spins = self._labels_and_spins()[1]
            # Same mode counts as ComputationBasis._init_mode_counts.
            per = [
                (2 if s == 2 else 1) * ((lmax + 1) ** 2 - max(lmin, ls) ** 2)
                for s, ls in zip(spins, lsig)
            ]
            base = (lmax + 1) ** 2 - max(lmin, lsig[0]) ** 2
            self._file_builder = HarmonicBasisBuilder(
                SimpleNamespace(
                    _theta_tuple=None,
                    _phi_tuple=None,
                    _spins=spins,
                    n_components=len(spins),
                    lmax=lmax,
                    lmax_signal=lmax_signal,
                    _lmin_smw=lmin,
                    _lmax_smw=lmax,
                    _lmin_signal=lsig,
                    _n_modes_base=base,
                    _n_modes_per_component=base,
                    _n_modes_per_component_list=per,
                    n_modes=base,
                    n_modes_total=sum(per),
                    _mode_offsets=list(accumulate(per, initial=0)),
                    _pix_offsets=None,
                    n_pix=None,
                    _beam=None,
                )
            )
        return self._file_builder

    def get_mode_table(self) -> np.ndarray:
        """One record per row of ``â``: its config ``label``, ``spin``, ``ell``, ``m``.

        ``m < 0`` marks the sine row of ``|m|``. Labels are the config's
        ``labels`` (``"T"``, or ``"E"`` and ``"B"`` for a spin-2 field).
        """
        if getattr(self, "_alm_file", None) is not None:
            self._root_data()
            return self._file_mode_table
        bm = self.basis_manager
        fields = self.collection.fields
        return mode_table(
            [f.labels for f in fields],
            [f.spin for f in fields],
            [max(bm._lmin_smw, bm._lmin_signal[i]) for i in range(len(fields))],
            bm._lmax_smw,
        )

    def select_modes(self, selector) -> np.ndarray:
        """Row indices of ``â`` picked by ``selector``.

        ``selector`` is a config label (``"B"``), a list of labels, a dict
        ``{"labels": [...], "ell": int | (lmin, lmax)}`` (either key may be
        left out), or an array of row indices.
        """
        table = self.get_mode_table()
        if isinstance(selector, str):
            selector = {"labels": [selector]}
        elif isinstance(selector, (list, tuple)) and all(
            isinstance(x, str) for x in selector
        ):
            selector = {"labels": list(selector)}
        if not isinstance(selector, dict):
            idx = np.asarray(selector)
            if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
                raise ValueError("Mode indices must be a 1-D integer array.")
            idx = np.unique(idx)
            if idx.size == 0 or idx[0] < 0 or idx[-1] >= len(table):
                raise ValueError(f"Mode indices must lie in [0, {len(table)}).")
            return idx

        unknown = set(selector) - {"labels", "ell"}
        if unknown:
            raise ValueError(f"Unknown selector keys {sorted(unknown)}.")
        keep = np.ones(len(table), dtype=bool)
        if "labels" in selector:
            labels = (
                [selector["labels"]]
                if isinstance(selector["labels"], str)
                else selector["labels"]
            )
            declared = [lab for f in self.collection.fields for lab in f.labels]
            for lab in labels:
                if declared.count(lab) != 1:
                    raise ValueError(
                        f"Label {lab!r} must name exactly one declared component; "
                        f"declared labels are {declared}."
                    )
            keep &= np.isin(table["label"], labels)
        if "ell" in selector:
            ell = selector["ell"]
            lo, hi = (ell, ell) if np.isscalar(ell) else ell
            keep &= (table["ell"] >= lo) & (table["ell"] <= hi)
        idx = np.flatnonzero(keep)
        if idx.size == 0:
            raise ValueError(
                f"Selector {selector} picks no mode; the basis keeps "
                f"ell in [{table['ell'].min()}, {table['ell'].max()}]."
            )
        return idx

    def compute(self) -> None:
        # Validate and compress on every rank first: a rank with no grid points
        # would otherwise skip the check and wait in compute()'s collectives.
        self._sector("full" if self._target is None else "target")
        super().compute()

    def run(self):
        """Run the analysis; with ``alm_data`` only the theory side is set up."""
        if self._alm_file is None:
            return super().run()
        self.setup_parameter_grid()
        if self.rank == 0:
            self.setup_fields()
            self.setup_cls(lmax=self.lmax_signal)
            self.setup_beams(lmax=self.lmax_signal)
        if self.size > 1:
            root = self.rank == 0  # workers have no collection yet
            self.params = self.comm.bcast(self.params if root else None, root=0)
            self.collection = self.comm.bcast(self.collection if root else None, root=0)
        self.compute()  # every rank reads the file itself
        self.comm.Barrier()

    def _select_given(self, t: np.ndarray) -> np.ndarray:
        """Modes of ``condition_on``, refused when they overlap the target ``t``."""
        g = self.select_modes(self._condition_on)
        if np.intersect1d(t, g).size:
            raise ValueError("target and condition_on select common modes.")
        return g

    def get_alm(self) -> np.ndarray:
        """GLS harmonic estimate ``â = N_h V N⁻¹ d``, shape (n_modes, n_sims)."""
        return self._alm_data()[0]

    def get_healpy_alm(self) -> dict[str, np.ndarray]:
        """``â`` as healpy complex ``a_ℓm`` per label (see :func:`real_alm_to_healpy`)."""
        return real_alm_to_healpy(self.get_alm(), self.get_mode_table())

    def get_healpy_N_h(self, complex_pair: bool = False) -> tuple:
        """``N_h`` in healpy's convention.

        By default ``(cov, layout)``: the real covariance of ``[Re a_ℓm, Im a_ℓm]``
        (:func:`real_cov_to_healpy`). With ``complex_pair=True``,
        ``(⟨a a*⟩, ⟨a a⟩, layout)`` (:func:`real_cov_to_healpy_complex`).
        """
        table = self.get_mode_table()
        if complex_pair:
            return real_cov_to_healpy_complex(self.get_N_h(), table)
        return real_cov_to_healpy(self.get_N_h(), table)

    def get_N_h(self) -> np.ndarray:
        """Harmonic noise covariance ``N_h = (V N⁻¹ Vᵀ)⁻¹``."""
        return self._alm_data()[2]

    def _sector(self, name: str) -> tuple:
        """``(modes, data)`` of the ``full``, ``target``, ``given`` or ``joint`` set.

        ``joint`` is ``given`` followed by ``target``.
        """
        cache = self._sector_cache
        if name not in cache:
            if self._target is not None and self._target_idx is None:
                self._target_idx = self.select_modes(self._target)
                if self._condition_on is not None:
                    self._given_idx = self._select_given(self._target_idx)
            if name == "full":
                cache[name] = (np.arange(len(self.get_mode_table())), self._info_data())
            else:
                t, g = self._target_idx, self._given_idx
                modes = {"target": t, "given": g}.get(name)
                if modes is None:
                    modes = np.concatenate([g, t])
                cache[name] = (modes, self._marginal_data(modes))
        return cache[name]

    def _sqrt_lambda(self, Lambda: np.ndarray, modes: np.ndarray) -> csr_matrix:
        """Sparse root of ``Λ`` on ``modes``: it only couples equal ``(ℓ, m)``."""
        key = modes.tobytes()
        if key not in self._mode_groups:
            table = self.get_mode_table()[modes]
            _, lm = np.unique(table[["ell", "m"]], return_inverse=True)
            _, comp = np.unique(table["label"], return_inverse=True)
            groups = np.full((lm.max() + 1, comp.max() + 1), -1)
            groups[lm, comp] = np.arange(len(table))
            i, j = np.broadcast_arrays(groups[:, :, None], groups[:, None, :])
            self._mode_groups[key] = (i, j, (i >= 0) & (j >= 0))
        i, j, kept = self._mode_groups[key]
        w, U = np.linalg.eigh(np.where(kept, Lambda[modes[i], modes[j]], 0.0))
        if w.min() < -1e-12 * w.max():
            # Same wording as a failed Cholesky: compute() marks the point invalid.
            raise np.linalg.LinAlgError("dpotrf failed: Λ is not positive definite")
        root = (U * np.sqrt(w.clip(0.0))[:, None, :]) @ U.transpose(0, 2, 1)
        return csr_matrix((root[kept], (i[kept], j[kept])), shape=(len(modes),) * 2)

    def _compute_likelihood_point(self, param_point: tuple) -> tuple:
        """``χ²`` and ``ln L``: on the pixel scale, or of the ``target`` modes."""
        C_ell = self._point_c_ell(param_point)
        if getattr(self, "_alm_file", None) is not None:
            self._root_data()  # the file's layout defines the Λ builder
            Lambda = self._lambda_builder()._build_lambda_matrix(C_ell)
        else:
            Lambda = self.basis_manager._build_lambda_matrix(C_ell)
        if self._condition_on is not None:
            chi2, logdet = self._conditional_point(Lambda)
        else:
            name = "full" if self._target is None else "target"
            chi2, logdet = self._sector_point(Lambda, *self._sector(name))
        return chi2, -0.5 * (chi2 + logdet)

    def _sector_point(self, Lambda, modes, data) -> tuple:
        """``χ²`` and log determinant from ``M`` and ``b``: no ``M⁻¹``, no ``Λ⁻¹``."""
        M, b1, b2, chi2_offset, logdet_offset = data
        R = self._sqrt_lambda(Lambda, modes)
        K = np.asfortranarray(R @ (R @ M).T)
        K[np.diag_indices_from(K)] += 1.0
        K_chol = cholesky_factor(K, overwrite_a=True)
        y1, y2 = R @ b1, R @ b2
        chi2 = chi2_offset - np.einsum("in,in->n", y1, cholesky_solve(K_chol, y2))
        return chi2, logdet_offset + 2.0 * float(np.sum(np.log(np.diag(K_chol[0]))))

    def _conditional_point(self, Lambda) -> tuple:
        """``χ²`` and log determinant of ``target`` given ``condition_on``.

        The joint minus the marginal of ``condition_on``. When ``Λ`` does not
        couple the two sets, everything but ``Λ_tt`` depends on ``Λ_gg`` only: it
        is folded into ``target``'s data once and reused while the grid leaves
        ``Λ_gg`` unchanged.
        """
        joint, joint_data = self._sector("joint")
        given, given_data = self._sector("given")
        t = self._target_idx
        L_gg = Lambda[np.ix_(given, given)]
        coupled = bool(Lambda[np.ix_(t, given)].any())
        cache = self._cond_cache
        if cache is None or not np.array_equal(L_gg, cache[0]):
            cache = self._cond_cache = (
                L_gg,
                self._sector_point(Lambda, given, given_data),
                None if coupled else self._fold_given(Lambda, given, joint_data),
            )
        _, (chi2_g, logdet_g), folded = cache
        if coupled or folded is None:
            chi2, logdet = self._sector_point(Lambda, joint, joint_data)
        else:
            chi2, logdet = self._sector_point(Lambda, t, folded)
        return chi2 - chi2_g, logdet - logdet_g

    def _fold_given(self, Lambda, given, joint_data) -> tuple:
        """The joint data as data on ``target`` alone, at fixed ``Λ_gg``."""
        M, b1, b2, chi2, logdet = joint_data
        q = len(given)
        R = self._sqrt_lambda(Lambda, given)
        K_chol = cholesky_factor(np.eye(q) + R @ (R @ M[:q, :q]).T)
        RM = R @ M[:q, q:]
        y1, y2 = R @ b1[:q], R @ b2[:q]
        x2 = cholesky_solve(K_chol, y2)
        X = cholesky_solve(K_chol, RM)
        return (
            M[q:, q:] - RM.T @ X,
            b1[q:] - X.T @ y1,
            b2[q:] - X.T @ y2,
            chi2 - np.einsum("in,in->n", y1, x2),
            logdet + 2.0 * float(np.sum(np.log(np.diag(K_chol[0])))),
        )
