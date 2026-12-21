"""
Conversions between the harmonic basis's real alm and healpy's complex a_ℓm.

The rows of ``V`` (see :func:`~cosmocore.basis.harmonic_operator`) are real
harmonic coefficients: one row for ``m = 0`` and a cosine and a sine row per
``|m|``. A mode table (structured array with ``label``, ``spin``, ``ell`` and
``m``; ``m < 0`` marks the sine row of ``|m|``) names each row. Against healpy:

    a_ℓ0 = s · r_ℓ0,      a_ℓm = s · (r_ℓm^cos − i r_ℓm^sin) / √2   (m > 0)

with ``s = +1`` for a spin-0 field and ``s = −1`` for E and B: the basis's E
and B are minus healpy's (hence ``−C_ℓ^TE`` in its ``Λ``). No ``(−1)^m``.

Two covariance forms are offered for the healpy side. The real form is the
covariance of ``[Re a_ℓm, Im a_ℓm]`` (no ``Im a_ℓ0``, which is zero): lossless,
a signed and scaled permutation of the real-basis matrix. The complex form is
the pair ``⟨a a*⟩``, ``⟨a a⟩``; both are needed unless the noise is isotropic.
"""

from __future__ import annotations

import healpy as hp
import numpy as np

from .harmonic_basis import ell_mode_index

_SQRT2 = np.sqrt(2.0)


def mode_table(labels, spins, lmins, lmax: int) -> np.ndarray:
    """Name every row of a multi-field ``V``: ``label``, ``spin``, ``ell``, ``m``.

    ``labels[i]`` are field ``i``'s labels (one for spin 0, ``[E, B]`` for spin
    2), ``lmins[i]`` its lowest multipole; all fields share ``lmax``. Rows
    follow :func:`ell_mode_index` within each field and the ``[E | B]`` halves
    of a spin-2 block. ``m < 0`` marks the sine row of ``|m|``.
    """
    flat = [lab for field in labels for lab in field]
    if len(set(flat)) != len(flat):
        raise ValueError(f"Field labels must be unique; got {flat}.")
    width = max(len(lab) for lab in flat)
    dtype = [("label", f"U{width}"), ("spin", int), ("ell", int), ("m", int)]
    blocks = []
    for field, spin, lmin in zip(labels, spins, lmins):
        n_base = (lmax + 1) ** 2 - lmin**2
        for label in field:
            block = np.zeros(n_base, dtype=dtype)
            for ell, rows in ell_mode_index(lmin, lmax).items():
                ms = [0] + [s * m for m in range(1, ell + 1) for s in (1, -1)]
                block[np.asarray(rows)] = [(label, spin, ell, m) for m in ms]
            blocks.append(block)
    return np.concatenate(blocks)


def _layout(table: np.ndarray) -> dict:
    """Map each table row to its healpy coefficient and to the real-form row.

    Complex coefficients are ordered per label (first-appearance order) and
    then by ``hp.Alm`` index. The real form puts every ``Re`` part first, in
    that order, then the ``Im`` parts of ``m > 0``.
    """
    labels = list(dict.fromkeys(table["label"].tolist()))
    lab = np.array([labels.index(x) for x in table["label"]])
    ell, m = table["ell"], np.abs(table["m"])
    lmax = {k: int(ell[lab == k].max()) for k in range(len(labels))}
    hp_idx = np.array(
        [mm * (2 * lmax[k] + 1 - mm) // 2 + e for k, e, mm in zip(lab, ell, m)]
    )

    keys = sorted({(k, h, e, mm) for k, h, e, mm in zip(lab, hp_idx, ell, m)})
    coeff_of = {key[:2]: c for c, key in enumerate(keys)}
    coeff = np.array([coeff_of[k, h] for k, h in zip(lab, hp_idx)])
    is_im = table["m"] < 0
    n_re = len(keys)
    real_row = np.where(is_im, n_re + coeff, coeff)
    # the Im rows are numbered by coefficient; compact them to follow the Re block
    order = np.argsort(real_row, kind="stable")
    real_row[order] = np.arange(len(table))

    s = np.where(table["spin"] == 2, -1.0, 1.0)
    weight = np.where(table["m"] == 0, s, np.where(is_im, -s, s) / _SQRT2)

    complex_layout = np.array(
        [(labels[k], e, mm) for k, _, e, mm in keys],
        dtype=[("label", table.dtype["label"]), ("ell", int), ("m", int)],
    )
    real_layout = np.empty(
        len(table), dtype=[*complex_layout.dtype.descr, ("part", "U2")]
    )
    real_layout[real_row] = [
        (labels[k], e, mm, "im" if im else "re")
        for k, e, mm, im in zip(lab, ell, m, is_im)
    ]
    return {
        "labels": labels,
        "lmax": lmax,
        "hp_idx": hp_idx,
        "label_idx": lab,
        "coeff": coeff,
        "is_im": is_im,
        "real_row": real_row,
        "weight": weight,
        "complex_layout": complex_layout,
        "real_layout": real_layout,
    }


def real_alm_to_healpy(alm: np.ndarray, table: np.ndarray) -> dict[str, np.ndarray]:
    """Real-basis ``alm`` (rows as ``table``) to healpy ``a_ℓm`` per label.

    ``alm`` has shape ``(n_modes,)`` or ``(n_modes, n_sims)``. Each value is a
    complex array of shape ``(hp.Alm.getsize(lmax),)`` or
    ``(n_sims, hp.Alm.getsize(lmax))``, ready for ``hp.alm2map``; multipoles
    the basis does not keep are zero.
    """
    lay = _layout(table)
    alm = np.asarray(alm)
    out = {}
    for k, label in enumerate(lay["labels"]):
        lmax = lay["lmax"][k]
        a = np.zeros(alm.shape[1:] + ((lmax + 1) * (lmax + 2) // 2,), dtype=complex)
        rows = np.flatnonzero(lay["label_idx"] == k)
        for i in rows:
            value = lay["weight"][i] * alm[i]
            if lay["is_im"][i]:
                a[..., lay["hp_idx"][i]] += 1j * value
            else:
                a[..., lay["hp_idx"][i]] += value
        out[label] = a
    return out


def healpy_to_real_alm(alms: dict[str, np.ndarray], table: np.ndarray) -> np.ndarray:
    """Inverse of :func:`real_alm_to_healpy`: healpy ``a_ℓm`` per label to real rows.

    Each array's ``lmax`` is read from its length, so it may exceed the
    table's; coefficients the table does not list are ignored.
    """
    lay = _layout(table)
    first = np.asarray(next(iter(alms.values())))
    out = np.empty((len(table),) + first.shape[:-1])
    for k, label in enumerate(lay["labels"]):
        a = np.asarray(alms[label])
        lmax = hp.Alm.getlmax(a.shape[-1])
        if lmax < lay["lmax"][k]:
            raise ValueError(
                f"{label} a_lm stop at lmax={lmax}; the table needs {lay['lmax'][k]}."
            )
        rows = np.flatnonzero(lay["label_idx"] == k)
        ell, m = table["ell"][rows], np.abs(table["m"][rows])
        values = a[..., hp.Alm.getidx(lmax, ell, m)]
        values = np.where(lay["is_im"][rows], values.imag, values.real)
        out[rows] = np.moveaxis(values, -1, 0) / lay["weight"][rows].reshape(
            -1, *[1] * (out.ndim - 1)
        )
    return out


def real_cov_to_healpy(
    cov: np.ndarray, table: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Covariance of real-basis rows to that of ``[Re a_ℓm, Im a_ℓm]``.

    Returns ``(cov_h, layout)``; ``layout`` names each row of ``cov_h`` by
    ``label``, ``ell``, ``m`` and ``part`` (``"re"`` or ``"im"``).
    """
    lay = _layout(table)
    w, r = lay["weight"], lay["real_row"]
    cov_h = np.empty_like(cov, dtype=float)
    cov_h[np.ix_(r, r)] = w[:, None] * cov * w[None, :]
    return cov_h, lay["real_layout"]


def healpy_cov_to_real(cov_h: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Inverse of :func:`real_cov_to_healpy`."""
    lay = _layout(table)
    w, r = lay["weight"], lay["real_row"]
    return cov_h[np.ix_(r, r)] / (w[:, None] * w[None, :])


def _complex_positions(lay: dict) -> tuple[np.ndarray, int]:
    """Row of each table row in ``[Re a | Im a]`` over all coefficients (``2 n_c``)."""
    n_c = len(lay["complex_layout"])
    return lay["coeff"] + n_c * lay["is_im"], n_c


def real_cov_to_healpy_complex(
    cov: np.ndarray, table: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Covariance of real-basis rows to the complex pair ``⟨a a*⟩``, ``⟨a a⟩``.

    Returns ``(C, P, layout)`` over the healpy coefficients named by
    ``layout`` (``label``, ``ell``, ``m ≥ 0``). ``P`` vanishes only for
    isotropic noise; with a mask both are needed.
    """
    lay = _layout(table)
    p, n = _complex_positions(lay)
    w = lay["weight"]
    Z = np.zeros((2 * n, 2 * n))
    Z[np.ix_(p, p)] = w[:, None] * cov * w[None, :]
    X, Y, XY, YX = Z[:n, :n], Z[n:, n:], Z[:n, n:], Z[n:, :n]
    # a = x + iy: C = <xx> + <yy> + i(<yx> - <xy>), P = <xx> - <yy> + i(<yx> + <xy>)
    return X + Y + 1j * (YX - XY), X - Y + 1j * (YX + XY), lay["complex_layout"]


def healpy_complex_cov_to_real(
    C: np.ndarray, P: np.ndarray, table: np.ndarray
) -> np.ndarray:
    """Inverse of :func:`real_cov_to_healpy_complex`."""
    lay = _layout(table)
    p, _ = _complex_positions(lay)
    Z = (
        np.block(
            [
                [(C + P).real, (P - C).imag],
                [(C + P).imag, (C - P).real],
            ]
        )
        / 2.0
    )
    w = lay["weight"]
    return Z[np.ix_(p, p)] / (w[:, None] * w[None, :])
