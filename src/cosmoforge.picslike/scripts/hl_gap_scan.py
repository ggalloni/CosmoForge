"""Gap between bandpower and pixel likelihoods as a function of foreground / CMB.

Reuses the toy of noncentral_hl_study.py. The benchmark is always the pixel
likelihood with the true foreground map subtracted (pixel_f). The other methods use
a foreground *model* map f_m = f + eps * r, with r an independent realisation of the
same foreground process scaled to the rms of f (--mismatch eps; 0 = perfect model):
  pixel_m    pixel likelihood on d - f_m
  pixel_tl_m pixel likelihood with one free amplitude per ell for the f_m templates
  hl_clean   HL on the spectra of d - f_m (map-level subtraction)
  hl_fixed   HL on total spectra, F and the fixed-foreground covariance from f_m
  cum_ncx2   cumulant-matched noncentral chi^2 + copula on total spectra, from f_m
For each it reports the median and the 16-84 scatter of the per-simulation
maximum-likelihood A (true value 1), and the rms error combining the two.

Run: uv run python src/cosmoforge.picslike/scripts/hl_gap_scan.py --plot gap.png
"""

import argparse
from types import SimpleNamespace

import numpy as np
from noncentral_hl_study import (
    A_GRID,
    LMIN,
    build,
    cumulant_loglike,
    foreground_map,
    hl_loglike,
    pixel_loglike,
    qml_setup,
    simulate,
)

RATIOS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
METHODS = {
    "pixel_f": ("pixel, true foreground map (benchmark)", "#8a8a8a", "--"),
    "pixel_m": ("pixel, model map subtracted", "#e84393", "-"),
    "pixel_tl_m": ("pixel, model templates, amplitude per ℓ free", "#f4a100", "-"),
    "hl_clean": ("HL on spectra of model-subtracted maps", "#9b59b6", "-"),
    "hl_fixed": ("HL on total spectra, model foreground", "#00b894", "-"),
    "cum_ncx2": ("cumulant-matched noncentral χ², model foreground", "#257de0", "-"),
}


def mle_stats(x):
    """Median, half 16-84 width, and rms error sqrt(bias^2 + width^2) of the MLEs."""
    ok = np.isfinite(x).all(axis=1)
    mle = A_GRID[np.argmax(x[ok], axis=1)]
    med = np.median(mle)
    sig = (np.quantile(mle, 0.84) - np.quantile(mle, 0.16)) / 2
    return med, sig, np.hypot(med - 1, sig)


def run(ratio, nsims, seed, gal_cut, eps):
    m = build(SimpleNamespace(fg_ratio=ratio, seed=seed, gal_cut=gal_cut))
    # Model map: true map plus eps x an independent foreground realisation, same rms.
    r_full, r_ell, _ = foreground_map(m["cl"], m["beam"], ratio, seed + 101)
    k = eps * m["f"].std() / r_full[m["obs"]].std()
    mm = dict(m, f=m["f"] + k * r_full[m["obs"]], f_ell=m["f_ell"] + k * r_ell[m["obs"]])
    q, qm = qml_setup(m), qml_setup(mm)
    C_ell, N_b, F_m = m["cl"][m["ells"]], q["N_b"], qm["F_b"]
    s, n = simulate(m, nsims, seed)
    d = s + n + m["f"][:, None]
    AC = A_GRID[:, None] * C_ell[None, :]
    Nmat = np.diag(m["Nd"])
    tot = q["y"](d) @ q["Finv"].T
    tot_clean = q["y"](d - mm["f"][:, None]) @ q["Finv"].T
    cov_m = qm["cov_g"] + qm["cov_cross"]
    ll = {
        "pixel_f": pixel_loglike(d - m["f"][:, None], m["S"], Nmat),
        "pixel_m": pixel_loglike(d - mm["f"][:, None], m["S"], Nmat),
        "pixel_tl_m": pixel_loglike(d, m["S"], Nmat, mm["f_ell"]),
        "hl_clean": hl_loglike(tot_clean, AC + N_b, C_ell + N_b, q["cov_g"]),
        "hl_fixed": hl_loglike(tot, AC + F_m + N_b, C_ell + F_m + N_b, cov_m),
        "cum_ncx2": cumulant_loglike(mm, qm, d)[1],
    }
    resid = (qml_setup(dict(m, f=m["f"] - mm["f"]))["F_b"] / C_ell)[: 6 - LMIN].mean()
    return {k: mle_stats(v) for k, v in ll.items()}, resid


def plot(res, out, title):
    import matplotlib.pyplot as plt

    ink, ink2 = "#191919", "#666666"
    plt.rc("axes", edgecolor=ink2, labelcolor=ink, titlecolor=ink, linewidth=0.8)
    plt.rc("xtick", color=ink2)
    plt.rc("ytick", color=ink2)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    ref = np.array([r["pixel_f"][1] for r in res])
    for key, (label, c, ls) in METHODS.items():
        st = np.array([r[key] for r in res])  # (ratios, 3)
        kw = dict(color=c, ls=ls, lw=2, marker="o", ms=5)
        ax[0].plot(RATIOS, st[:, 0], label=label, **kw)
        ax[1].plot(RATIOS, st[:, 1] / ref, **kw)
        ax[2].plot(RATIOS, st[:, 2] / ref, **kw)
    ax[0].axhline(1.0, color=ink2, lw=0.8)
    for a in ax[1:]:
        a.axhspan(1.2, 1.3, color="#f4c430", alpha=0.25, lw=0)
        a.set_yscale("log")
        a.set_yticks([1, 1.5, 2, 3, 5, 10], ["1", "1.5", "2", "3", "5", "10"])
        a.minorticks_off()
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("foreground / CMB power (ℓ = 2–5, full sky)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("median best-fit A  (true value 1)")
    ax[0].set_title("Bias", fontsize=11)
    ax[1].set_ylabel("σ(A) / σ(A) benchmark")
    ax[1].set_title("Scatter of the best fit", fontsize=11)
    ax[2].set_ylabel("√(bias² + σ²) / σ(A) benchmark")
    ax[2].set_title("Total error (yellow band: 20–30%)", fontsize=11)
    ax[0].legend(
        frameon=False,
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(1.75, -0.16),
        ncol=3,
    )
    fig.suptitle(title, fontsize=13, color=ink)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.28, wspace=0.22)
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nsims", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gal-cut", type=float, default=20.0, help="deg; 0 = full sky")
    ap.add_argument(
        "--mismatch", type=float, default=0.1, help="rms(f_m - f) / rms(f); 0 = exact"
    )
    ap.add_argument("--plot")
    args = ap.parse_args()
    res = []
    print("median best-fit A / scatter per method; resid = residual power / CMB")
    print(f"{'fg/CMB':>7s} {'resid':>7s} " + " ".join(f"{k:>15s}" for k in METHODS))
    for r in RATIOS:
        st, resid = run(r, args.nsims, args.seed, args.gal_cut, args.mismatch)
        res.append(st)
        cells = " ".join(f"{st[k][0]:7.3f}/{st[k][1]:.3f}" for k in METHODS)
        print(f"{r:7.2f} {resid:7.3f} {cells}", flush=True)
    # The benchmark subtracts the true map, so it cannot depend on the foreground.
    assert np.ptp([x["pixel_f"] for x in res], axis=0).max() < 1e-9
    if args.mismatch == 0:
        assert np.allclose([x["pixel_m"] for x in res], [x["pixel_f"] for x in res])
    if args.plot:
        sky = "full sky" if args.gal_cut == 0 else f"cut sky (|b| > {args.gal_cut:g}°)"
        plot(
            res,
            args.plot,
            f"{sky}, foreground model error {args.mismatch:.0%} rms, "
            f"{args.nsims} simulations per point",
        )


if __name__ == "__main__":
    main()
