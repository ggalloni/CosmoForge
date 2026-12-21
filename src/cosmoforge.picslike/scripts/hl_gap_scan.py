"""Gap between bandpower and pixel likelihoods as a function of foreground / CMB.

Reuses the toy of noncentral_hl_study.py. For each foreground ratio it measures the
scatter of the per-simulation maximum-likelihood A (true value 1) for:
  pixel_f    pixel likelihood on d - f (foreground map known and subtracted)
  hl_clean   HL on the spectra of d - f: map-level subtraction, no cross term
  hl_fixed   HL on total spectra, foreground power F in the model, covariance with
             the foreground map held fixed (the empirical-covariance HL)
  cum_ncx2   cumulant-matched noncentral chi^2 + copula on total spectra
The per-bin variance of spectrum-level methods carries 4 (C+N) F / nu from the
CMB x foreground cross term; map-level subtraction removes it.

Run: uv run python src/cosmoforge.picslike/scripts/hl_gap_scan.py --plot gap.png
"""

import argparse
from types import SimpleNamespace

import numpy as np
from noncentral_hl_study import (
    A_GRID,
    build,
    cumulant_loglike,
    hl_loglike,
    pixel_loglike,
    qml_setup,
    simulate,
)

RATIOS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
METHODS = {
    "pixel_f": ("pixel, foreground map subtracted", "#8a8a8a", "--"),
    "hl_clean": ("HL on spectra of foreground-subtracted maps", "#9b59b6", "-"),
    "hl_fixed": ("HL on total spectra, fixed-foreground covariance", "#00b894", "-"),
    "cum_ncx2": ("cumulant-matched noncentral χ² on total spectra", "#257de0", "-"),
}


def scatter(x):
    """Half 16-84 width of the per-sim MLE distribution."""
    ok = np.isfinite(x).all(axis=1)
    mle = A_GRID[np.argmax(x[ok], axis=1)]
    return (np.quantile(mle, 0.84) - np.quantile(mle, 0.16)) / 2


def run(ratio, nsims, seed, gal_cut):
    m = build(SimpleNamespace(fg_ratio=ratio, seed=seed, gal_cut=gal_cut))
    q = qml_setup(m)
    C_ell, N_b, F_b = m["cl"][m["ells"]], q["N_b"], q["F_b"]
    s, n = simulate(m, nsims, seed)
    d = s + n + m["f"][:, None]
    clean = d - m["f"][:, None]
    AC = A_GRID[:, None] * C_ell[None, :]
    tot = q["y"](d) @ q["Finv"].T
    tot_clean = q["y"](clean) @ q["Finv"].T
    cov_an = q["cov_g"] + q["cov_cross"]
    ll = {
        "pixel_f": pixel_loglike(clean, m["S"], np.diag(m["Nd"])),
        "hl_clean": hl_loglike(tot_clean, AC + N_b, C_ell + N_b, q["cov_g"]),
        "hl_fixed": hl_loglike(tot, AC + F_b + N_b, C_ell + F_b + N_b, cov_an),
        "cum_ncx2": cumulant_loglike(m, q, d)[1],
    }
    return {k: scatter(v) for k, v in ll.items()}


def plot(res, out, title):
    import matplotlib.pyplot as plt

    ink, ink2 = "#191919", "#666666"
    plt.rc("axes", edgecolor=ink2, labelcolor=ink, titlecolor=ink, linewidth=0.8)
    plt.rc("xtick", color=ink2)
    plt.rc("ytick", color=ink2)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    ref = np.array([r["pixel_f"] for r in res])
    ax[1].axhspan(1.2, 1.3, color="#f4c430", alpha=0.25, lw=0)
    ax[1].text(0.11, 1.25, "20–30%", va="center", color=ink2, fontsize=9)
    for key, (label, c, ls) in METHODS.items():
        y = np.array([r[key] for r in res])
        ax[0].plot(RATIOS, y, color=c, ls=ls, lw=2, marker="o", ms=5, label=label)
        ax[1].plot(RATIOS, y / ref, color=c, ls=ls, lw=2, marker="o", ms=5)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("foreground / CMB power (ℓ = 2–5, full sky)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylim(0, None)
    ax[0].set_ylabel("σ(A): scatter of per-simulation best fit")
    ax[0].set_title("Error on the CMB amplitude", fontsize=11)
    ax[1].set_ylim(0.9, None)
    ax[1].set_ylabel("σ(A) / σ(A) pixel")
    ax[1].set_title("Relative to the pixel likelihood", fontsize=11)
    ax[0].legend(
        frameon=False,
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(1.1, -0.16),
        ncol=2,
    )
    fig.suptitle(title, fontsize=13, color=ink)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.28, wspace=0.22)
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nsims", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gal-cut", type=float, default=20.0, help="deg; 0 = full sky")
    ap.add_argument("--plot")
    args = ap.parse_args()
    res = []
    print(f"{'fg/CMB':>7s} " + " ".join(f"{k:>9s}" for k in METHODS))
    for r in RATIOS:
        res.append(run(r, args.nsims, args.seed, args.gal_cut))
        print(f"{r:7.2f} " + " ".join(f"{res[-1][k]:9.3f}" for k in METHODS), flush=True)
    # Map-level subtraction makes pixel_f and hl_clean blind to the foreground.
    for k in ("pixel_f", "hl_clean"):
        v = [x[k] for x in res]
        assert np.ptp(v) < 1e-9, (k, v)
    if args.plot:
        sky = "full sky" if args.gal_cut == 0 else f"cut sky (|b| > {args.gal_cut:g}°)"
        plot(res, args.plot, f"{sky}, {args.nsims} simulations per point")


if __name__ == "__main__":
    main()
