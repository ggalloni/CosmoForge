"""Full-sky check: the noncentral chi^2 is the pixel likelihood with foreground phases
marginalised.

Per ell, harmonic coordinates x_lm = a_lm / b_l ~ N(f_lm, sigma^2 I_n), n = 2l+1,
sigma^2 = A C_l + N_l. Marginalising the direction of f (power |f|^2 = n F_l kept)
uniformly on the sphere gives, with t = cos(x, f) of density ~ (1 - t^2)^((n-3)/2),

    L_l(A) ~ sigma^-n exp(-(|x|^2 + |f|^2) / 2 sigma^2)
             x Int_-1^1 exp(|x||f| t / sigma^2) (1 - t^2)^((n-3)/2) dt

which is the noncentral chi^2 density of Q = |x|^2 / sigma^2, lambda = |f|^2 / sigma^2.
Here the integral is done by Gauss-Jacobi quadrature, independently of the Bessel
closed form, and compared with scipy's ncx2 and with the exact pixel likelihood
that knows the foreground map.

Run: uv run python src/cosmoforge.picslike/scripts/noncentral_chi2_check.py OUT.png
"""

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
from noncentral_hl_study import (
    A_GRID,
    build,
    hl_loglike,
    pixel_loglike,
    qml_setup,
    simulate,
)
from scipy.special import roots_jacobi
from scipy.stats import chi2, ncx2

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
A = np.linspace(0.05, 3.0, 600)


def phase_marginalised(x2, f2, C, N, n):
    """log L(A) for one ell by quadrature over the angle between x and f."""
    a = (n - 3) / 2
    t, w = roots_jacobi(400, a, a)
    s2 = A * C + N
    kappa = np.sqrt(x2 * f2) / s2  # (G,)
    # pull exp(kappa) out of the integral so large kappa does not overflow
    integral = np.log(np.exp(kappa[:, None] * (t[None, :] - 1)) @ w) + kappa
    return -0.5 * n * np.log(s2) - (x2 + f2) / (2 * s2) + integral


def average_figure(out, d, tot, m, q, C, N, F, nn, nav, fg):
    """<-2 ln L(A)> over sims: an exact likelihood is minimised at the true A = 1."""
    Ag = np.linspace(0.01, 6.0, 600)  # wide, so per-sim MLEs are not clipped
    tot, d = tot[:nav], d[:, :nav]
    s2 = Ag[:, None] * C[None, :] + N[None, :]
    curves = {}
    curves["noncentral χ² (fixed foreground)"] = (
        ncx2.logpdf(nn * tot[:, None, :] / s2, nn, nn * F / s2) - np.log(s2)
    ).sum(-1)
    r = s2 + F
    curves["central χ² with C+F (Gaussian foreground)"] = (
        chi2.logpdf(nn * tot[:, None, :] / r, nn) - np.log(r)
    ).sum(-1)
    cov = q["cov_g"] + q["cov_cross"]
    curves["HL, fixed-foreground covariance (option a)"] = hl_loglike(
        tot, Ag[:, None] * C + F + N, C + F + N, cov
    )
    lp = pixel_loglike(d - m["f"][:, None], m["S"], np.diag(m["Nd"]))
    curves["pixel, foreground map known"] = np.array(
        [np.interp(Ag, A_GRID, x) for x in lp]
    )
    colors = [BLUE, ORANGE, "#00b894", GRAY]
    styles = ["-", "-", "-", "--"]

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    print(
        f"\n{'method':44s} {'argmin<-2lnL>':>13s} {'med MLE':>7s} "
        f"{'width <dchi2>=1':>15s} {'MLE scatter':>11s} {'failed':>6s}"
    )
    for (name, ll), c, ls in zip(curves.items(), colors, styles):
        ok = np.isfinite(ll).all(axis=1)
        chi = -2 * ll[ok].mean(0)
        chi -= chi.min()
        mle = Ag[np.argmax(ll[ok], axis=1)]
        # Exact likelihood: curvature of <-2 ln L> predicts the MLE scatter.
        inside = Ag[chi <= 1]
        width = (inside.max() - inside.min()) / 2
        scatter = (np.quantile(mle, 0.84) - np.quantile(mle, 0.16)) / 2
        print(
            f"{name:44s} {Ag[np.argmin(chi)]:13.3f} {np.median(mle):7.3f} "
            f"{width:15.3f} {scatter:11.3f} {(~ok).sum():6d}"
        )
        ax[0].plot(Ag, chi, color=c, ls=ls, lw=2, label=name)
        ax[1].plot(Ag, np.exp(-0.5 * chi), color=c, ls=ls, lw=2)
        ax[0].plot(
            Ag[np.argmin(chi)],
            0,
            "o",
            ms=8,
            color=c,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        ax[2].hist(
            mle,
            bins=np.linspace(0.0, 2.5, 51),
            histtype="step",
            lw=2,
            color=c,
            ls=ls,
            density=True,
        )
    for a in ax:
        a.set_xlim(0.0, 2.5)
        a.axvline(1.0, color=INK2, lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("CMB amplitude A  (true value 1)")
    ax[0].set_ylim(0, 25)
    ax[0].set_ylabel("⟨−2 ln L(A)⟩ − min")
    ax[0].set_title(f"Average over {nav} simulations (dots: minimum)", fontsize=11)
    ax[2].set_yticks([])
    ax[2].spines["left"].set_visible(False)
    ax[2].set_title("Per-simulation maximum-likelihood A", fontsize=11)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("exp(−½ ⟨Δχ²⟩)")
    ax[1].set_title("Averaged likelihood shape", fontsize=11)
    ax[0].legend(
        frameon=False,
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(1.7, -0.16),
        ncol=2,
    )
    fig.suptitle(
        f"Full sky, foreground/CMB = {fg:g}: which likelihoods are centred on the truth",
        fontsize=13,
        color=INK,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.27, wspace=0.18)
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fg-ratio", type=float, default=10.0)
    ap.add_argument("--nsims", type=int, default=4000)
    ap.add_argument("--average-out", help="also plot <-2 ln L> over --nav sims here")
    ap.add_argument("--nav", type=int, default=2000)
    args = ap.parse_args()
    cfg = argparse.Namespace(fg_ratio=args.fg_ratio, seed=1234, gal_cut=0.0)

    m = build(cfg)
    q = qml_setup(m)
    ells, C, N, F = m["ells"], m["cl"][m["ells"]], q["N_b"], q["F_b"]
    nn = 2 * ells + 1
    s, n = simulate(m, args.nsims, 1234)
    d = s + n + m["f"][:, None]
    tot = q["y"](d) @ q["Finv"].T  # = C_hat + N_l (noise bias kept)

    plt.rc("axes", edgecolor=INK2, labelcolor=INK, titlecolor=INK, linewidth=0.8)
    plt.rc("xtick", color=INK2)
    plt.rc("ytick", color=INK2)
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.5))

    # Top: distribution of Q = n (C_hat + N) / (C + N) from pixel-space sims.
    for k, ell in enumerate([2, 6, 12]):
        i = ell - ells[0]
        Q = nn[i] * tot[:, i] / (C[i] + N[i])
        lam = nn[i] * F[i] / (C[i] + N[i])
        grid = np.linspace(max(Q.min(), 1e-3), np.quantile(Q, 0.999), 400)
        a = ax[0, k]
        a.hist(
            Q,
            bins=60,
            density=True,
            color=GRAY,
            alpha=0.45,
            edgecolor="white",
            linewidth=0.5,
            label="simulated (pixel space + QML)",
        )
        a.plot(
            grid,
            ncx2.pdf(grid, nn[i], lam),
            color=BLUE,
            lw=2,
            label="noncentral χ²  (fixed foreground)",
        )
        r = (C[i] + F[i] + N[i]) / (C[i] + N[i])
        a.plot(
            grid,
            chi2.pdf(grid / r, nn[i]) / r,
            color=ORANGE,
            lw=2,
            label="central χ² with C+F  (Gaussian foreground)",
        )
        a.set_title(f"ℓ = {ell}   (n = {nn[i]}, F/C = {F[i] / C[i]:.1f})", fontsize=11)
        a.set_xlabel("Q = n (Ĉ + N) / (C + N)")
        a.set_yticks([])
        a.spines[["top", "right", "left"]].set_visible(False)
    ax[0, 1].legend(
        frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3
    )

    # Bottom: likelihood of A for three sims.
    lp = pixel_loglike(d[:, :3] - m["f"][:, None], m["S"], np.diag(m["Nd"]))

    worst = 0.0
    for k in range(3):
        quad = sum(
            phase_marginalised(nn[i] * tot[k, i], nn[i] * F[i], C[i], N[i], nn[i])
            for i in range(len(ells))
        )
        s2 = A[:, None] * C[None, :] + N[None, :]
        closed = (ncx2.logpdf(nn * tot[k] / s2, nn, nn * F / s2) - np.log(s2)).sum(1)
        quad, closed = quad - quad.max(), closed - closed.max()
        worst = max(worst, np.abs(quad - closed)[closed > -30].max())
        pix = np.interp(A, A_GRID, lp[k] - lp[k].max())
        a = ax[1, k]
        a.plot(
            A, np.exp(pix), color=GRAY, lw=2, ls="--", label="pixel, foreground map known"
        )
        a.plot(A, np.exp(closed), color=BLUE, lw=2, label="noncentral χ² (closed form)")
        a.plot(
            A[::20],
            np.exp(quad[::20]),
            "o",
            ms=6,
            color=ORANGE,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label="pixel Gaussian, phases marginalised (quadrature)",
        )
        a.axvline(1.0, color=INK2, lw=0.8)
        a.set_title(f"simulation {k + 1}", fontsize=11)
        a.set_xlabel("CMB amplitude A  (true value 1)")
        a.set_ylabel("L(A) / L_max" if k == 0 else "")
        a.spines[["top", "right"]].set_visible(False)
    ax[1, 1].legend(
        frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3
    )

    fig.suptitle(
        f"Full sky, foreground/CMB = {args.fg_ratio:g}: noncentral χ² = pixel "
        "likelihood with foreground phases marginalised",
        fontsize=13,
        color=INK,
    )
    fig.subplots_adjust(
        left=0.05, right=0.98, top=0.9, bottom=0.14, hspace=0.6, wspace=0.18
    )
    fig.savefig(args.out, dpi=200)
    print(f"max |log L_quadrature - log L_ncx2| where log L > -30: {worst:.2e}")
    assert worst < 1e-6, worst
    if args.average_out:
        average_figure(
            args.average_out, d, tot, m, q, C, N, F, nn, args.nav, args.fg_ratio
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
