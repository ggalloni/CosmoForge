"""Bandpower likelihoods with a fixed foreground: HL variants vs exact pixel likelihood.

Toy study of the "noncentral HL" proposals. One spin-0 field stands in for a
dust-dominated low-ell spectrum: the statistics are the same (Gaussian CMB+noise
plus a fixed, non-Gaussian, anisotropic foreground map), and a scalar keeps every
piece exact and fast.

    d = s(A) + f + n,   s ~ N(0, A S),  n ~ N(0, N),  f fixed (same in every sim)

One parameter A (amplitude of the CMB spectrum, true value 1); the foreground is
known exactly in every method, so the comparison isolates likelihood *shape*.

Methods (flat prior on A, posterior on a grid). Bandpower methods know only the
foreground bandpowers F_b; they are judged by calibration over sims (PIT/coverage):
  pixel_f     exact pixel likelihood d ~ N(f, A S + N): knows the foreground *map*
  pixel_t1    same, foreground amplitude marginalised (one template, flat prior)
  pixel_tl    same, one free amplitude per ell (per-ell templates, flat prior):
              the closest linear analogue of "foreground power per ell, phases known"
  pixel_gauss d ~ N(0, A S + N + S_fg): foreground as a Gaussian random field,
              the pixel analogue of hl_gauss
  The pixel_t* ladder still knows the foreground phases, which bandpowers do not,
  so it bounds the bandpower methods from above; it is not their exact truth.
  hl_gauss   HL on C_hat vs A C + F, covariance with Gaussian random foregrounds
  hl_fixed   option (a): same HL, covariance with the foreground map held fixed
  hl_sub     option (b): HL on C_hat - F (+ offset), same fixed-foreground covariance
  hl_clean   HL on the spectra of the foreground-subtracted maps d - f: no foreground
             and no CMB x foreground cross term; the bandpower twin of pixel_f
  fsky_ncx2  f_sky-rescaled noncentral chi^2 per ell (p=1 noncentral Wishart)
  fsky_cx2   f_sky-rescaled central chi^2 per ell with C + F (Wishart baseline)
  cum_ncx2   noncentral chi^2 per QML bandpower y_b matched to its exact cut-sky
             cumulants (Liu-Tang-Zhang 2009), bins coupled by a Gaussian copula;
             cum_ncx2_ind is the same with independent bins

Also prints nu_g (CMB+noise) and nu_x (cross term) effective mode counts next to
f_sky (2 ell + 1): a single-nu noncentral Wishart can only be right if they agree.

Run: uv run python src/cosmoforge.picslike/scripts/noncentral_hl_study.py --nsims 1000
"""

import argparse
from pathlib import Path

import healpy as hp
import numpy as np
from scipy.special import eval_legendre
from scipy.stats import chi2, ncx2, norm

NSIDE = 8
LMAX = 2 * NSIDE
LMIN = 2
BEAM_AT_LMAX = 0.1
NOISE_MATCH_ELL = 10  # deconvolved noise N_ell equals C_ell here
A_GRID = np.linspace(0.01, 10.0, 2000)  # wide: flat-prior truncation biases coverage
THEORY_FILE = Path(__file__).resolve().parent / "dls.txt"


def theory_cl():
    raw = np.loadtxt(THEORY_FILE)
    ell = raw[:, 0].astype(int)
    cl = np.zeros(LMAX + 1)
    keep = ell <= LMAX
    cl[ell[keep]] = raw[keep, 1] * 2 * np.pi / (ell[keep] * (ell[keep] + 1))
    return cl  # TT shape used as the "CMB" spectrum


def foreground_map(cl_cmb, beam, ratio, seed):
    """Lognormal field x latitude envelope: non-Gaussian, brightest near the mask edge."""
    rng_state = np.random.get_state()
    np.random.seed(seed)
    ell = np.arange(3 * NSIDE)
    g = hp.synfast(np.where(ell > 0, (ell + 1.0) ** -2.5, 0.0), NSIDE)
    np.random.set_state(rng_state)
    theta, _ = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    envelope = 1.0 / (np.abs(np.cos(theta)) + 0.15)
    raw = envelope * np.exp(1.5 * g / g.std())
    alm = hp.map2alm(raw, lmax=LMAX, iter=10)
    fl = beam.copy()
    fl[:LMIN] = 0.0  # no monopole/dipole: keep the foreground inside the modelled ells
    alm = hp.almxfl(alm, fl)
    # Scale so the full-sky foreground power is `ratio` x CMB over ell 2..5.
    cl_f = hp.alm2cl(alm) / beam**2
    alm *= np.sqrt(ratio * cl_cmb[2:6].sum() / cl_f[2:6].sum())
    f = hp.alm2map(alm, NSIDE, lmax=LMAX)
    # Per-ell components: sum to f exactly (alm2map is linear), used as templates.
    ell_of = hp.Alm.getlm(LMAX)[0]
    f_ell = np.array(
        [
            hp.alm2map(np.where(ell_of == ll, alm, 0), NSIDE, lmax=LMAX)
            for ll in range(LMIN, LMAX + 1)
        ]
    ).T
    return f, f_ell, hp.alm2cl(alm)


def build(args):
    cl = theory_cl()
    ell = np.arange(LMAX + 1)
    sig = np.sqrt(-2 * np.log(BEAM_AT_LMAX) / (LMAX * (LMAX + 1)))
    beam = np.exp(-0.5 * ell * (ell + 1) * sig**2)
    npix = hp.nside2npix(NSIDE)

    theta, _ = hp.pix2ang(NSIDE, np.arange(npix))
    # >= so that --gal-cut 0 keeps the equator ring: full sky
    obs = np.abs(np.pi / 2 - theta) >= np.radians(args.gal_cut)
    fsky = obs.mean()

    vec = np.array(hp.pix2vec(NSIDE, np.where(obs)[0])).T
    cosang = np.clip(vec @ vec.T, -1.0, 1.0)
    ells = np.arange(LMIN, LMAX + 1)
    # P_l: derivative of the pixel covariance w.r.t. C_l (beam absorbed).
    P = np.array(
        [
            (2 * ll + 1) / (4 * np.pi) * beam[ll] ** 2 * eval_legendre(ll, cosang)
            for ll in ells
        ]
    )
    S = np.tensordot(cl[ells], P, axes=1)

    n_white = cl[NOISE_MATCH_ELL] * beam[NOISE_MATCH_ELL] ** 2
    sigma_pix = np.sqrt(n_white * npix / (4 * np.pi))
    Nd = np.full(obs.sum(), sigma_pix**2)

    f_full, f_ell, cl_f_full = foreground_map(cl, beam, args.fg_ratio, args.seed + 1)
    return dict(
        cl=cl,
        beam=beam,
        obs=obs,
        fsky=fsky,
        ells=ells,
        P=P,
        S=S,
        Nd=Nd,
        sigma_pix=sigma_pix,
        f=f_full[obs],
        f_ell=f_ell[obs],
        cl_f_full=cl_f_full,
    )


def qml_setup(m):
    C = m["S"] + np.diag(m["Nd"])
    Ci = np.linalg.inv(C)
    CiP = np.einsum("ij,bjk->bik", Ci, m["P"])  # C^-1 P_b
    fisher = 0.5 * np.einsum("aij,bji->ab", CiP, CiP)
    Finv = np.linalg.inv(fisher)
    bN = 0.5 * np.einsum("bij,ji->b", CiP, Ci * m["Nd"][None, :])  # tr(C^-1 P C^-1 N)/2
    N_b = Finv @ bN

    def y(maps):  # maps: (n_obs, k) -> unnormalised QML y_b, (k, nb)
        z = Ci @ maps
        return 0.5 * np.einsum("ik,bij,jk->kb", z, m["P"], z)

    zf = Ci @ m["f"]
    F_b = Finv @ y(m["f"][:, None])[0]
    w = np.einsum("bij,j->bi", m["P"], zf)
    cov_cross = Finv @ (w @ Ci @ w.T) @ Finv  # 4 f E C E f, deconvolved
    cov_g = Finv

    # Gaussian random foreground with the full-sky foreground spectrum.
    Sfg = np.tensordot(m["cl_f_full"][m["ells"]] / m["beam"][m["ells"]] ** 2, m["P"], 1)
    T = C + Sfg
    A_ = np.einsum("bij,jk->bik", CiP, Ci @ T)
    cov_gauss_fg = Finv @ (0.5 * np.einsum("aij,bji->ab", A_, A_)) @ Finv
    return dict(
        Sfg=Sfg,
        Ci=Ci,
        y=y,
        Finv=Finv,
        N_b=N_b,
        F_b=F_b,
        cov_g=cov_g,
        cov_cross=cov_cross,
        cov_gauss_fg=cov_gauss_fg,
    )


def simulate(m, nsims, seed):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)  # synalm draws from the legacy global generator
    s = np.array(
        [
            hp.alm2map(
                hp.almxfl(hp.synalm(m["cl"], lmax=LMAX), m["beam"]), NSIDE, lmax=LMAX
            )[m["obs"]]
            for _ in range(nsims)
        ]
    ).T
    n = rng.normal(0.0, m["sigma_pix"], s.shape)
    return s, n


def pixel_loglike(d, S, K, T=None):
    """Exact log L(A) for d ~ N(T alpha, A S + K) on A_GRID, shape (nsims, G).

    With templates T, alpha is marginalised with a flat prior: the projected chi^2
    plus the log det(T^t C^-1 T) term, which depends on A and must be kept.
    """
    L = np.linalg.cholesky(K)
    Li = np.linalg.inv(L)
    lam, U = np.linalg.eigh(Li @ S @ Li.T)
    lam = np.clip(lam, 0, None)
    R = U.T @ (Li @ d)  # (n, k): C(A) is diagonal, Alam+1, in this basis
    if T is None:
        D = 1.0 / (A_GRID[None, :] * lam[:, None] + 1.0)  # (n, G)
        return -0.5 * ((R**2).T @ D - np.log(D).sum(0)[None, :])
    tau = U.T @ (Li @ T)  # (n, t)
    out = np.empty((d.shape[1], A_GRID.size))
    for g, a in enumerate(A_GRID):
        dv = 1.0 / (a * lam + 1.0)
        M = tau.T @ (dv[:, None] * tau)
        B = tau.T @ (dv[:, None] * R)
        chi = dv @ R**2 - np.sum(B * np.linalg.solve(M, B), axis=0)
        out[:, g] = -0.5 * (chi - np.log(dv).sum() + np.linalg.slogdet(M)[1])
    return out


def hl_g(x):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sign(x - 1) * np.sqrt(2 * (x - np.log(x) - 1))


def hl_loglike(chat_tot, model_tot, fid_tot, cov):
    """-0.5 X^T M^-1 X with X_b = fid_b g(chat_b/model_b). chat (k,nb), model (G,nb)."""
    x = chat_tot[:, None, :] / model_tot[None, :, :]
    X = fid_tot * hl_g(x)
    Mi = np.linalg.inv(cov)
    ll = -0.5 * np.einsum("kgb,bc,kgc->kg", X, Mi, X)
    return np.where(np.all(x > 0, axis=-1), ll, -np.inf)


def cumulant_loglike(m, q, d):
    """log L(A) from the exact cumulants of y_b = d^T K_b d, d ~ N(f, A S + N).

    K_b = C^-1 P_b C^-1 / 2 is PSD, so y_b >= 0. With c_k = tr((K Sig)^k)
    + k f^T K (Sig K)^(k-1) f, the cumulants are 2^(k-1) (k-1)! c_k; c_1..c_4 fix a
    standardised noncentral chi^2 (Liu, Tang & Zhang 2009), exact when K Sig has one
    eigenvalue (the full-sky case). Returns (independent bins, Gaussian copula).
    """
    K = 0.5 * q["Ci"] @ m["P"] @ q["Ci"]  # (nb, n, n)
    f, nb = m["f"], K.shape[0]
    nodes = np.linspace(0.0, 2.0, 5)  # c_k is a polynomial of degree <= 4 in A
    ck = np.empty((nodes.size, 4, nb))
    for i, a in enumerate(nodes):
        Sig = a * m["S"] + np.diag(m["Nd"])
        for b in range(nb):
            M = K[b] @ Sig
            M2 = M @ M
            v = K[b] @ f
            w = Sig @ v
            Kw = K[b] @ w
            ck[i, :, b] = [
                np.trace(M) + f @ v,
                np.trace(M2) + 2 * (v @ w),
                np.sum(M2 * M.T) + 3 * (w @ Kw),
                np.sum(M2 * M2.T) + 4 * (Kw @ Sig @ Kw),
            ]
    coef = np.polyfit(nodes, ck.reshape(nodes.size, -1), 4)
    c1, c2, c3, c4 = (
        (np.vander(A_GRID, 5) @ coef).reshape(A_GRID.size, 4, nb).transpose(1, 0, 2)
    )
    s1, s2 = c3 / c2**1.5, c4 / c2**2
    nc = s1**2 > s2
    a = np.where(nc, 1 / (s1 - np.sqrt(np.clip(s1**2 - s2, 0, None))), 1 / s1)
    delta = np.where(nc, np.clip(s1 * a**3 - a**2, 0, None), 0.0)
    dof = a**2 - 2 * delta
    sd_q, sd_x = np.sqrt(2 * c2), np.sqrt(2) * a

    y = q["y"](d)  # (k, nb)
    t = (y[:, None, :] - c1) / sd_q * sd_x + dof + delta  # (k, G, nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        lpdf = ncx2.logpdf(t, dof, delta) + np.log(sd_x / sd_q)
        cdf, sf = ncx2.cdf(t, dof, delta), ncx2.sf(t, dof, delta)
    lpdf = np.nan_to_num(lpdf, nan=-np.inf)
    ind = lpdf.sum(-1)

    # Gaussian copula, correlation of y at the fiducial A = 1 (as HL uses M_f).
    fisher = np.linalg.inv(q["Finv"])
    cov_y = fisher + fisher @ q["cov_cross"] @ fisher
    sd = np.sqrt(np.diag(cov_y))
    R = cov_y / np.outer(sd, sd)
    z = np.where(cdf < 0.5, norm.ppf(cdf), -norm.ppf(sf))
    Q = np.linalg.inv(R) - np.eye(nb)
    with np.errstate(invalid="ignore"):
        cop = -0.5 * np.einsum("kgb,bc,kgc->kg", z, Q, z) - 0.5 * np.linalg.slogdet(R)[1]
    return ind, np.where(np.isfinite(ind), ind + np.nan_to_num(cop, nan=-np.inf), -np.inf)


def averaged_dchi2(x):
    """<-2 ln L> - min over sims; per-sim max removed and far tails clipped so extreme
    log-pdf values (~ -1e300 at the grid ends) cannot overflow the mean."""
    ok = np.isfinite(x).all(axis=1)
    chi = -2 * np.maximum(x[ok] - x[ok].max(axis=1, keepdims=True), -1e6).mean(0)
    return ok, chi - chi.min()


def averaged_check(ll):
    """Truth-free test: argmin <-2 ln L> at A = 1, and width at <dchi2> = 1 equal to
    the scatter of per-sim MLEs, for an exact likelihood."""
    print(
        f"\n{'method':12s} {'argmin<-2lnL>':>13s} {'med MLE':>7s} "
        f"{'width<dchi2>=1':>14s} {'MLE scatter':>11s} {'ratio':>6s} {'dropped':>7s}"
    )
    for name, x in ll.items():
        ok, chi = averaged_dchi2(x)
        inside = A_GRID[chi <= 1]
        width = (inside.max() - inside.min()) / 2 if inside.size else np.nan
        mle = A_GRID[np.argmax(x[ok], axis=1)]
        scatter = (np.quantile(mle, 0.84) - np.quantile(mle, 0.16)) / 2
        print(
            f"{name:12s} {A_GRID[np.argmin(chi)]:13.3f} {np.median(mle):7.3f} "
            f"{width:14.3f} {scatter:11.3f} {width / (scatter or np.nan):6.2f} "
            f"{(~ok).sum():7d}"
        )


def plot_averaged(ll, out, title):
    """<dchi2>, exp(-<dchi2>/2) and per-sim MLEs for the main methods."""
    import matplotlib.pyplot as plt

    ink, ink2 = "#191919", "#666666"
    show = {
        "pixel_f": ("pixel, foreground map known", "#8a8a8a", "--"),
        "hl_fixed": ("HL, fixed-foreground covariance (a)", "#00b894", "-"),
        "fsky_ncx2": ("f_sky-rescaled noncentral χ²", "#f47230", "-"),
        "cum_ncx2": ("cumulant-matched noncentral χ² + copula", "#257de0", "-"),
    }
    plt.rc("axes", edgecolor=ink2, labelcolor=ink, titlecolor=ink, linewidth=0.8)
    plt.rc("xtick", color=ink2)
    plt.rc("ytick", color=ink2)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    for key, (label, c, ls) in show.items():
        x = ll[key]
        ok, chi = averaged_dchi2(x)
        ax[0].plot(A_GRID, chi, color=c, ls=ls, lw=2, label=label)
        ax[1].plot(A_GRID, np.exp(-0.5 * chi), color=c, ls=ls, lw=2)
        mle = A_GRID[np.argmax(x[ok], axis=1)]
        ax[2].hist(
            mle,
            bins=np.linspace(0, 2.5, 51),
            histtype="step",
            lw=2,
            color=c,
            ls=ls,
            density=True,
        )
    for a in ax:
        a.set_xlim(0, 2.5)
        a.axvline(1.0, color=ink2, lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("CMB amplitude A  (true value 1)")
    ax[0].set_ylim(0, 25)
    ax[0].set_ylabel("⟨−2 ln L(A)⟩ − min")
    ax[0].set_title(f"Average over {ll['pixel_f'].shape[0]} simulations", fontsize=11)
    ax[1].set_ylim(0, 1.05)
    ax[1].set_ylabel("exp(−½ ⟨Δχ²⟩)")
    ax[1].set_title("Averaged likelihood shape", fontsize=11)
    ax[2].set_yticks([])
    ax[2].spines["left"].set_visible(False)
    ax[2].set_title("Per-simulation maximum-likelihood A", fontsize=11)
    ax[0].legend(
        frameon=False,
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(1.7, -0.16),
        ncol=2,
    )
    fig.suptitle(title, fontsize=13, color=ink)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.27, wspace=0.18)
    fig.savefig(out, dpi=200)


def summarize(loglikes):
    """Posterior mean/std and PIT u = P(A < 1 | data): calibrated iff u ~ Uniform(0,1)."""
    out = {}
    i1 = np.searchsorted(A_GRID, 1.0)
    for name, ll in loglikes.items():
        ok = np.isfinite(ll).any(axis=1)
        with np.errstate(invalid="ignore"):
            p = np.exp(ll - np.max(ll, axis=1, keepdims=True))
        p = np.nan_to_num(p)
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-300)
        mean = p @ A_GRID
        std = np.sqrt(np.maximum(p @ A_GRID**2 - mean**2, 0))
        u = p[:, :i1].sum(axis=1)
        out[name] = dict(mean=mean, std=std, u=u, ok=ok)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nsims", type=int, default=1000)
    ap.add_argument(
        "--fg-ratio",
        type=float,
        default=10.0,
        help="full-sky foreground / CMB power over ell 2-5",
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gal-cut", type=float, default=20.0, help="deg; 0 = full sky")
    ap.add_argument("--plot", help="write the averaged-likelihood figure here")
    args = ap.parse_args()

    m = build(args)
    q = qml_setup(m)
    ells = m["ells"]
    C_ell, N_b, F_b = m["cl"][ells], q["N_b"], q["F_b"]
    print(
        f"nside={NSIDE} lmax={LMAX} fsky={m['fsky']:.3f} n_obs={m['obs'].sum()} "
        f"fg_ratio={args.fg_ratio}"
    )

    # --- effective mode counts -------------------------------------------------
    G = C_ell + N_b
    nu_g = 2 * G**2 / np.diag(q["cov_g"])
    nu_x = 4 * G * F_b / np.diag(q["cov_cross"])
    print("\n ell   F/C     nu_fsky   nu_g    nu_x   nu_x/nu_g")
    for i, ell in enumerate(ells):
        print(
            f"{ell:4d} {F_b[i] / C_ell[i]:7.2f} {m['fsky'] * (2 * ell + 1):8.2f} "
            f"{nu_g[i]:7.2f} {nu_x[i]:7.2f} {nu_x[i] / nu_g[i]:8.2f}"
        )

    # --- sims --------------------------------------------------------------------
    s, n = simulate(m, args.nsims, args.seed)
    d = s + n + m["f"][:, None]
    chat = q["y"](d) @ q["Finv"].T - N_b  # deconvolved, noise bias removed

    # Self-check: the analytic fixed-foreground covariance matches the sims.
    cov_mc = np.cov(chat.T)
    cov_an = q["cov_g"] + q["cov_cross"]
    r = np.diag(cov_mc) / np.diag(cov_an)
    print(
        f"\nself-check  var_MC / var_analytic per ell: min {r.min():.2f} "
        f"max {r.max():.2f}  (expect ~1 +- {np.sqrt(2 / args.nsims) * 3:.2f})"
    )
    z = (chat.mean(0) - C_ell - F_b) / np.sqrt(np.diag(cov_an) / args.nsims)
    print(
        f"            mean bias z = (<C_hat> - C - F) / (sigma/sqrt(nsims)), "
        f"max |z| over ells: {np.abs(z).max():.2f} (expect < ~3.5)"
    )

    # --- likelihoods on the A grid ---------------------------------------------
    AC = A_GRID[:, None] * C_ell[None, :]  # (G, nb)
    ll = {}

    # Pixel likelihoods, from most to least foreground knowledge.
    Nmat = np.diag(m["Nd"])
    ll["pixel_f"] = pixel_loglike(d - m["f"][:, None], m["S"], Nmat)
    ll["pixel_t1"] = pixel_loglike(d, m["S"], Nmat, m["f"][:, None])
    ll["pixel_tl"] = pixel_loglike(d, m["S"], Nmat, m["f_ell"])
    ll["pixel_gauss"] = pixel_loglike(d, m["S"], Nmat + q["Sfg"])

    # Self-check of the marginalised branch against dense algebra, two A values.
    def dense(a, x, T):
        Ci_a = np.linalg.inv(a * m["S"] + Nmat)
        b = T.T @ Ci_a @ x
        M = T.T @ Ci_a @ T
        chi = x @ Ci_a @ x - b @ np.linalg.solve(M, b)
        return -0.5 * (chi - np.linalg.slogdet(Ci_a)[1] + np.linalg.slogdet(M)[1])

    i1, i2 = 300, 1200
    ref = dense(A_GRID[i1], d[:, 0], m["f_ell"]) - dense(A_GRID[i2], d[:, 0], m["f_ell"])
    got = ll["pixel_tl"][0, i1] - ll["pixel_tl"][0, i2]
    assert np.isclose(got, ref, rtol=1e-6, atol=1e-6), (got, ref)

    tot = chat + N_b
    fid_tot = C_ell + F_b + N_b
    ll["hl_gauss"] = hl_loglike(tot, AC + F_b + N_b, fid_tot, q["cov_gauss_fg"])
    ll["hl_fixed"] = hl_loglike(tot, AC + F_b + N_b, fid_tot, cov_an)
    off = 3 * np.sqrt(np.diag(q["cov_cross"]))
    ll["hl_sub"] = hl_loglike(tot - F_b + off, AC + N_b + off, C_ell + N_b + off, cov_an)
    tot_clean = q["y"](d - m["f"][:, None]) @ q["Finv"].T
    ll["hl_clean"] = hl_loglike(tot_clean, AC + N_b, C_ell + N_b, q["cov_g"])

    nu = m["fsky"] * (2 * ells + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (AC + N_b)[None] / nu  # (1, G, nb)
        xs = tot[:, None, :] / scale
        lpdf = ncx2.logpdf(xs, nu, nu * F_b / (AC + N_b)[None]) - np.log(scale)
        ll["fsky_ncx2"] = np.nan_to_num(lpdf, nan=-np.inf).sum(-1)
        scale_c = (AC + F_b + N_b)[None] / nu
        lpdf = chi2.logpdf(tot[:, None, :] / scale_c, nu) - np.log(scale_c)
        ll["fsky_cx2"] = np.nan_to_num(lpdf, nan=-np.inf).sum(-1)

    ll["cum_ncx2_ind"], ll["cum_ncx2"] = cumulant_loglike(m, q, d)
    if args.gal_cut == 0:
        # Full sky: the cumulant match must reproduce the exact per-ell ncx2.
        a_, b_ = ll["cum_ncx2_ind"][0], ll["fsky_ncx2"][0]
        keep = b_ - b_.max() > -20
        dev = np.abs((a_ - a_.max()) - (b_ - b_.max()))[keep].max()
        print(f"\nfull-sky check  max |cum_ncx2_ind - fsky_ncx2| (log L): {dev:.2e}")
        assert dev < 0.05, dev

    averaged_check(ll)
    if args.plot:
        sky = "full sky" if args.gal_cut == 0 else f"cut sky (|b| > {args.gal_cut:g}°)"
        plot_averaged(
            ll,
            args.plot,
            f"{sky}, f_sky = {m['fsky']:.2f}, foreground/CMB = {args.fg_ratio:g}",
        )
    res = summarize(ll)
    sig_fisher = 1 / np.sqrt(C_ell @ np.linalg.solve(cov_an, C_ell))
    print(
        f"\nbandpower Fisher bound sigma_A = {sig_fisher:.3f}  "
        "(pixel_f knows the foreground *map*, so it can beat this: reference only)"
    )
    print("calibration over sims (A_true = 1): u = P(A<1|data) should be Uniform(0,1)")
    print(
        f"{'method':10s} {'<mean>':>7s} {'<std>':>7s} {'std/sigF':>8s} {'cover68':>7s} "
        f"{'cover95':>7s} {'<u>':>6s} {'KS_u':>6s} {'failed':>6s}"
    )
    for name, v in res.items():
        ok = v["ok"]
        u = np.sort(v["u"][ok])
        ks = np.max(np.abs(u - (np.arange(u.size) + 0.5) / u.size))
        print(
            f"{name:10s} {v['mean'][ok].mean():7.3f} {v['std'][ok].mean():7.3f} "
            f"{v['std'][ok].mean() / sig_fisher:8.2f} "
            f"{np.mean((u > 0.16) & (u < 0.84)):7.3f} "
            f"{np.mean((u > 0.025) & (u < 0.975)):7.3f} {u.mean():6.3f} {ks:6.3f} "
            f"{(~ok).sum():6d}"
        )
    print(f"(KS_u 95% threshold ~ {1.36 / np.sqrt(args.nsims):.3f})")

    if args.gal_cut == 0:
        # Full sky: independent ells, nu = 2l+1, so the noncentral chi^2 per ell IS
        # the exact bandpower likelihood. Compare every method to it sim by sim.
        ref = res["fsky_ncx2"]
        print(
            "\nfull sky: per-sim comparison with the exact bandpower likelihood "
            "(fsky_ncx2)"
        )
        print(f"{'method':11s} {'<shift>/sig':>11s} {'rms shift':>9s} {'std ratio':>9s}")
        for name, v in res.items():
            ok = v["ok"] & ref["ok"]
            sh = (v["mean"] - ref["mean"])[ok] / ref["std"][ok]
            print(
                f"{name:11s} {sh.mean():11.3f} {np.sqrt((sh**2).mean()):9.3f} "
                f"{np.mean(v['std'][ok] / ref['std'][ok]):9.3f}"
            )


if __name__ == "__main__":
    main()
