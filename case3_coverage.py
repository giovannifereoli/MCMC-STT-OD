"""
Case 3 coverage study: over random realizations of the Case 3 scenario (Doppler noise, state a
priori and a-priori SH field all drawn afresh), how often the fixed-prior SRIF and the
hierarchical posterior contain the truth, in a linear-Gaussian model (LinearGaussianHyper below,
which reproduces the Case 3 MCMC hyperposterior and offsets to ~0.2 sigma; until 2026-12-02 it
also gave the Case 3 script its Stage 2, now the SRIF evidence of s).

The paper's realization (noise 123, state a priori 42, SH a priori 33) is one draw; its SH seed
was chosen only so that the fixed-prior SRIF passes the chi2 test (case3_bennu_popper_hierSH.py,
Scenario). This script puts rates on the outcome.

Usage
-----
    python case3_coverage.py                 # N_REAL realizations, data information from the
                                             # newest Case 3 chain.npz; results/case3_coverage_<stamp>/
    python case3_coverage.py --n 500 --chain results/case3_bennu_popper_hierSH_<stamp>/chain.npz
    python case3_coverage.py --load results/case3_coverage_<stamp>/coverage.npz
                                             # summary + figure of a finished run (written next
                                             # to that file)
    python case3_coverage.py --hyperprior-truth
                                             # self-check: results/case3_coverage_<stamp>_selfcheck/

Model
-----
Linear-Gaussian about the paper's fixed-prior SRIF x_lin = x_fix, with the data information of
that SRIF, Ld = cov_fix^-1 - diag(1 / sig_fix^2) (both from chain.npz; sig_fix = the Case 2
priors of r0, v0, GM and sigma_fix on the five coefficients). One realization:
1. A priori: state x_ap[0:7] = x_true[0:7] - sig_fix[0:7] z (as the Case 3 script, whose GM a
   priori is the published 4.892 m^3/s^2 = one such draw at 0.12 %), field
   C_ap = C_true + SH_SIGMA_TRUE z' (z, z' ~ N(0, I)).
2. Data: information vector b = Ld (x_true - x_lin) + Ld^(1/2) xi, xi ~ N(0, I_12) (the part of
   the whitened noise the 12 parameters see). The data chi2 of an estimate x is
   q + |xi - Ld^(1/2) (x - x_true)|^2, with q ~ chi2(DOF) the rest of the noise.
3. Fixed-prior SRIF: cov_k = (Ld + diag(1 / sig_fix^2))^-1,
   x_fix_k = x_lin + cov_k (b + (x_ap - x_lin) / sig_fix^2) (= LinearGaussianHyper.conditional
   at ln sigma_fix).
4. Hierarchical posterior: p(s | y) on a grid and x | s, y Gaussian (a scale mixture of
   N_MIX Gaussians over the grid range holding all but 1e-6 of the mass at each end).
5. Truth: per parameter, the posterior probability below the truth (PIT); a central interval of
   level a contains the truth when |2 PIT - 1| < a. Jointly (12-D): the fixed-prior chi2(12)
   CDF of the truth's Mahalanobis^2, and the hierarchical posterior mass denser than the truth
   (from N_JOINT draws of the mixture); a level-a region contains the truth when that value is
   below a. sigma_SH: the PIT of ln SH_SIGMA_TRUE under p(s | y).
   A calibrated posterior contains the truth in a fraction a of the realizations.
6. Chi2 test of the fixed-prior SRIF: data chi2 above the 95 % (99 %) point of chi2(DOF).

The true sigma_SH (SH_SIGMA_TRUE) sits 1.5 hyperprior sigmas above the hyperprior mean
ln sigma_fix, so the hyperposterior leans toward sigma_fix and the hierarchical intervals cover a
little less than nominal. With --hyperprior-truth each realization draws its sigma_SH from the
hyperprior instead (the a-priori field error uses it): the truth then comes from the model's own
prior and the hierarchical posterior must cover at the nominal rate, a check of the computation.

Outputs (results/case3_coverage_<stamp>/)
-------
- coverage.npz: per realization the PITs (12 + sigma_SH), joint levels, data chi2, errors;
  the same for the paper's realization (prefix paper_);
- summary.txt: coverage of the 68 / 95 % intervals with 95 % binomial intervals, chi2 test
  rates, errors, and the paper's realization among the others;
- fig_case3_coverage.pdf: (a) coverage of the central 95 % (filled) and 68 % (hollow)
  intervals per parameter, jointly and for sigma_SH; (b) coverage against the nominal level
  (mean over the 12 parameters, and joint); (c) data chi2_red of the fixed-prior SRIF over the
  realizations against the 5 % test threshold, the paper's realization marked.

The model is linear: the nonlinearity of the arc (the exact check of the Case 3 script) is
outside it.
"""

import argparse
import io
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.special import logsumexp
from scipy.stats import beta, chi2, norm

import MCMCPlots
from extra.scenario_ISL_SH2 import _Tee

HERE = Path(__file__).resolve().parent
SHOW_FIGS = False

# Case 3 settings (as case3_bennu_popper_hierSH.py)
SH_SIGMA_TRUE = 3e-4  # true sd of the a-priori error of each degree-2 coefficient
SH_SIGMA_FACTOR = 10.0  # fixed prior sd = SH_SIGMA_TRUE / SH_SIGMA_FACTOR
SIG_PRIOR_R = 0.1  # priors of r0, v0, GM: km, km/s, km^3/s^2 (as Case 3)
SIG_PRIOR_V = 2e-5
SIG_PRIOR_GM = 0.006e-9  # 0.12 % (Scheeres et al. 2019)
DOF = 89  # 101 Doppler measurements - 12 parameters
LG_GRID_N = 2001  # hyperposterior grid
LG_GRID_SPAN = (-6.0, 8.0)  # in hyperprior sigmas about ln sigma_fix
CHI2_RED_FIX_PAPER = 1.211  # exact data chi2_red of the paper's fixed-prior SRIF (Case 3 run.log, [Compare])

# Study
N_REAL = 2000
SEED0 = 300000  # realization i draws everything from default_rng(SEED0 + i)
N_MIX = 121  # mixture nodes in s
N_JOINT = 1000  # mixture draws for the joint (HPD) level of the truth
LEVELS = np.linspace(0.0, 1.0, 101)  # nominal levels of the calibration curve

NAMES = ["x0", "y0", "z0", "vx0", "vy0", "vz0", "GM", "C20", "C21", "S21", "C22", "S22"]
SYMS = [r"$x_0$", r"$y_0$", r"$z_0$", r"$v_{x,0}$", r"$v_{y,0}$", r"$v_{z,0}$", r"$GM$",
        r"$C_{20}$", r"$C_{21}$", r"$S_{21}$", r"$C_{22}$", r"$S_{22}$"]
HIER_LABEL = "Hierarchical Posterior"
FIX_LABEL = "SRIF, Fixed Prior"


class LinearGaussianHyper:
    """
    Hyperposterior p(s | y) of the hierarchical model with a linear-Gaussian likelihood.

    The data information is that of an SRIF with Gaussian priors N(x_ref, sigma_prior^2)
    (Case 3: the fixed-prior SRIF): posterior covariance cov_b about its MAP x_b, so the data
    alone give the information Ld = cov_b^-1 - diag(1 / sigma_prior^2) and the information
    vector b = -(x_ref - x_b) / sigma_prior^2 (dx = 0 is the MAP). With the hierarchical prior
    N(mu_h, diag(sigma_h(s)^2)), mu_h = [x_ref - x_b (state), C_ap - C_b],
    sigma_h = [sigma_prior (state), sigma_g(j)], the evidence is Gaussian in closed form.
    Everything runs in units of the SRIF sigmas (y = dx / sd, sd = sqrt diag cov_b), with
    D = diag(lam^-1/2), lam = sd^2 / sigma_h^2, B = I + D Ld D and r = b - Ld mu:

        log p(y | s) = -log|B| / 2 + (D r)^T B^-1 (D r) / 2 + const
        E[y | s] = mu + D B^-1 D r,  cov[y | s] = D B^-1 D

    (a rearrangement of the usual form without the large canceling terms of a tight prior).
    With a tight SRIF prior (sigma_fix) Ld is the small difference of two large terms in the SH
    block: the data information is ~1e-3 of the prior's in SRIF-sigma units, so a few digits are
    lost (conditional(ln sigma_fix) returns the SRIF to ~1e-10 of its sigmas).

    Parameters
    ----------
    cov_b : array_like, shape (12, 12)
        SRIF covariance.
    x_b, x_ref : array_like, shape (12,)
        SRIF MAP and its a priori (mean of its priors).
    sigma_prior : array_like, shape (12,)
        SRIF prior sigmas.
    c_ap : array_like, shape (5,)
        A-priori SH coefficients (hierarchical prior mean).
    group_of : array_like of int, shape (5,)
    hyper_loc, hyper_scale : array_like, shape (n_groups,)
        Gaussian hyperpriors of s.
    """

    def __init__(self, cov_b, x_b, x_ref, sigma_prior, c_ap, group_of, hyper_loc, hyper_scale):
        cov_b = 0.5 * (np.asarray(cov_b, dtype=float) + np.asarray(cov_b, dtype=float).T)
        sigma_prior = np.asarray(sigma_prior, dtype=float)
        x_b = np.asarray(x_b, dtype=float)
        self.sd = np.sqrt(np.diag(cov_b))
        corr = cov_b / np.outer(self.sd, self.sd)
        mu_b = np.asarray(x_ref, dtype=float) - x_b
        Ld = np.linalg.inv(corr) - np.diag(self.sd**2 / sigma_prior**2)
        self.Ld = 0.5 * (Ld + Ld.T)
        self.b = -(self.sd / sigma_prior**2) * mu_b
        self.mu = np.concatenate([mu_b[:7], np.asarray(c_ap, dtype=float) - x_b[7:12]]) / self.sd
        self.r = self.b - self.Ld @ self.mu
        self.lam_state = self.sd[:7] ** 2 / sigma_prior[:7] ** 2
        self.group_of = np.asarray(group_of, dtype=int)
        self.hyper_loc = np.asarray(hyper_loc, dtype=float)
        self.hyper_scale = np.asarray(hyper_scale, dtype=float)

    def _parts(self, s):
        """D (..., 12) and B (..., 12, 12) at s (..., n_groups)."""
        s = np.asarray(s, dtype=float)
        lam_sh = self.sd[7:] ** 2 * np.exp(-2.0 * s[..., self.group_of])
        lam = np.concatenate([np.broadcast_to(self.lam_state, s.shape[:-1] + (7,)), lam_sh], axis=-1)
        D = 1.0 / np.sqrt(lam)
        B = np.eye(12) + D[..., :, None] * self.Ld * D[..., None, :]
        return D, B

    def log_evidence(self, s):
        """log p(y | s) up to a constant, for s (..., n_groups)."""
        D, B = self._parts(s)
        _, logdet = np.linalg.slogdet(B)
        Dr = D * self.r
        v = np.linalg.solve(B, Dr[..., None])[..., 0]
        return -0.5 * logdet + 0.5 * np.sum(Dr * v, axis=-1)

    def log_hyperposterior(self, s):
        """log p(y | s) + log p(s), up to a constant."""
        s = np.asarray(s, dtype=float)
        lh = np.sum(norm.logpdf(s, self.hyper_loc, self.hyper_scale), axis=-1)
        return self.log_evidence(s) + lh

    def data_chi2_change(self, dx):
        """Change of the data chi2 from x_b to x_b + dx (12,), linear-Gaussian."""
        y = np.asarray(dx, dtype=float) / self.sd
        return float(y @ self.Ld @ y - 2.0 * self.b @ y)

    def conditional(self, s):
        """Mean dx (12,) and covariance (12, 12) of the deviations about x_b given s (one point)."""
        D, B = self._parts(s)
        Binv = np.linalg.inv(B)
        y = self.mu + D * (Binv @ (D * self.r))
        cov_y = D[:, None] * Binv * D[None, :]
        return self.sd * y, cov_y * np.outer(self.sd, self.sd)

    def conditional_many(self, S):
        """
        conditional at each row of S.

        Parameters
        ----------
        S : array_like, shape (n, n_groups)

        Returns
        -------
        mean : ndarray, shape (n, 12)
        cov : ndarray, shape (n, 12, 12)
            Deviations about x_b.
        """
        D, B = self._parts(np.atleast_2d(S))
        Binv = np.linalg.inv(B)
        y = self.mu + D * np.einsum("nij,nj->ni", Binv, D * self.r)
        cov_y = D[:, :, None] * Binv * D[:, None, :]
        return self.sd * y, cov_y * np.outer(self.sd, self.sd)

    def grid(self, n=97, span=(-5.0, 11.0)):
        """
        log p(s | y) on a grid of n points per group over hyper_loc + hyper_scale * span.

        Returns
        -------
        axes : list of ndarray, shape (n,)
        lp : ndarray, shape (n,) * n_groups (1 to 3 groups; one slab of the first axis at a time)
        """
        axes = [m + w * np.linspace(span[0], span[1], n) for m, w in zip(self.hyper_loc, self.hyper_scale)]
        G = len(axes)
        if not 1 <= G <= 3:
            raise ValueError("grid: 1 to 3 groups expected")
        if G == 1:
            return axes, self.log_hyperposterior(axes[0][:, None])
        lp = np.empty((n,) * G)
        rest = np.meshgrid(*axes[1:], indexing="ij")
        for i, a0 in enumerate(axes[0]):
            S = np.stack([np.full(rest[0].shape, a0)] + rest, axis=-1)
            lp[i] = self.log_hyperposterior(S)
        return axes, lp


def fixed_sigma():
    """Prior sigmas (12,) of the fixed-prior SRIF (as the Case 3 script)."""
    return np.array([SIG_PRIOR_R] * 3 + [SIG_PRIOR_V] * 3 + [SIG_PRIOR_GM] + [SH_SIGMA_TRUE / SH_SIGMA_FACTOR] * 5)


def paper_chi2_fix(res):
    """Data chi2 of the paper's fixed-prior SRIF (exact, from the Case 3 run)."""
    if "chi2_fix_paper" in res:
        return float(res["chi2_fix_paper"])
    return float(res["chi2_ref1_paper"] + res["paper_dchi2_fix"])  # runs before 2026-12-01 (loose SRIF)


def mixture(lg, s_axis):
    """
    Hyperposterior on s_axis and the scale mixture of x | s, y.

    Returns
    -------
    cdf : ndarray, shape s_axis.shape
        P(s' < s | y) on s_axis (trapezoid rule).
    w : ndarray, shape (N_MIX,)
        Node weights.
    m, P : ndarray, shapes (N_MIX, 12), (N_MIX, 12, 12)
        Conditional means and covariances (deviations about the SRIF of lg).
    edge : float
        Grid mass in the two end points.
    """
    lp = lg.log_hyperposterior(s_axis[:, None])
    p = np.exp(lp - lp.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(s_axis))])
    cdf /= cdf[-1]
    edge = float((p[0] + p[-1]) / p.sum())
    lo, hi = np.interp([1e-6, 1.0 - 1e-6], cdf, s_axis)
    nodes = np.linspace(lo, hi, N_MIX)
    lw = lg.log_hyperposterior(nodes[:, None])
    w = np.exp(lw - lw.max())
    w /= w.sum()
    m, P = lg.conditional_many(nodes[:, None])
    return cdf, w, m, P, edge


def mixture_logpdf(X, w, m, Linv, half_logdet):
    """Log density of the mixture at X (n, 12); Linv = inverse Cholesky factors (K, 12, 12)."""
    Z = np.einsum("kij,nkj->nki", Linv, X[:, None, :] - m[None])
    lq = -0.5 * np.sum(Z**2, axis=-1) - half_logdet[None] - 6.0 * np.log(2.0 * np.pi)
    return logsumexp(lq + np.log(w)[None], axis=1)


def evaluate(lg, x_b, x_true, s_true, s_fix, s_axis, rng):
    """
    Truth against the fixed-prior and hierarchical posteriors of one realization.

    Returns
    -------
    dict
        pit_fix, pit_hier (12,); pit_s; lvl_fix, lvl_hier (joint); x_fix, x_hier (12,)
        absolute estimates (posterior means); s_med (median of s); edge.
    """
    dt = x_true - x_b
    m_f, P_f = lg.conditional(np.array([s_fix]))
    sd_f = np.sqrt(np.diag(P_f))
    pit_fix = norm.cdf((dt - m_f) / sd_f)
    r = dt - m_f
    lvl_fix = float(chi2.cdf(r @ np.linalg.solve(P_f, r), 12))

    cdf, w, m, P, edge = mixture(lg, s_axis)
    sd = np.sqrt(np.einsum("kii->ki", P))
    pit_hier = np.sum(w[:, None] * norm.cdf((dt[None] - m) / sd), axis=0)
    L = np.linalg.cholesky(P)
    Linv = np.linalg.inv(L)
    half_logdet = np.sum(np.log(np.einsum("kii->ki", L)), axis=1)
    comp = rng.choice(w.size, size=N_JOINT, p=w)
    X = m[comp] + np.einsum("nij,nj->ni", L[comp], rng.standard_normal((N_JOINT, 12)))
    lp_draws = mixture_logpdf(X, w, m, Linv, half_logdet)
    lp_truth = mixture_logpdf(dt[None], w, m, Linv, half_logdet)[0]
    return dict(
        pit_fix=pit_fix,
        pit_hier=pit_hier,
        pit_s=float(np.interp(s_true, s_axis, cdf)),
        lvl_fix=lvl_fix,
        lvl_hier=float(np.mean(lp_draws > lp_truth)),
        x_fix=x_b + m_f,
        x_hier=x_b + w @ m,
        s_med=float(np.interp(0.5, cdf, s_axis)),
        edge=edge,
    )


def run(z, n_real, hyper_truth=False):
    """
    Realizations 0..n_real-1 and the paper's realization; returns a dict of arrays.

    hyper_truth: draw sigma_SH of each realization from the hyperprior (self-check).
    """
    x_lin, cov_b, x_ap0, x_true = (np.asarray(z["extra_" + k], dtype=float) for k in ("x_fix", "cov_fix", "x0_ref", "x0_true"))
    cs_ap0 = np.asarray(z["extra_cs_ap"], dtype=float)
    hyper_loc, hyper_scale = np.atleast_1d(z["extra_hyper_loc"]), np.atleast_1d(z["extra_hyper_scale"])
    group_of = np.asarray(z["extra_group_of"], dtype=int)
    if hyper_loc.size != 1:
        raise ValueError("one prior scale group expected")
    cs_true = x_true[7:12]
    s_fix, s_true = float(hyper_loc[0]), float(np.log(SH_SIGMA_TRUE))
    if not np.isclose(np.exp(s_fix), SH_SIGMA_TRUE / SH_SIGMA_FACTOR, rtol=1e-12):
        raise ValueError("chain.npz hyper_loc is not ln(SH_SIGMA_TRUE / SH_SIGMA_FACTOR)")
    s_axis = hyper_loc[0] + hyper_scale[0] * np.linspace(*LG_GRID_SPAN, LG_GRID_N)

    # Data information of the paper's fixed-prior SRIF, in units of its sigmas
    sig0 = fixed_sigma()
    if "extra_sig_fix" in z and not np.allclose(z["extra_sig_fix"], sig0, rtol=1e-12, atol=0.0):
        raise ValueError("chain.npz sig_fix differs from the priors of this script")
    sd1 = np.sqrt(np.diag(cov_b))
    corr = cov_b / np.outer(sd1, sd1)
    Ls = np.linalg.inv(0.5 * (corr + corr.T)) - np.diag(sd1**2 / sig0**2)
    Ls = 0.5 * (Ls + Ls.T)
    ev, V = np.linalg.eigh(Ls)
    print(f"[Data] information eigenvalues (SRIF-sigma units): min {ev.min():.3e}, max {ev.max():.3e}")
    Ss = (V * np.sqrt(np.clip(ev, 0.0, None))) @ V.T  # Ls^(1/2)
    dlt = (x_true - x_lin) / sd1  # truth about x_lin, scaled

    # Paper's realization: its own fixed-prior SRIF
    rng0 = np.random.default_rng(SEED0 - 1)
    lg0 = LinearGaussianHyper(cov_b, x_lin, x_ap0, sig0, cs_ap0, group_of, hyper_loc, hyper_scale)
    paper = evaluate(lg0, x_lin, x_true, s_true, s_fix, s_axis, rng0)
    lp = lg0.log_hyperposterior(s_axis[:, None])
    p = np.exp(lp - lp.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(s_axis))])
    cdf /= cdf[-1]
    q = np.exp(np.interp([0.16, 0.5, 0.84], cdf, s_axis) - s_fix)
    print(f"[Check] paper realization: sigma_SH / sigma_fix 16 / 50 / 84 % {q[0]:.3g} / {q[1]:.3g} / {q[2]:.3g} "
          "(Case 3 run.log [Prediction]: 4.55 / 6.69 / 10.3); fixed-prior C20 "
          f"{paper['x_fix'][7]:.5e} (Case 3 SRIF: {x_lin[7]:.5e})")

    keys = ["pit_fix", "pit_hier", "pit_s", "lvl_fix", "lvl_hier", "x_fix", "x_hier", "s_med", "edge"]
    out = {k: [] for k in keys + ["chi2_fix", "chi2_hier", "cs_ap", "s_true"]}
    t0 = time.perf_counter()
    for i in range(n_real):
        rng = np.random.default_rng(SEED0 + i)
        xi = rng.standard_normal(12)
        qn = rng.chisquare(DOF)
        x_ap = x_true.copy()
        x_ap[:7] = x_true[:7] - sig0[:7] * rng.standard_normal(7)
        z_sh = rng.standard_normal(5)
        s_i = rng.normal(hyper_loc[0], hyper_scale[0]) if hyper_truth else s_true
        cs_ap = cs_true + np.exp(s_i) * z_sh
        x_ap[7:12] = cs_ap
        b = Ls @ dlt + Ss @ xi  # scaled information vector (b_phys = b / sd1)
        Lam = Ls + np.diag(sd1**2 / sig0**2)
        cov_s = np.linalg.inv(Lam)
        y1 = cov_s @ (b + sd1 * (x_ap - x_lin) / sig0**2)
        x_fix_k = x_lin + sd1 * y1  # fixed-prior SRIF of the realization
        cov_k = cov_s * np.outer(sd1, sd1)
        lg = LinearGaussianHyper(cov_k, x_fix_k, x_ap, sig0, cs_ap, group_of, hyper_loc, hyper_scale)
        r = evaluate(lg, x_fix_k, x_true, s_i, s_fix, s_axis, rng)
        for k in keys:
            out[k].append(r[k])

        def _chi2(x):
            return float(qn + np.sum((xi - Ss @ ((x - x_true) / sd1)) ** 2))

        out["chi2_fix"].append(_chi2(r["x_fix"]))
        out["chi2_hier"].append(_chi2(r["x_hier"]))
        out["cs_ap"].append(cs_ap)
        out["s_true"].append(s_i)
        if (i + 1) % max(1, n_real // 10) == 0:
            print(f"[Coverage] {i + 1}/{n_real} realizations, {time.perf_counter() - t0:.0f} s")
    res = {k: np.asarray(v) for k, v in out.items()}
    for k, v in paper.items():
        res["paper_" + k] = np.asarray(v)
    res.update(x_true=x_true, s_fix=s_fix, s_true_paper=s_true, hyper_truth=hyper_truth, seed0=SEED0, n_mix=N_MIX, n_joint=N_JOINT,
               chi2_fix_paper=CHI2_RED_FIX_PAPER * DOF)
    return res


def covered(pit, a):
    """Central interval of level a contains the truth."""
    return np.abs(2.0 * np.asarray(pit) - 1.0) < a


def binom_ci(k, n):
    """95 % Clopper-Pearson interval of k successes in n."""
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def summary(res, src):
    """Summary text of a run."""
    n = res["pit_fix"].shape[0]
    hyper_truth = bool(res["hyper_truth"])
    lines = [f"Case 3 coverage study (linear-Gaussian), {n} realizations; data information from {src}",
             f"Seeds: realization i draws noise, state a priori and SH a priori from default_rng({int(res['seed0'])} + i)",
             ("SELF-CHECK: sigma_SH of each realization drawn from the hyperprior (nominal coverage expected)"
              if hyper_truth else f"sigma_SH = {SH_SIGMA_TRUE:g} = {SH_SIGMA_FACTOR:g} sigma_fix in every realization"),
             ""]

    def rate(c):
        k = int(np.sum(c))
        lo, hi = binom_ci(k, n)
        return f"{100 * k / n:5.1f} % [{100 * lo:4.1f}, {100 * hi:4.1f}]"

    for a in (0.68, 0.95):
        lines.append(f"Coverage of the central {100 * a:.0f} % intervals (95 % binomial interval):")
        lines.append(f"   {'':9s} {'fixed-prior SRIF':>27s}   {'hierarchical posterior':>27s}")
        for j, nm in enumerate(NAMES):
            lines.append(f"   {nm:9s} {rate(covered(res['pit_fix'][:, j], a)):>27s}   "
                         f"{rate(covered(res['pit_hier'][:, j], a)):>27s}")
        lines.append(f"   {'12-D':9s} {rate(res['lvl_fix'] < a):>27s}   {rate(res['lvl_hier'] < a):>27s}")
        lines.append(f"   {'sigma_SH':9s} {'-':>27s}   {rate(covered(res['pit_s'], a)):>27s}")
        lines.append(f"   mean over the 12: fixed {100 * np.mean(covered(res['pit_fix'], a)):.1f} %, "
                     f"hierarchical {100 * np.mean(covered(res['pit_hier'], a)):.1f} %")
        lines.append("")
    thr95, thr99 = chi2.ppf(0.95, DOF), chi2.ppf(0.99, DOF)
    lines.append(f"Chi2 test of the fixed-prior SRIF (dof {DOF}; chi2_red thresholds {thr95 / DOF:.3f} at 5 %, "
                 f"{thr99 / DOF:.3f} at 1 %):")
    for lab, key in (("fixed-prior SRIF", "chi2_fix"), ("hierarchical mean", "chi2_hier")):
        c = res[key]
        lines.append(f"   {lab:18s} chi2_red median {np.median(c) / DOF:.3f}; rejected at 5 % "
                     f"{100 * np.mean(c > thr95):5.1f} %, at 1 % {100 * np.mean(c > thr99):5.1f} %")
    zf = norm.ppf(np.clip(res["pit_fix"], 1e-300, 1 - 1e-16))
    zh = norm.ppf(np.clip(res["pit_hier"], 1e-300, 1 - 1e-16))
    mf, mh = np.max(np.abs(zf), axis=1), np.max(np.abs(zh), axis=1)
    pass_fix = res["chi2_fix"] < thr95
    lines.append(f"   fixed-prior SRIF passes the 5 % test but its 95 % intervals miss the truth in at least one "
                 f"parameter: {100 * np.mean(pass_fix & (mf > 1.96)):.1f} % of the realizations")
    lines.append("")
    xt = res["x_true"]
    ef = 1e3 * np.linalg.norm(res["x_fix"][:, :3] - xt[:3], axis=1)
    eh = 1e3 * np.linalg.norm(res["x_hier"][:, :3] - xt[:3], axis=1)
    shf = np.sqrt(np.mean((res["x_fix"][:, 7:] - xt[7:]) ** 2, axis=1)) / SH_SIGMA_TRUE
    shh = np.sqrt(np.mean((res["x_hier"][:, 7:] - xt[7:]) ** 2, axis=1)) / SH_SIGMA_TRUE
    sha = np.sqrt(np.mean((res["cs_ap"] - xt[7:]) ** 2, axis=1)) / SH_SIGMA_TRUE
    lines.append("Errors (median, 90 %): |r0 - r0_true| [m]: fixed "
                 f"{np.median(ef):.1f}, {np.quantile(ef, 0.9):.1f}; hierarchical mean {np.median(eh):.1f}, "
                 f"{np.quantile(eh, 0.9):.1f}")
    lines.append(f"   RMS SH error / SH_SIGMA_TRUE: a priori {np.median(sha):.2f}, fixed {np.median(shf):.2f}, "
                 f"hierarchical mean {np.median(shh):.2f}")
    sm = np.exp(res["s_med"] - res["s_true"])
    lines.append(f"   hyperposterior median of sigma_SH / true sigma_SH: median {np.median(sm):.2f}, 5-95 % "
                 f"{np.quantile(sm, 0.05):.2f}-{np.quantile(sm, 0.95):.2f}")
    lines.append(f"   hyperposterior grid edge mass: max {np.max(res['edge']):.1e}")
    lines.append("")
    pzf = norm.ppf(np.clip(res["paper_pit_fix"], 1e-300, 1 - 1e-16))
    pzh = norm.ppf(np.clip(res["paper_pit_hier"], 1e-300, 1 - 1e-16))
    lines.append("Paper realization (z = Phi^-1(PIT), truth offset in posterior sigmas):")
    lines.append("   fixed       " + " ".join(f"{nm}:{v:+.1f}" for nm, v in zip(NAMES, pzf)))
    lines.append("   hierarchical" + " ".join(f" {nm}:{v:+.1f}" for nm, v in zip(NAMES, pzh)))
    lines.append(f"   joint level: fixed {res['paper_lvl_fix']:.4f}, hierarchical {res['paper_lvl_hier']:.3f}; "
                 f"sigma_SH PIT {res['paper_pit_s']:.3f}")
    pmh = np.max(np.abs(pzh))
    lines.append(f"   hierarchical max |z| {pmh:.2f}; realizations with max |z| below it: {100 * np.mean(mh < pmh):.1f} %, "
                 f"below 2: {100 * np.mean(mh < 2.0):.1f} %")
    pchi = paper_chi2_fix(res)
    lines.append(f"   fixed-prior data chi2_red (Case 3, exact) {pchi / DOF:.3f}; realizations "
                 f"with a larger one: {100 * np.mean(res['chi2_fix'] > pchi):.1f} %")
    return "\n".join(lines)


def figure(res, out_dir):
    """fig_case3_coverage.pdf: per-parameter coverage, calibration curve, chi2 of the fixed prior."""
    MCMCPlots.apply_style()
    n = res["pit_fix"].shape[0]
    fig = plt.figure(figsize=(MCMCPlots.TXT_W, 4.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], width_ratios=[1.0, 1.55])
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    cf, ch = MCMCPlots.C_BATCH, MCMCPlots.C_POST

    # (a) per parameter
    labels = SYMS + ["12-D", r"$\sigma_{\mathrm{SH}}$"]
    xs = np.arange(len(labels))
    for a, ls in ((0.95, "--"), (0.68, ":")):
        half = 2.0 * np.sqrt(a * (1 - a) / n)
        ax_a.axhspan(a - half, a + half, color=MCMCPlots.C_SPAN, lw=0, zorder=0)
        ax_a.axhline(a, color="0.45", lw=0.6, ls=ls, zorder=1)
    for a, filled in ((0.95, True), (0.68, False)):
        cfix = [np.mean(covered(res["pit_fix"][:, j], a)) for j in range(12)] + [np.mean(res["lvl_fix"] < a), np.nan]
        chie = [np.mean(covered(res["pit_hier"][:, j], a)) for j in range(12)] + [np.mean(res["lvl_hier"] < a),
                                                                                  np.mean(covered(res["pit_s"], a))]
        for vals, col, mk, dx in ((cfix, cf, "o", -0.15), (chie, ch, "s", 0.15)):
            ax_a.plot(xs + dx, vals, ls="none", marker=mk, ms=3.8, mec=col, mew=0.8,
                      mfc=col if filled else "white", zorder=3)
    ax_a.axvline(11.5, color="0.75", lw=0.5)
    ax_a.set_xticks(xs, labels)
    ax_a.tick_params(axis="x", length=0)
    ax_a.set_xlim(-0.6, len(labels) - 0.4)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_ylabel("Coverage")
    ax_a.set_title(r"(a) Truth inside the central 95$\%$ (filled) and 68$\%$ (hollow) intervals", loc="left")
    hand = [Line2D([], [], ls="none", marker="o", ms=3.8, mec=cf, mfc=cf, label=FIX_LABEL),
            Line2D([], [], ls="none", marker="s", ms=3.8, mec=ch, mfc=ch, label=HIER_LABEL)]
    ax_a.legend(handles=hand, loc="center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.43))

    # (b) calibration
    ax_b.plot([0, 1], [0, 1], color="0.45", lw=0.6, ls="--")
    for pit, lvl, col in ((res["pit_fix"], res["lvl_fix"], cf), (res["pit_hier"], res["lvl_hier"], ch)):
        ax_b.plot(LEVELS, [np.mean(covered(pit, a)) for a in LEVELS], color=col, lw=1.1)
        ax_b.plot(LEVELS, [np.mean(lvl < a) for a in LEVELS], color=col, lw=0.9, ls="-.")
    ax_b.legend(handles=[Line2D([], [], color="0.3", lw=1.1, label="Mean of the 12"),
                         Line2D([], [], color="0.3", lw=0.9, ls="-.", label="Joint (12-D)")],
                loc="upper left", frameon=False, handlelength=1.8)
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel("Nominal level")
    ax_b.set_ylabel("Coverage")
    ax_b.set_title("(b) Calibration", loc="left")

    # (c) chi2 test of the fixed-prior SRIF
    thr = chi2.ppf(0.95, DOF) / DOF
    hi = 3.0
    bins = np.linspace(0.6, hi, 49)
    cnt, _, _ = ax_c.hist(np.clip(res["chi2_fix"] / DOF, None, hi - 1e-9), bins=bins, color=cf, alpha=0.75, lw=0)
    ax_c.hist(np.clip(res["chi2_hier"] / DOF, None, hi - 1e-9), bins=bins, histtype="step", color=ch, lw=0.9)
    ax_c.axvline(thr, color="0.2", lw=0.7, ls="--")
    rej = np.mean(res["chi2_fix"] > thr * DOF)
    ax_c.text(thr + 0.04, 0.6, "5$\\%$ test rejects the\n" rf"fixed prior in {100 * rej:.0f}$\%$",
              transform=ax_c.get_xaxis_transform(), ha="left", va="top")
    ax_c.text(hi, cnt[-1], r"$\geq 3$", ha="right", va="bottom", fontsize="small")
    hand = [Patch(color=cf, alpha=0.75, lw=0, label=FIX_LABEL), Line2D([], [], color=ch, lw=0.9, label="Hierarchical Posterior Mean")]
    if not bool(res["hyper_truth"]):  # the paper's realization belongs to the main study only
        pchi = paper_chi2_fix(res) / DOF
        ax_c.plot([pchi], [0.0], ls="none", marker="^", ms=5.5, mfc="k", mec="white", mew=0.5, clip_on=False, zorder=5,
                  transform=ax_c.get_xaxis_transform())
        hand.append(Line2D([], [], ls="none", marker="^", ms=5.5, mfc="k", mec="white", label="Case 3 Realization"))
    ax_c.legend(handles=hand, loc="upper right", frameon=False)
    ax_c.set_xlim(bins[0], bins[-1])
    ax_c.set_xlabel(r"Data $\chi^2_{\nu}$")
    ax_c.set_ylabel("Realizations")
    ax_c.set_title(r"(c) Data $\chi^2$ test", loc="left")
    MCMCPlots.set_figure_dir(out_dir)
    MCMCPlots.save_figure(fig, "fig_case3_coverage")


def _newest_chain():
    """Newest full Case 3 chain.npz (no _quick)."""
    runs = sorted(p for p in (HERE / "results").glob("case3_bennu_popper_hierSH_*/chain.npz") if "_quick" not in p.parent.name)
    if not runs:
        raise FileNotFoundError("no results/case3_bennu_popper_hierSH_*/chain.npz")
    return max(runs, key=lambda p: p.parent.name.split("_")[4])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chain", help="Case 3 chain.npz (default: the newest full run)")
    ap.add_argument("--n", type=int, default=N_REAL, help="realizations")
    ap.add_argument("--load", metavar="NPZ", help="summary + figure of a finished run")
    ap.add_argument("--hyperprior-truth", action="store_true",
                    help="self-check: sigma_SH of each realization drawn from the hyperprior")
    args = ap.parse_args()
    MCMCPlots.SHOW_FIGS = SHOW_FIGS

    if args.load:
        path = Path(args.load).resolve()
        z = np.load(path)
        res = {k: z[k] for k in z.files}
        out_dir, src = path.parent, str(z["source"]) if "source" in z.files else "?"
    else:
        chain = Path(args.chain).absolute() if args.chain else _newest_chain()
        tag = "_selfcheck" if args.hyperprior_truth else ""
        out_dir = HERE / "results" / f"case3_coverage_{datetime.now().strftime('%y%m%d%H%M%S')}{tag}"
        out_dir.mkdir(parents=True, exist_ok=False)
        log = open(out_dir / "run.log", "w", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, log)
        print(f"[Coverage] -> {out_dir}")
        src = str(chain.relative_to(HERE)) if chain.is_relative_to(HERE) else str(chain)
        print(f"[Coverage] data information from {src}")
        res = run(np.load(chain), args.n, hyper_truth=args.hyperprior_truth)
        res["source"] = np.array(src)
        buf = io.BytesIO()
        np.savez(buf, **res)
        MCMCPlots.write_output(out_dir / "coverage.npz", buf.getvalue(), tag="Coverage")
    text = summary(res, src)
    print("\n" + text)
    MCMCPlots.write_output(out_dir / "summary.txt", (text + "\n").encode(), tag="Coverage")
    figure(res, out_dir)


if __name__ == "__main__":
    main()
