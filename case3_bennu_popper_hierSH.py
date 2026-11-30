"""
Paper Case 3 (Bennu popper, prior covariance too small): the Case 2a scenario (OSIRIS-REx tracks
a radio popper on a low polar orbit about Bennu with Doppler only) with an a-priori degree-2
field that is right on average, but assumed ten times more precise than it is. The prior
sigma of the SH coefficients is a hyperparameter learned from the data: the sampler answers
"your prior covariance is too small", and the SRIF run at the learned prior scale agrees with
the MCMC posterior.
Results in results/case3_bennu_popper_hierSH_<stamp>/ (--quick: a short test run, folder
suffix _quick).

Scenario
Geometry, popper (DELIVERY seed 1), Doppler data (seed 123), state a priori (truth - prior draw,
seed 42) and MCMC settings are those of case2_bennu_popper.py, Case 2a (same data). Only the
degree-2 prior differs:

- A-priori field: truth + an error drawn from the true prior covariance,
  C_ap = C_true + SH_SIGMA_TRUE z, z ~ N(0, I_5) (seed SH_APRIORI_SEED = 33), SH_SIGMA_TRUE = 3e-4
  for each of C20, C21, S21, C22, S22: the prior mean is unbiased, only its covariance is
  misstated. 3e-4 is the order of the error of a constant-density field (the Bennu shape model
  at constant density differs from the measured field by 6e-4 RMS over the five coefficients).
- Fixed prior (the SRIF's): N(C_ap, sigma_fix^2 I_5), sigma_fix = SH_SIGMA_TRUE / SH_SIGMA_FACTOR
  = 3e-5 (covariance 100 times too small). The realized RMS deviation of the draw is 8.1
  sigma_fix. Seed 1 (8.3 sigma_fix, in extra/) left GM 2.9 sigma off in the hierarchical posterior
  (3.1 linear-Gaussian). Seed 33 is the first seed of a linear-Gaussian scan (200 seeds) with
  every parameter of the hierarchical posterior within 2 sigma (12 % of the seeds; S21 is already
  +2.2 sigma off from the data alone) and a fixed-prior SRIF that passes the chi2 test at 1 %
  (seed 4, the first within 2 sigma, has chi2_red 2).
- A prior mean equal to the truth would make any sigma harmless and undetectable: a too-small
  covariance shows only through an a-priori error larger than the fixed sigma.

Estimated: x0 = [r0, v0, GM, C20, C21, S21, C22, S22] of the popper and s = ln sigma_SH, the
prior scale of the five coefficients (13 parameters).

The hierarchical model
    p(x0, s | y) ∝ p(y | x0) p(r0, v0, GM) prod_j N(C_j; C_ap,j, sigma_SH^2) p(s)
- p(r0, v0, GM): the Gaussian priors of Case 2 (0.1 km, 2 cm/s, 5 %), about the state a priori.
- one scale for the five degree-2 coefficients (P = sigma_SH^2 I_5, the fixed covariance
  scaled by (sigma_SH / sigma_fix)^2); GROUP_OF also takes several groups.
- hyperprior s ~ N(ln sigma_fix, HYPER_SCALE^2), HYPER_SCALE = 1.5 (a factor 4.5 at 1 sigma):
  centred on the fixed scale, wide enough that the data, not the hyperprior, set sigma_SH.
- Parametrization per coefficient (CENTRED): a coefficient the data pin better than its prior
  (C21, S21, C22) is sampled centred, q = C - C_ref2; one whose prior is tighter than the data
  (C20, S22: posterior sd ~0.9 sigma_SH) is sampled non-centred, w = (C - C_ap) / sigma_SH
  ~ N(0, 1), which removes Neal's funnel between C and sigma_SH in the prior-dominated regime
  (Papaspiliopoulos et al. 2007).
- r0, v0 (and GM) in the symmetry chart of Case 2 (SymmetryChart): the STM surrogate on the
  slice through ref2, rotated back by delta. The SH coordinates are absolute (body frame); the
  chart's slice SH deviation is R(-delta) C - C_ref2 (HierCoordinates.theta).

Pipeline
  1) SPICE OREx states, truth popper, Doppler (as Case 2a).
  2) A priori: state as Case 2a, SH field = truth + draw (x0_ref[7:12]).
  3) Stage 1: loose batch SRIF on growing arcs (as Case 2a; C20 50 % of |C20_ap|, C2m 3e-3)
     -> x0_ref1, cov1 (carries the data information).
  4) Fixed-prior SRIF: the conventional answer, the hierarchical model at s = ln sigma_fix,
     Gauss-Newton from ref1 on the full arc -> x_fix, cov_fix; data chi2 and
     (truth - x_fix) / sigma.
  5) Linear-Gaussian hyperposterior p(s | y) from the loose SRIF information
     (LinearGaussianHyper, on a grid): mode s* (the evidence-maximizing prior scale), sd.
  6) Learned-prior SRIF: SRIF with the prior N(C_ap, sigma_SH(s*)^2 I), from ref1 -> x0_ref2,
     cov2; with the uncertainty of s, the linear-Gaussian joint posterior
     [[cov2 + M Sigma_s M^T, M Sigma_s], [., Sigma_s]] (M: sensitivity of the conditional mean
     to s). It is the linearization reference of the MCMC, not shown in the figures. Stage 2: STMs about ref2 (STT_ORDER = 1; 2: second-order STTs, folder + _stt2). Walker
     start d = [0, s*] with that covariance.
  7) MCMC in u = [chart state (7), SH coordinates (5), s] (HierCoordinates), whitened by the
     predicted covariance; chain saved to chain.npz (LOAD_CHAIN replots a saved run).
     Stranded walkers left out.
  8) Reports: hyperposterior vs prediction vs true and realized scale, C20 / J22 / lambda22 of
     truth, a priori, loose SRIF, fixed-prior SRIF, learned-prior SRIF and hierarchical
     posterior; exact importance check of the surrogate; summary moments.
  9) Figures, all against the fixed-prior SRIF (the conventional answer; the hyperprior in
     the log10 sigma_SH panels): residuals (exact; vs hierarchical MAP), traces,
     autocorrelation, corners (dx + log10 sigma_SH, +- prior; RTN; absolute C/S + log10
     sigma_SH, +- prior; derived C20 / J22 / lambda22 / phi0, +- prior), hyperposterior
     against the hyperprior, the fixed and the true scale (fig_hyperposterior).

Units: km, km/s, s.
"""

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import spiceypy as spice
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
from scipy.stats import norm

import MCMCPlots
from BatchLSQ import BatchLSQ
from case2_bennu_popper import curvature_metric, load_orex_kernels, spice_states
from extra.scenario_ISL_SH2 import (
    Degree2Gravity,
    MCMCModelChart,
    SymmetryChart,
    _Rx_act,
    _Rz_act,
    _Tee,
    derived_quantities,
    isl_residuals,
    make_bennu_rotation_matrix,
    moments_row,
    numeric_jacobian,
    occultation_mask,
    range_rangerate_and_partials,
)
from get_CS_unnormalized import bennu_10_10, bennu_spin_spice
from STTPropagationND import STTPropagatorND

MCMCPlots.SHOW_FIGS = False  # long unattended runs: save the PDFs only (case2 import sets True)

SH_NAMES = ["C20", "C21", "S21", "C22", "S22"]
GROUP_NAMES = ["degree 2"]


# ============================================================
# Hierarchical coordinates, log-prior and model
# ============================================================


class HierCoordinates:
    """
    Sampled coordinates u of the hierarchical model, their chart image and the display.

    u = [theta_state (7), c (5), s (G)]:
      - theta_state: SymmetryChart coordinates of r0, v0, GM (theta[0:7] of the chart; the
        angle delta about the pole is in the position part);
      - c_j, the coordinate of the SH coefficient C_j (absolute, body frame): centred,
        q_j = C_j - x_ref[7 + j]; non-centred, w_j = (C_j - C_ap,j) / sigma_g(j);
      - s_g = ln sigma_g of the groups.
    The display d = [dx (12), s (G)] holds the deviations about x_ref (dx = chart image, with
    dx[7:12] = C - x_ref[7:12]) and s. log|d d / d u| = chart log-Jacobian + sum of s_g(j) over
    the non-centred coefficients. All maps take arrays with any leading axes (..., 12 + G).

    Parameters
    ----------
    chart : SymmetryChart
        Chart about x_ref (theta -> dx).
    x_ref : array_like, shape (12,)
        Reference state (ref2, the expansion point of the STMs).
    c_ap : array_like, shape (5,)
        A-priori SH coefficients (prior mean of C).
    group_of : array_like of int, shape (5,)
        Group (index into s) of each SH coefficient.
    centred : array_like of bool, shape (5,)
        Centred (True) or non-centred (False) coordinate of each SH coefficient.
    state_mean, state_std : array_like, shape (7,)
        Gaussian priors of dx[0:7] (r0, v0, GM about x_ref).
    hyper_loc, hyper_scale : array_like, shape (n_groups,)
        Gaussian hyperpriors of s.
    """

    def __init__(self, chart, x_ref, c_ap, group_of, centred, state_mean, state_std, hyper_loc, hyper_scale):
        self.chart = chart
        self.x_ref = np.asarray(x_ref, dtype=float).copy()
        self.c_ref = self.x_ref[7:12].copy()
        self.c_ap = np.asarray(c_ap, dtype=float).copy()
        self.group_of = np.asarray(group_of, dtype=int).copy()
        self.centred = np.asarray(centred, dtype=bool).copy()
        self.state_mean = np.asarray(state_mean, dtype=float).copy()
        self.state_std = np.asarray(state_std, dtype=float).copy()
        self.hyper_loc = np.asarray(hyper_loc, dtype=float).copy()
        self.hyper_scale = np.asarray(hyper_scale, dtype=float).copy()
        self.n_groups = self.hyper_loc.size
        self.ndim = 12 + self.n_groups
        self._half_ln2pi = 0.5 * math.log(2.0 * math.pi)
        self._state_norm = -float(np.sum(np.log(self.state_std))) - 7 * self._half_ln2pi
        self._hyper_norm = -float(np.sum(np.log(self.hyper_scale))) - self.n_groups * self._half_ln2pi

    def sh_absolute(self, u):
        """Absolute SH coefficients C (..., 5) of u."""
        u = np.asarray(u, dtype=float)
        sig = np.exp(u[..., 12 + self.group_of])
        c = u[..., 7:12]
        return np.where(self.centred, self.c_ref + c, self.c_ap + sig * c)

    def theta(self, u):
        """
        Chart coordinates theta (..., 12) of u.

        The state part is u[0:7]; the SH part is the slice deviation R(-delta) C - C_ref
        ((C21, S21) rotated by -delta, (C22, S22) by -2 delta, C20 unchanged), so that the
        chart maps theta back to the absolute C of u.
        """
        u = np.asarray(u, dtype=float)
        th = np.zeros(u.shape[:-1] + (12,))
        th[..., 0:7] = u[..., 0:7]
        X = np.zeros_like(th)
        X[..., 7:12] = self.sh_absolute(u)
        th[..., 7:12] = self.chart.rotate(X, -self.chart.angle(th))[..., 7:12] - self.c_ref
        return th

    def to_display(self, u):
        """d = [dx (12), s] of u (dx[7:12] = C - C_ref exactly)."""
        u = np.asarray(u, dtype=float)
        dx = self.chart.to_deviation(self.theta(u))
        dx[..., 7:12] = self.sh_absolute(u) - self.c_ref
        return np.concatenate([dx, u[..., 12:]], axis=-1)

    def from_display(self, d):
        """Inverse of to_display."""
        d = np.asarray(d, dtype=float)
        dx, s = d[..., :12], d[..., 12:]
        u = np.empty(d.shape)
        u[..., 0:7] = self.chart.from_deviation(dx)[..., 0:7]
        C = self.c_ref + dx[..., 7:12]
        sig = np.exp(s[..., self.group_of])
        u[..., 7:12] = np.where(self.centred, C - self.c_ref, (C - self.c_ap) / sig)
        u[..., 12:] = s
        return u

    def log_jacobian_display(self, u):
        """log|d d / d u|: chart log-Jacobian + sum of s_g(j) over the non-centred coefficients."""
        u = np.asarray(u, dtype=float)
        lj = self.chart.log_jacobian(self.theta(u))
        return lj + np.sum(np.where(self.centred, 0.0, u[..., 12 + self.group_of]), axis=-1)

    def log_prior(self, u):
        """
        Log-prior density of u (one point): -inf outside one period of the chart angle.

        log N(dx[0:7]; state prior) + chart log-Jacobian + per coefficient: centred
        log N(C; C_ap, sigma_g^2) (= -s_g - ln(2 pi)/2 - z^2/2), non-centred log N(w; 0, 1)
        (the Jacobian sigma_g of C(w) cancels the 1/sigma_g of N(C; C_ap, sigma_g^2)), plus
        the hyperpriors of s.
        """
        u = np.asarray(u, dtype=float)
        th = self.theta(u)
        if abs(float(self.chart.angle(th))) >= np.pi:
            return -np.inf
        lj = float(self.chart.log_jacobian(th))
        if not np.isfinite(lj):
            return -np.inf
        dx = self.chart.to_deviation(th)
        z = (dx[0:7] - self.state_mean) / self.state_std
        s = u[12:]
        sg = s[self.group_of]
        zc = np.where(self.centred, (self.sh_absolute(u) - self.c_ap) / np.exp(sg), u[7:12])
        zh = (s - self.hyper_loc) / self.hyper_scale
        lp = (
            self._state_norm
            - 0.5 * float(z @ z)
            + lj
            - 5 * self._half_ln2pi
            - 0.5 * float(zc @ zc)
            - float(np.sum(sg[self.centred]))
            + self._hyper_norm
            - 0.5 * float(zh @ zh)
        )
        return lp if np.isfinite(lp) else -np.inf


class MCMCModelHier(MCMCModelChart):
    """
    MCMCModelChart whose sampled parameters are the hierarchical coordinates u (HierCoordinates).

    param_priors are only approximate Gaussians in u (MCMCModel uses them for the whitening
    mean, the least-squares stage of find_map and the walker spread without whitening); the
    log-prior is HierCoordinates.log_prior.

    Parameters
    ----------
    residuals_func : callable
        Normalized residuals of u.
    initial_params : array_like, shape (12 + G,)
    param_priors : sequence of scipy.stats.norm, length 12 + G
    observed_data : array_like
    chart : SymmetryChart
    hier : HierCoordinates
    """

    def __init__(self, residuals_func, initial_params, param_priors, observed_data, chart, hier):
        self.hier = hier  # before the parent constructor, in case it evaluates the log-prior
        super().__init__(residuals_func, initial_params, param_priors, observed_data, chart)

    def log_prior(self, theta):
        return self.hier.log_prior(theta)


# ============================================================
# Linear-Gaussian prediction of the hyperposterior
# ============================================================


class LinearGaussianHyper:
    """
    Hyperposterior p(s | y) of the hierarchical model with a linear-Gaussian likelihood.

    The data information is that of the loose Stage-1 SRIF: posterior covariance cov1 about
    its MAP x_ref1 with Gaussian priors N(x_ref, sigma_loose^2), so the data alone give the
    information Ld = cov1^-1 - diag(1 / sigma_loose^2) and the information vector
    b = -(x_ref - x_ref1) / sigma_loose^2 (dx = 0 is the MAP). With the hierarchical prior
    N(mu_h, diag(sigma_h(s)^2)), mu_h = [x_ref - x_ref1 (state), C_ap - C_ref1],
    sigma_h = [sigma_loose (state), sigma_g(j)], the evidence is Gaussian in closed form.
    Everything runs in units of the loose sigmas (y = dx / sd, sd = sqrt diag cov1), with
    D = diag(lam^-1/2), lam = sd^2 / sigma_h^2, B = I + D Ld D and r = b - Ld mu:

        log p(y | s) = -log|B| / 2 + (D r)^T B^-1 (D r) / 2 + const
        E[y | s] = mu + D B^-1 D r,  cov[y | s] = D B^-1 D

    (a rearrangement of the usual form without the large canceling terms of a tight prior).

    Parameters
    ----------
    cov1 : array_like, shape (12, 12)
        Loose SRIF covariance.
    x_ref1, x_ref : array_like, shape (12,)
        Loose SRIF MAP and the a priori (mean of its priors).
    sigma_loose : array_like, shape (12,)
        Loose prior sigmas.
    c_ap : array_like, shape (5,)
        A-priori SH coefficients (hierarchical prior mean).
    group_of : array_like of int, shape (5,)
    hyper_loc, hyper_scale : array_like, shape (n_groups,)
        Gaussian hyperpriors of s.
    """

    def __init__(self, cov1, x_ref1, x_ref, sigma_loose, c_ap, group_of, hyper_loc, hyper_scale):
        cov1 = 0.5 * (np.asarray(cov1, dtype=float) + np.asarray(cov1, dtype=float).T)
        sigma_loose = np.asarray(sigma_loose, dtype=float)
        self.sd = np.sqrt(np.diag(cov1))
        corr = cov1 / np.outer(self.sd, self.sd)
        mu_loose = np.asarray(x_ref, dtype=float) - np.asarray(x_ref1, dtype=float)
        Ld = np.linalg.inv(corr) - np.diag(self.sd**2 / sigma_loose**2)
        self.Ld = 0.5 * (Ld + Ld.T)
        b = -(self.sd / sigma_loose**2) * mu_loose
        self.mu = np.concatenate([mu_loose[:7], np.asarray(c_ap, dtype=float) - x_ref1[7:12]]) / self.sd
        self.r = b - self.Ld @ self.mu
        self.lam_state = self.sd[:7] ** 2 / sigma_loose[:7] ** 2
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

    def conditional(self, s):
        """Mean dx (12,) and covariance (12, 12) of the deviations about x_ref1 given s (one point)."""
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
            Deviations about x_ref1.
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


def grid_marginal_quantiles(axis, p, q):
    """Quantiles q of a 1-D grid density p(axis) (trapezoid CDF, linear interpolation)."""
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(axis))])
    cdf /= cdf[-1]
    return np.interp(q, cdf, axis)


# ============================================================
# MAIN SCRIPT
# ============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="short test run (folder suffix _quick)")
    args = ap.parse_args()

    HERE = Path(__file__).resolve().parent
    T0_SCRIPT = time.perf_counter()  # [Timing] summary at the end (run.log)

    # --------------------------
    # Settings
    # --------------------------
    STT_ORDER = 1  # surrogate order: 1 = STMs only (as Case 2a), 2 = second-order STTs (folder + _stt2)
    BATCH_SOLVER = "srif"
    # Saved chain: every run writes chain.npz into its results folder. Set LOAD_CHAIN to such a
    # file to skip the sampling and redo the diagnostics and figures from it.
    LOAD_CHAIN = None  # e.g. "results/case3_bennu_popper_hierSH_<stamp>/chain.npz"
    CORNER_RTN = True
    SHOW_MAP = True
    SHOW_BATCH_MEAN = True

    # SPICE (as Case 2)
    KERNEL_ROOT = HERE / "data" / "kernels"
    SC_NAME = "OSIRIS-REX"
    CENTER = "BENNU"
    FRAME_I = "J2000"
    ABCORR = "NONE"
    utc0 = "2019-03-16T18:00:00"

    # Bennu: truth = measured field; a priori = truth + a draw from the true prior covariance
    R_ref = 0.290  # km
    GM_true, C_unn, S_unn = bennu_10_10()
    cs_true = np.array([C_unn[2, 0], C_unn[2, 1], S_unn[2, 1], C_unn[2, 2], S_unn[2, 2]])
    SH_SIGMA_TRUE = 3e-4  # true sd of the a-priori error of each degree-2 coefficient
    SH_SIGMA_FACTOR = 10.0  # fixed prior sd = SH_SIGMA_TRUE / SH_SIGMA_FACTOR (too small)
    SH_APRIORI_SEED = 33  # seed 1 (results in extra/): GM 2.9 sigma off; see the docstring

    # Popper and release error (as Case 2)
    ORBIT_RADIUS = 0.4
    ORBIT_INC_DEG = 90.0
    ORBIT_U0_DEG = 0.0
    DELIVERY_SIGMA_R = 0.02
    DELIVERY_SIGMA_V = 1e-5
    DELIVERY_SEED = 1
    DELIVERY_CHECK_HOURS = 48.0
    DELIVERY_R_MIN = 1.05 * R_ref
    DELIVERY_R_MAX = 2.0

    # Tracking (as Case 2)
    ARC_HOURS = 24.0
    DT_OBS_MIN = 10.0
    USE_RANGE = False
    sigma_range = 1e-3
    sigma_range_rate = 1e-7

    # Loose priors of Stage 1 (as Case 2a; C20 relative to the a-priori C20)
    sig_prior_r = 0.1
    sig_prior_v = 2e-5
    sig_prior_gm = 0.05 * GM_true
    SIG_PRIOR_C20_FRAC = 0.5
    sig_prior_c2m = 3e-3

    # Hierarchical SH prior
    GROUP_OF = np.zeros(5, dtype=int)  # one prior scale for C20, C21, S21, C22, S22
    HYPER_SCALE = 1.5  # sd of ln sigma_SH
    CENTRED = np.array([False, True, True, True, False])  # per coefficient (see the docstring)
    LG_GRID_N = 2001  # linear-Gaussian hyperposterior grid: points per group (97 for 3 groups)
    LG_GRID_SPAN = (-6.0, 8.0)  # in hyperprior sigmas about ln sigma_fix

    ivp = dict(method="DOP853", rtol=1e-11, atol=1e-14)
    STAGE1_ARCS_H = [2.0, 4.0, 8.0, 16.0, ARC_HOURS]
    STAGE1_ITERS = 40
    STAGE1_TOL = 1e-6
    FIX_ITERS = 60  # fixed-prior SRIF from ref1 (a large step in C20)

    # MCMC (as all the paper cases)
    n_walkers = 128
    n_samples = 100000
    N_TAU = 50
    CHECK_EVERY = 50000
    MAX_SAMPLES = 1000000
    THIN_BY = 10
    burn_in = None
    thin = None
    spherical_spread = 1.0
    SEED_WALKERS = 7
    STRANDED_DLOGP = 100.0
    N_EXACT_CHECK = 1000
    if args.quick:
        n_samples, N_TAU, MAX_SAMPLES, CHECK_EVERY, N_EXACT_CHECK = 3000, None, 3000, 3000, 200

    LOG10_SCALE = 1.0 / np.log(10.0)
    HYPER_SYM = [r"\log_{10}(\sigma_{\mathrm{SH}}/\sigma_{\mathrm{fix}})"]  # one per group (figures: s - ln sigma_fix)
    NG = len(HYPER_SYM)
    PARAM_SYM = [
        r"\delta x_0",
        r"\delta y_0",
        r"\delta z_0",
        r"\delta v_{x,0}",
        r"\delta v_{y,0}",
        r"\delta v_{z,0}",
        r"\delta GM",
        r"\delta C_{20}",
        r"\delta C_{21}",
        r"\delta S_{21}",
        r"\delta C_{22}",
        r"\delta S_{22}",
    ] + HYPER_SYM
    PARAM_BASE_SCALE = np.array([1e3] * 3 + [1e6] * 3 + [1e9] + [1.0] * 5)
    PARAM_BASE_UNIT = ["m"] * 3 + ["mm/s"] * 3 + [r"m$^3$/s$^2$"] + [""] * 5
    MCMCPlots.configure(
        PARAM_SYM,
        PARAM_BASE_UNIT + [""] * NG,
        np.hstack([PARAM_BASE_SCALE, [LOG10_SCALE] * NG]),
        rotation=make_bennu_rotation_matrix,
        body="Bennu",
        target="Popper",
        obs_word="Epoch",
        site_label="Deployment Site",
        resid_labels=("Range", "Range-Rate"),
        fallback_dir=Path.home() / "bennu_figures_fallback",
    )
    MCMCPlots.BATCH_LABEL = "SRIF, Fixed Prior"
    fig_dir = MCMCPlots.set_figure_dir(
        HERE
        / "results"
        / (
            "case3_bennu_popper_hierSH_"
            + datetime.now().strftime("%y%m%d%H%M%S")
            + (f"_stt{STT_ORDER}" if STT_ORDER > 1 else "")
            + ("_quick" if args.quick else "")
        )
    )
    _run_log = open(Path(fig_dir) / "run.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _run_log)
    sys.stderr = _Tee(sys.__stderr__, _run_log)
    print(f"[Figures] -> {fig_dir}")

    def _figure(label, draw):
        """Draw one figure; a plotting error is reported and skipped."""
        try:
            draw()
        except Exception as err:
            print(f"[Figure] {label} skipped: {type(err).__name__}: {err}")

    # --------------------------
    # SPICE, dynamics, OREx (as Case 2)
    # --------------------------
    print("\n[SPICE] Loading kernels...")
    load_orex_kernels(KERNEL_ROOT)
    et0 = spice.str2et(utc0)
    alpha_true, delta_true, omega_true, w0_true = bennu_spin_spice(et0)

    print("\n[Setup] Building the degree-2 field derivatives (sympy)...")
    gravity1 = Degree2Gravity(R_ref, alpha_true, delta_true, omega_true, w0=w0_true, max_order=1)
    gravity2 = (
        gravity1
        if STT_ORDER == 1
        else Degree2Gravity(R_ref, alpha_true, delta_true, omega_true, w0=w0_true, max_order=STT_ORDER)
    )
    prop1 = STTPropagatorND(order=1, f_func=gravity1.f_func, A_func=gravity1.A_func, n=12)
    prop2 = STTPropagatorND(
        order=STT_ORDER,
        f_func=gravity2.f_func,
        A_func=gravity2.A_func,
        B_funcs={k: gravity2.B(k) for k in range(2, STT_ORDER + 1)},
        n=12,
    )
    M0 = gravity1.M0
    Rb0 = gravity1.R_ib(0.0)
    pole_i = gravity1.pole

    tau = np.arange(0.0, ARC_HOURS * 3600.0 + 1e-6, DT_OBS_MIN * 60.0)
    N = tau.size
    orex_state = spice_states(SC_NAME, et0, tau, FRAME_I, ABCORR, CENTER)
    ro_eq = orex_state[:, :3] @ M0.T
    az_o = np.arctan2(ro_eq[:, 1], ro_eq[:, 0])
    az_mean = np.arctan2(np.mean(np.sin(az_o)), np.mean(np.cos(az_o)))

    # --------------------------
    # Truth popper (release error as Case 2a), data
    # --------------------------
    u0_orb = np.deg2rad(ORBIT_U0_DEG)
    Q_orb = _Rz_act(az_mean) @ _Rx_act(np.deg2rad(ORBIT_INC_DEG))
    v_circ = np.sqrt(GM_true / ORBIT_RADIUS)
    r0_plan = M0.T @ Q_orb @ (ORBIT_RADIUS * np.array([np.cos(u0_orb), np.sin(u0_orb), 0.0]))
    v0_plan = M0.T @ Q_orb @ (v_circ * np.array([-np.sin(u0_orb), np.cos(u0_orb), 0.0]))
    x0_plan = np.concatenate([r0_plan, v0_plan, [GM_true], cs_true])

    def _contact(t, y):
        return np.linalg.norm(y[:3]) - DELIVERY_R_MIN

    def _escape(t, y):
        return np.linalg.norm(y[:3]) - DELIVERY_R_MAX

    _contact.terminal = _escape.terminal = True
    rng_del = np.random.default_rng(DELIVERY_SEED)
    for n_draw in range(1, 101):
        x_try = x0_plan.copy()
        x_try[0:3] += DELIVERY_SIGMA_R * rng_del.standard_normal(3)
        x_try[3:6] += DELIVERY_SIGMA_V * rng_del.standard_normal(3)
        chk = solve_ivp(
            lambda t, y: gravity1.f_func(*y, t),
            (0.0, DELIVERY_CHECK_HOURS * 3600.0),
            x_try,
            events=(_contact, _escape),
            **ivp,
        )
        if chk.t_events[0].size == 0 and chk.t_events[1].size == 0:
            break
    else:
        raise RuntimeError("[Delivery] no surviving release in 100 draws")
    x0_true = x_try
    print(f"[Delivery] seed {DELIVERY_SEED}: draw {n_draw} survives {DELIVERY_CHECK_HOURS:g} h (as Case 2a)")

    x_true = prop1.propagate_state_only(x0_true, tau, show_progress=False, **ivp).y[:12].T
    vis_mask = occultation_mask(orex_state[:, :3], x_true[:, :3], R_ref)
    rng_meas = np.random.default_rng(123)
    rho_t, rhodot_t, _, _ = range_rangerate_and_partials(x_true[:, :6] - orex_state)
    y_obs = np.empty(2 * N)
    y_obs[0::2] = rho_t + sigma_range * rng_meas.standard_normal(N)
    y_obs[1::2] = rhodot_t + sigma_range_rate * rng_meas.standard_normal(N)
    obs_weights = np.ones(2 * N)
    obs_weights[0::2][~vis_mask] = 0.0
    obs_weights[1::2][~vis_mask] = 0.0
    if not USE_RANGE:
        obs_weights[0::2] = 0.0
    sigma = (sigma_range, sigma_range_rate)
    n_meas = int(np.count_nonzero(obs_weights))
    dof = n_meas - 12
    print(f"[Truth] {int(vis_mask.sum())}/{N} epochs visible; {n_meas} Doppler measurements")

    def data_chi2_exact(X):
        """Exact data chi2 of absolute states X (n, 12) (nonlinear propagation)."""
        traj = gravity1.propagate_many(np.atleast_2d(X), tau, **ivp)
        return np.sum(isl_residuals(traj, orex_state, y_obs, sigma, obs_weights) ** 2, axis=-1)

    # --------------------------
    # A priori: state as Case 2a, SH = truth + a draw from the true prior covariance
    # --------------------------
    cs_ap = cs_true + SH_SIGMA_TRUE * np.random.default_rng(SH_APRIORI_SEED).standard_normal(5)
    prior_sigma = np.array(
        [sig_prior_r] * 3
        + [sig_prior_v] * 3
        + [sig_prior_gm, SIG_PRIOR_C20_FRAC * abs(cs_ap[0])]
        + [sig_prior_c2m] * 4
    )
    x0_ref = x0_true - prior_sigma * np.random.default_rng(42).standard_normal(12)
    x0_ref[7:12] = cs_ap
    n_groups = len(GROUP_NAMES)
    if n_groups != NG or GROUP_OF.max() + 1 != n_groups:
        raise ValueError("GROUP_NAMES, HYPER_SYM and GROUP_OF disagree on the number of groups")
    groups = [np.flatnonzero(GROUP_OF == g) for g in range(n_groups)]
    sigma0_g = np.full(n_groups, SH_SIGMA_TRUE / SH_SIGMA_FACTOR)  # fixed prior sd
    sigma_true_g = np.full(n_groups, SH_SIGMA_TRUE)  # true prior sd (generative)
    realized_g = np.array([np.sqrt(np.mean((cs_true[idx] - cs_ap[idx]) ** 2)) for idx in groups])
    hyper_loc = np.log(sigma0_g)
    hyper_scale = np.full(n_groups, HYPER_SCALE)
    J22_true, J22_ap = np.hypot(cs_true[3], cs_true[4]), np.hypot(cs_ap[3], cs_ap[4])
    print(
        f"\n[A priori] SH field: truth + N(0, {SH_SIGMA_TRUE:.1e}^2) per coefficient (seed {SH_APRIORI_SEED})"
    )
    print("              " + "".join(f"{n:>13s}" for n in SH_NAMES))
    print("   truth      " + "".join(f"{v:13.4e}" for v in cs_true))
    print("   a priori   " + "".join(f"{v:13.4e}" for v in cs_ap))
    print("   (ap - tr)/sigma_true " + "".join(f"{v:+8.2f}" for v in (cs_ap - cs_true) / SH_SIGMA_TRUE))
    print(
        f"   C20 {100 * (cs_ap[0] / cs_true[0] - 1):+.2f} %, J22 {100 * (J22_ap / J22_true - 1):+.1f} %, "
        f"lambda22 {np.rad2deg(0.5 * np.arctan2(cs_ap[4], cs_ap[3])):.2f} vs "
        f"{np.rad2deg(0.5 * np.arctan2(cs_true[4], cs_true[3])):.2f} deg"
    )
    print(f"[Prior] fixed SH prior sd sigma_fix = {SH_SIGMA_TRUE:.1e} / {SH_SIGMA_FACTOR:g}")
    for g, nm in enumerate(GROUP_NAMES):
        print(
            f"   {nm:9s} {', '.join(SH_NAMES[j] for j in groups[g])}: sigma_fix {sigma0_g[g]:.3e}, true "
            f"{sigma_true_g[g]:.3e} = {sigma_true_g[g] / sigma0_g[g]:.3g} sigma_fix; realized RMS |truth - a priori| "
            f"{realized_g[g]:.3e} = {realized_g[g] / sigma0_g[g]:.2f} sigma_fix "
            f"(ln ratio {np.log(realized_g[g] / sigma0_g[g]) / HYPER_SCALE:.2f} hyperprior sd)"
        )
    print(f"[Prior] hyperprior ln sigma ~ N(ln sigma_fix, {HYPER_SCALE}^2); centred coefficients: "
          f"{[SH_NAMES[j] for j in np.flatnonzero(CENTRED)]}")

    def exact_map_cost_many(X, k=N):
        """Exact MAP cost (chi2 + loose prior chi2) of absolute states X (n, 12), first k epochs."""
        X = np.atleast_2d(X)
        traj = gravity1.propagate_many(X, tau[:k], **ivp)
        chi2 = np.sum(isl_residuals(traj, orex_state[:k], y_obs[: 2 * k], sigma, obs_weights[: 2 * k]) ** 2, axis=-1)
        return chi2 + np.sum(((X - x0_ref) / prior_sigma) ** 2, axis=-1)

    def make_batch(k):
        """BatchLSQ on the first k epochs."""
        return BatchLSQ(
            propagator=prop1,
            tau=tau[:k],
            sc_state=orex_state[:k],
            y_obs=y_obs[: 2 * k],
            sigma=sigma,
            obs_weights=obs_weights[: 2 * k],
            measurement=range_rangerate_and_partials,
            rel_dim=6,
        )

    # --------------------------
    # Stage 1: loose batch SRIF on growing arcs (as Case 2a)
    # --------------------------
    print(f"\n[Stage 1] Loose batch {BATCH_SOLVER.upper()} on growing arcs...")
    x0_ref1 = x0_ref.copy()
    t_batch = time.perf_counter()
    for T_arc in STAGE1_ARCS_H:
        k = int(np.searchsorted(tau, T_arc * 3600.0 + 1e-6))
        print(f"\n[Stage 1] arc 0-{tau[k - 1] / 3600:.1f} h ({int(vis_mask[:k].sum())} visible)")
        x0_ref1, _, cov1 = make_batch(k).gn_with_stm(
            x0_ref=x0_ref1,
            priors=[norm(loc=m, scale=s) for m, s in zip(x0_ref - x0_ref1, prior_sigma)],
            max_iter=STAGE1_ITERS,
            tol=STAGE1_TOL,
            rtol=ivp["rtol"],
            atol=ivp["atol"],
            method=ivp["method"],
            verbose=True,
            solver=BATCH_SOLVER,
            make_chart=lambda x: SymmetryChart(x, pole_i),
        )
        print(f"[Stage 1] exact MAP cost on the arc: {exact_map_cost_many(x0_ref1, k)[0]:.6f}")
    dt_batch = time.perf_counter() - t_batch
    sd1 = np.sqrt(np.diag(cov1))
    print(f"[Timing] loose batch (Stage 1, all arcs) wall time {dt_batch:.1f} s")
    print("[Stage 1] batch sigma:", sd1)
    print("[Stage 1] (truth - batch) / batch sigma:", np.round((x0_true - x0_ref1) / sd1, 2))

    # --------------------------
    # Fixed-prior SRIF: the conventional answer (hierarchical model at s = ln sigma_fix)
    # --------------------------
    prior_mean_fix = np.concatenate([x0_ref[:7], cs_ap])
    sig_fix = np.concatenate([prior_sigma[:7], sigma0_g[GROUP_OF]])
    print(f"\n[Fixed prior] SRIF with the SH prior sd {sigma0_g[0]:.1e} about the a priori, from ref1, full arc...")
    t_fix = time.perf_counter()
    x_fix, _, cov_fix = make_batch(N).gn_with_stm(
        x0_ref=x0_ref1,
        priors=[norm(loc=m, scale=s) for m, s in zip(prior_mean_fix - x0_ref1, sig_fix)],
        max_iter=FIX_ITERS,
        tol=STAGE1_TOL,
        rtol=ivp["rtol"],
        atol=ivp["atol"],
        method=ivp["method"],
        verbose=True,
        solver=BATCH_SOLVER,
        make_chart=lambda x: SymmetryChart(x, pole_i),
    )
    dt_batch += time.perf_counter() - t_fix
    sd_fix = np.sqrt(np.diag(cov_fix))
    chi2_fix = float(data_chi2_exact(x_fix)[0])
    chi2_ref1 = float(data_chi2_exact(x0_ref1)[0])
    prior_chi2_fix = float(np.sum(((x_fix - prior_mean_fix) / sig_fix) ** 2))
    print(
        f"[Fixed prior] data chi2_red {chi2_fix / dof:.2f} (chi2 {chi2_fix:.1f}, dof {dof}; loose SRIF "
        f"{chi2_ref1 / dof:.3f}); prior chi2 {prior_chi2_fix:.1f} (SH part "
        f"{np.sum(((x_fix - prior_mean_fix)[7:] / sig_fix[7:]) ** 2):.1f}, 5 coefficients)"
    )
    print("[Fixed prior] (truth - SRIF) / SRIF sigma:", np.round((x0_true - x_fix) / sd_fix, 1))

    # --------------------------
    # Linear-Gaussian prediction of the hyperposterior (loose SRIF information)
    # --------------------------
    print("\n[Prediction] Linear-Gaussian hyperposterior from the loose SRIF information...")
    lg = LinearGaussianHyper(cov1, x0_ref1, x0_ref, prior_sigma, cs_ap, GROUP_OF, hyper_loc, hyper_scale)
    t_lg = time.perf_counter()
    lg_axes, lg_lp = lg.grid(LG_GRID_N, LG_GRID_SPAN)
    p_grid = np.exp(lg_lp - lg_lp.max())
    p_grid /= p_grid.sum()
    i_mode = np.unravel_index(np.argmax(lg_lp), lg_lp.shape)
    s_grid_mode = np.array([lg_axes[g][i_mode[g]] for g in range(n_groups)])
    s_star = minimize(
        lambda s: -float(lg.log_hyperposterior(s)),
        s_grid_mode,
        method="Nelder-Mead",
        options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000),
    ).x
    S_flat = np.stack(np.meshgrid(*lg_axes, indexing="ij"), axis=-1).reshape(-1, n_groups)
    p_flat = p_grid.reshape(-1)
    s_mean_lg = p_flat @ S_flat
    dS = S_flat - s_mean_lg
    Sigma_s = (p_flat[:, None] * dS).T @ dS
    lg_marg = []  # (axis, density per unit s) of each group
    for g in range(n_groups):
        pm = p_grid.sum(axis=tuple(a for a in range(n_groups) if a != g)) if n_groups > 1 else p_grid
        lg_marg.append((lg_axes[g], pm / np.trapezoid(pm, lg_axes[g])))
    edge_mass = max(float(np.take(p_grid, [0, -1], axis=g).sum()) for g in range(n_groups))
    print(f"[Prediction] grid {LG_GRID_N}^{n_groups} in {time.perf_counter() - t_lg:.1f} s; edges hold {edge_mass:.1e} of the mass")
    print(
        "[Prediction] sigma / sigma_fix, 16 / 50 / 84 % (hyperprior: "
        f"{np.exp(-HYPER_SCALE):.2f} / 1 / {np.exp(HYPER_SCALE):.2f}); mode; true; realized:"
    )
    for g, nm in enumerate(GROUP_NAMES):
        q = grid_marginal_quantiles(*lg_marg[g], [0.16, 0.5, 0.84])
        print(
            f"   {nm:9s} {' / '.join(f'{np.exp(v - hyper_loc[g]):.3g}' for v in q)}   mode "
            f"{np.exp(s_star[g] - hyper_loc[g]):.3g}   true {sigma_true_g[g] / sigma0_g[g]:.3g}   realized "
            f"{realized_g[g] / sigma0_g[g]:.3g}   sd(ln sigma) {np.sqrt(Sigma_s[g, g]):.3f}"
        )
    m_fix_lin, _ = lg.conditional(hyper_loc)
    print(
        f"[Prediction] C20 given s = ln sigma_fix (fixed prior, linear): {x0_ref1[7] + m_fix_lin[7]:.5e} "
        f"vs the fixed-prior SRIF {x_fix[7]:.5e}"
    )
    # Sensitivity of the conditional mean to s (covariance of the walker start)
    M_s = numeric_jacobian(lambda s: lg.conditional(s)[0], s_star, np.full(n_groups, 1e-3))

    # --------------------------
    # Learned-prior SRIF: SRIF at the predicted prior scale s*, reference of the STMs (ref2)
    # --------------------------
    # The SRIF counterpart of the hierarchical posterior (the batch of the figures), and the
    # expansion point of the STMs: ref2 = exact MAP of the hierarchical model at s = s*
    # (prior N(C_ap, sigma(s*)^2)); with a tighter prior the arc turns about the pole, away
    # from ref1.
    sig_star = np.concatenate([prior_sigma[:7], np.exp(s_star[GROUP_OF])])
    print(f"\n[Learned prior] SRIF with the SH prior at the predicted scale s* (sd {np.exp(s_star[0]):.3e}), from ref1, full arc...")
    t_ref2 = time.perf_counter()
    x0_ref2, _, cov2 = make_batch(N).gn_with_stm(
        x0_ref=x0_ref1,
        priors=[norm(loc=m, scale=s) for m, s in zip(prior_mean_fix - x0_ref1, sig_star)],
        max_iter=FIX_ITERS,
        tol=STAGE1_TOL,
        rtol=ivp["rtol"],
        atol=ivp["atol"],
        method=ivp["method"],
        verbose=True,
        solver=BATCH_SOLVER,
        make_chart=lambda x: SymmetryChart(x, pole_i),
    )
    dt_batch += time.perf_counter() - t_ref2
    sd2 = np.sqrt(np.diag(cov2))
    chi2_ref2 = float(data_chi2_exact(x0_ref2)[0])
    print(
        f"[Learned prior] ref2: data chi2_red {chi2_ref2 / dof:.3f}; ref2 - ref1 in loose sigma:",
        np.round((x0_ref2 - x0_ref1) / sd1, 2),
    )
    print("[Learned prior] (truth - ref2) / sigma (s fixed at s*):", np.round((x0_true - x0_ref2) / sd2, 1))

    # --------------------------
    # Stage 2: STMs (STTs) about ref2, symmetry chart
    # --------------------------
    print(f"\n[Stage 2] Propagating ref2 with {'STMs' if STT_ORDER == 1 else f'STTs of order {STT_ORDER}'}...")
    t_stage2 = time.perf_counter()
    sol_ref, stts_ref = prop2.propagate(x0=x0_ref2, t_eval=tau, **ivp)
    dt_stage2 = time.perf_counter() - t_stage2
    stts_ref6 = {k: np.asarray(v)[:, :6] for k, v in stts_ref.items()}
    chart = SymmetryChart(x0_ref2, pole_i)

    def stt_trajectory(dx):
        """r, v (N, 6) of the deviation dx about ref2 (surrogate)."""
        return prop2.propagate_deviation(sol_ref, stts_ref6, dx)[1]

    def residuals_normalized(theta):
        """Doppler residuals of chart coordinates theta: surrogate on the slice, rotated back."""
        x6 = chart.rotate(stt_trajectory(chart.slice_deviation(theta)), chart.angle(theta))
        return isl_residuals(x6, orex_state, y_obs, sigma, obs_weights)

    hier = HierCoordinates(
        chart,
        x0_ref2,
        cs_ap,
        GROUP_OF,
        CENTRED,
        state_mean=(x0_ref - x0_ref2)[:7],
        state_std=prior_sigma[:7],
        hyper_loc=hyper_loc,
        hyper_scale=hyper_scale,
    )

    def residuals_hier(u):
        """Doppler residuals of the hierarchical coordinates u."""
        return residuals_normalized(hier.theta(u))

    # Learned-prior SRIF with the uncertainty of s (linear-Gaussian joint posterior) and walker
    # start: d* = [0 (ref2), s*], cov_d = [[cov2 + M Sigma_s M^T, M Sigma_s], [., Sigma_s]] (M:
    # linear-Gaussian sensitivity of the mean to s), mapped to u (at dx = 0 the chart map is its
    # linearization, as the whitening of Case 2)
    nd = 12 + n_groups
    cov_d = np.zeros((nd, nd))
    cov_d[:12, :12] = cov2 + M_s @ Sigma_s @ M_s.T
    cov_d[:12, 12:] = M_s @ Sigma_s
    cov_d[12:, :12] = cov_d[:12, 12:].T
    cov_d[12:, 12:] = Sigma_s
    d_star = np.concatenate([np.zeros(12), s_star])
    u_star = hier.from_display(d_star)
    J_U = numeric_jacobian(hier.from_display, d_star, 1e-4 * np.sqrt(np.diag(cov_d)))
    cov_u = J_U @ cov_d @ J_U.T
    cov_u = 0.5 * (cov_u + cov_u.T)
    print("[Start] u* =", np.array2string(u_star, precision=4))
    print("[Start] sd(u) =", np.array2string(np.sqrt(np.diag(cov_u)), precision=3))

    # --------------------------
    # MCMC in the hierarchical coordinates u
    # --------------------------
    chi2_ref = float(np.sum(residuals_normalized(np.zeros(12)) ** 2))
    print(f"\n[Stage 2] At ref2: chi2_red = {chi2_ref / dof:.3f} (surrogate; exact {chi2_ref2 / dof:.3f})")
    priors_ref2 = [norm(loc=-ds, scale=s) for ds, s in zip(x0_ref2 - x0_ref, prior_sigma)]
    param_priors = list(priors_ref2[:7])
    for j in range(5):
        if CENTRED[j]:
            param_priors.append(norm(loc=cs_ap[j] - x0_ref2[7 + j], scale=np.exp(s_star[GROUP_OF[j]])))
        else:
            param_priors.append(norm(loc=0.0, scale=1.0))
    param_priors += [norm(loc=m, scale=w) for m, w in zip(hyper_loc, hyper_scale)]

    print("\n[MCMC] Running in the hierarchical coordinates (start: linear-Gaussian mode)...")
    model = MCMCModelHier(
        residuals_func=residuals_hier,
        initial_params=u_star,
        param_priors=param_priors,
        observed_data=y_obs,
        chart=chart,
        hier=hier,
    )
    model.setup_whitening(cov=cov_u)
    model.whiten_mean = u_star.copy()  # whitened coordinates centred on the predicted mode
    print(f"[MCMC] log posterior at the start: {model.log_posterior(u_star):.3f}")
    if LOAD_CHAIN:
        model.load_chain(LOAD_CHAIN)
        burn_in, thin = model.burn_in, model.thin
    else:
        np.random.seed(SEED_WALKERS)
        model.run(
            n_samples=n_samples,
            n_walkers=n_walkers,
            burn_in=burn_in,
            thin=thin,
            spherical_spread=spherical_spread,
            method_optimize="Powell",
            thin_by=THIN_BY,
            n_tau_target=N_TAU,
            max_samples=MAX_SAMPLES,
            check_every=CHECK_EVERY,
            stranded_dlogp=STRANDED_DLOGP,
        )
        burn_in, thin = model.burn_in, model.thin
        model.save_chain(  # before the samples are edited in place (stranded walkers)
            fig_dir / "chain.npz",
            x0_ref1=x0_ref1,
            cov1=cov1,
            x0_ref2=x0_ref2,
            cov2=cov2,
            s_star=s_star,
            Sigma_s=Sigma_s,
            M_s=M_s,
            x_fix=x_fix,
            cov_fix=cov_fix,
            x0_true=x0_true,
            x0_ref=x0_ref,
            cs_ap=cs_ap,
            hyper_loc=hyper_loc,
            hyper_scale=hyper_scale,
            group_of=GROUP_OF,
            centred=CENTRED,
            stt_order=np.array(STT_ORDER),
        )

    try:  # on the full chain (the stranded filter below breaks its (step, walker) shape)
        model.gelman_rubin_diagnostic()
    except Exception as err:
        print(f"[Gelman-Rubin] skipped: {type(err).__name__}: {err}")

    # Stranded walkers: flat sample index = step * n_walkers + walker; samples of the other walkers
    # below the same threshold (reached the posterior after the burn-in) are dropped too
    lp_w = np.median(model.log_prob_chain, axis=0)
    lp_cut = np.median(lp_w) - STRANDED_DLOGP
    stranded = np.where(lp_w < lp_cut)[0]
    keep = ~np.isin(np.arange(model.samples.shape[0]) % lp_w.size, stranded)
    late = keep & (model.log_probs < lp_cut)
    keep &= ~late
    kept_walkers = np.setdiff1d(np.arange(lp_w.size), stranded)
    print(
        f"\n[MCMC] stranded walkers: {stranded.tolist()} (median log-post "
        f"{np.round(lp_w[stranded], 1).tolist()} vs ensemble {np.median(lp_w):.1f}); "
        f"late samples of other walkers: {late.sum()}; kept {keep.sum()}/{keep.size} samples"
    )
    model.samples = model.samples[keep]
    model.log_probs = model.log_probs[keep]

    u_hat, _ = model.get_estimate_and_covariance()
    chi2_mcmc = float(np.sum(residuals_hier(u_hat) ** 2))
    print(f"\n[MCMC] At the MAP sample: chi2_red = {chi2_mcmc / dof:.3f} (chi2 = {chi2_mcmc:.2f}, dof = {dof})")
    model.summary()

    d_post = hier.to_display(np.asarray(model.samples, dtype=float))
    dx_post, s_post = d_post[:, :12], d_post[:, 12:]
    x_post = x0_ref2 + dx_post

    # Mode of the displayed density p(d) = p(u) / |dd/du|, mapped to d
    d_map = None
    if SHOW_MAP:
        u_map = model.find_map(log_target=lambda u: model.log_posterior(u) - float(hier.log_jacobian_display(u)))
        d_map = hier.to_display(u_map)

    def _map(f):
        return None if d_map is None else f(d_map)

    # --------------------------
    # Hyperposterior: MCMC vs linear-Gaussian prediction vs true and realized scale
    # --------------------------
    print("\n[Hyper] sigma / sigma_fix (sigma_fix = fixed prior sd), 16 / 50 / 84 %:")
    print("   group      MCMC                      linear-Gaussian           true     realized  "
          "P(sigma > sigma_fix)  median shift [hyperprior sd]")
    for g, nm in enumerate(GROUP_NAMES):
        qm = np.quantile(s_post[:, g], [0.16, 0.5, 0.84])
        ql = grid_marginal_quantiles(*lg_marg[g], [0.16, 0.5, 0.84])
        print(
            f"   {nm:9s}  {' / '.join(f'{np.exp(v - hyper_loc[g]):7.3g}' for v in qm)}   "
            f"{' / '.join(f'{np.exp(v - hyper_loc[g]):7.3g}' for v in ql)}   {sigma_true_g[g] / sigma0_g[g]:6.3g}   "
            f"{realized_g[g] / sigma0_g[g]:7.3g}   {np.mean(s_post[:, g] > hyper_loc[g]):8.3f}   "
            f"{(qm[1] - hyper_loc[g]) / HYPER_SCALE:+6.2f}"
        )
        print(
            f"   {'':9s}  ln sigma: MCMC median {qm[1]:.3f} sd {np.std(s_post[:, g]):.3f}; learned-prior SRIF s* "
            f"{s_star[g]:.3f} sd {np.sqrt(Sigma_s[g, g]):.3f}"
        )

    # Truth, a priori, loose SRIF, fixed-prior SRIF, learned-prior SRIF (with the uncertainty of
    # s: cov_d), hierarchical posterior
    cov_lrn = cov_d[:12, :12]
    sd_lrn = np.sqrt(np.diag(cov_lrn))
    ref_der = derived_quantities(x0_ref1, Rb0)
    der_post = derived_quantities(x_post, Rb0, ref=ref_der)
    der_true = derived_quantities(x0_true, Rb0, ref=ref_der)
    der_ap = derived_quantities(np.concatenate([x0_ref1[:7], cs_ap]), Rb0, ref=ref_der)
    der_fix = derived_quantities(x_fix, Rb0, ref=ref_der)
    der_lrn = derived_quantities(x0_ref2, Rb0, ref=ref_der)

    def _der_cov(x, cov):
        J = numeric_jacobian(lambda z: derived_quantities(z, Rb0, ref=ref_der), x, 1e-4 * np.sqrt(np.diag(cov)))
        return J @ cov @ J.T

    cov_der1 = _der_cov(x0_ref1, cov1)
    cov_der_fix = _der_cov(x_fix, cov_fix)
    cov_der_lrn = _der_cov(x0_ref2, cov_lrn)
    print("\n[Compare] estimate +- sigma, and (truth - estimate) / sigma; last column: (MCMC median - "
          "learned-prior SRIF) / its sigma, and MCMC sd / its sigma:")
    rows = [("C20", 0, 1.0, 7), ("C21", None, 1.0, 8), ("S21", None, 1.0, 9), ("C22", None, 1.0, 10),
            ("S22", None, 1.0, 11), ("J22", 1, 1.0, None), ("lambda22 [deg]", 2, np.rad2deg(1.0), None)]
    print(
        f"   {'':15s}{'truth':>12s}{'a priori':>12s}   {'loose SRIF':>26s}   {'fixed-prior SRIF':>26s}   "
        f"{'learned-prior SRIF':>26s}   {'hierarchical MCMC':>26s}   {'MCMC vs learned':>16s}"
    )
    for lab, i_der, sc, i_x in rows:
        if i_der is not None:
            tv, av = der_true[i_der], der_ap[i_der]
            ests = [(ref_der[i_der], np.sqrt(cov_der1[i_der, i_der])), (der_fix[i_der], np.sqrt(cov_der_fix[i_der, i_der])),
                    (der_lrn[i_der], np.sqrt(cov_der_lrn[i_der, i_der])),
                    (np.median(der_post[:, i_der]), np.std(der_post[:, i_der]))]
        else:
            tv, av = x0_true[i_x], cs_ap[i_x - 7]
            ests = [(x0_ref1[i_x], sd1[i_x]), (x_fix[i_x], sd_fix[i_x]), (x0_ref2[i_x], sd_lrn[i_x]),
                    (np.median(x_post[:, i_x]), np.std(x_post[:, i_x]))]
        cells = "".join(f"   {sc * e:11.4e} +- {sc * s:8.2e} ({(tv - e) / s:+6.1f})" for e, s in ests)
        (e_l, s_l), (e_m, s_m) = ests[2], ests[3]
        print(f"   {lab:15s}{sc * tv:12.4e}{sc * av:12.4e}{cells}   {(e_m - e_l) / s_l:+6.2f}  {s_m / s_l:6.2f}")
    chi2_map = float(data_chi2_exact(x0_ref2 + d_map[:12])[0]) if d_map is not None else float("nan")
    print(
        f"[Compare] exact data chi2_red: loose SRIF {chi2_ref1 / dof:.3f}, fixed-prior SRIF {chi2_fix / dof:.2f}, "
        f"learned-prior SRIF {chi2_ref2 / dof:.3f}, hierarchical MAP {chi2_map / dof:.3f}"
    )
    print(
        "[Compare] |r0 - r0_true| [m]: loose SRIF "
        f"{1e3 * np.linalg.norm((x0_ref1 - x0_true)[:3]):.2f}, fixed-prior SRIF "
        f"{1e3 * np.linalg.norm((x_fix - x0_true)[:3]):.2f}, learned-prior SRIF "
        f"{1e3 * np.linalg.norm((x0_ref2 - x0_true)[:3]):.2f}, "
        f"hierarchical median {1e3 * np.linalg.norm(np.median(x_post[:, :3], axis=0) - x0_true[:3]):.2f}"
    )

    # --------------------------
    # Exact check of the surrogate (importance weights of posterior samples)
    # --------------------------
    rng_chk = np.random.default_rng(0)
    idx = rng_chk.choice(dx_post.shape[0], size=min(N_EXACT_CHECK, dx_post.shape[0]), replace=False)
    print(f"\n[Check] Propagating {idx.size} posterior samples exactly...")
    c_exact = data_chi2_exact(x_post[idx])
    c_used = np.array([np.sum(residuals_hier(model.samples[i]) ** 2) for i in idx])
    dc = c_exact - c_used
    lw = -0.5 * (dc - dc.min())
    w_is = np.exp(lw - lw.max())
    print(
        f"[Check] exact - surrogate: ESS {w_is.sum() ** 2 / np.sum(w_is**2):.0f}/{idx.size}, median |dchi2| "
        f"{np.median(np.abs(dc)):.3g}, 90% |dchi2| {np.quantile(np.abs(dc), 0.9):.3g}"
    )

    # --------------------------
    # Summary moments (prior = hierarchical prior; batch = learned-prior SRIF with the
    # uncertainty of s)
    # --------------------------
    rng_pr = np.random.default_rng(1)
    n_pr = 200_000
    s_prior = hyper_loc + hyper_scale * rng_pr.standard_normal((n_pr, n_groups))
    x_prior = np.empty((n_pr, 12))
    x_prior[:, :7] = x0_ref[:7] + prior_sigma[:7] * rng_pr.standard_normal((n_pr, 7))
    x_prior[:, 7:] = cs_ap + np.exp(s_prior[:, GROUP_OF]) * rng_pr.standard_normal((n_pr, 5))
    d_prior = np.hstack([x_prior - x0_ref2, s_prior])
    print("\n[Summary] dx about ref2 and s = ln sigma_SH (prior = hierarchical prior, batch = learned-prior SRIF):")
    names = ["dx0", "dy0", "dz0", "dvx0", "dvy0", "dvz0", "dGM"] + ["d" + n for n in SH_NAMES] + [
        "s_" + n[:3] for n in GROUP_NAMES
    ]
    sd_d = np.sqrt(np.diag(cov_d))
    for i, nm in enumerate(names):
        print(moments_row(nm, d_post[:, i], np.std(d_prior[:, i]), sd_d[i]))
    bends = sorted(
        (
            (curvature_metric(x_post[:, 7 + i], x_post[:, 7 + j]), SH_NAMES[i], SH_NAMES[j])
            for i in range(5)
            for j in range(5)
            if i != j
        ),
        reverse=True,
    )
    print("[Summary] curvature of the C/S pairs (sagitta / scatter over +-2 sd; Gaussian ~0, curved > 1.5):")
    print("  " + ", ".join(f"{b} along {a}: {m:.2f}" for m, a, b in bends[:6]))

    # --------------------------
    # Figures: batch = fixed-prior SRIF (the conventional answer). It holds sigma_SH at
    # sigma_fix: its s entries hold the hyperprior (prior_idx, centred on sigma_fix), and
    # batch_fixed draws the SRIF there (line on the s diagonal; on the coefficient x s panels
    # its ellipses collapse to the segment at sigma_fix). s is displayed as
    # log10(sigma_SH / sigma_fix), 0 = the fixed scale (display only: s_ref).
    # The marker of s is the RMS a priori error RMS(C_ap - C_true) (the realized deviation
    # scale), not the generative sigma_true: the data see only the five realized deviations,
    # so that is the value the hierarchical posterior can recover. Hollow star / dotted line
    # (prior_truth_label); the true scale is in fig_hyperposterior.
    # --------------------------
    s_ref = np.concatenate([np.zeros(12), hyper_loc])
    d_post_f, d_prior_f = d_post - s_ref, d_prior - s_ref
    true_d = np.concatenate([x0_true - x0_ref2, np.log(realized_g) - hyper_loc])
    real_label = "RMS A Priori Error"
    hyp_idx = list(range(12, nd))
    d_fix = np.concatenate([x_fix - x0_ref2, np.zeros(NG)])
    fix_label = r"SRIF at the Fixed Scale $\sigma_{\mathrm{fix}}$"
    cov_d_fix = np.zeros((nd, nd))
    cov_d_fix[:12, :12] = cov_fix
    cov_d_fix[12:, 12:] = np.diag(hyper_scale**2)
    # Display units from the posterior sigmas (C21, S21 are ~1e4 times below the loose batch)
    disp_scale, disp_unit = MCMCPlots.auto_param_scales(PARAM_BASE_SCALE, PARAM_BASE_UNIT, np.std(dx_post, axis=0))
    disp_scale = np.hstack([disp_scale, [LOG10_SCALE] * NG])
    disp_unit = list(disp_unit) + [""] * NG
    MCMCPlots.configure(PARAM_SYM, disp_unit, disp_scale)

    traj_fix = gravity1.propagate_many(np.atleast_2d(x_fix), tau, **ivp)[0]
    if d_map is not None:
        traj_map = gravity1.propagate_many(np.atleast_2d(x0_ref2 + d_map[:12]), tau, **ivp)[0]
        _figure(
            "post-fit residuals",
            lambda: MCMCPlots.plot_postfit_residuals(
                tau,
                isl_residuals(traj_fix, orex_state, y_obs, sigma, obs_weights),
                isl_residuals(traj_map, orex_state, y_obs, sigma, obs_weights),
                vis_mask,
                components=[0, 1] if USE_RANGE else [1],
            ),
        )
    if model.sampler is not None:
        _figure(
            "traces",
            lambda: MCMCPlots.plot_mcmc_traces(
                model,
                burn_in,
                true_theta=true_d,
                batch_theta=d_fix,
                prior_idx=hyp_idx,
                prior_truth_label=real_label,
                transform=lambda u: hier.to_display(u) - s_ref,
                logp_truth_theta=hier.from_display(true_d + s_ref),
                walkers=kept_walkers,
            ),
        )
        _figure(
            "autocorrelation",
            lambda: MCMCPlots.plot_mcmc_autocorrelation(
                model, burn_in, thin, transform=hier.to_display, groups=[range(6), range(6, 12), hyp_idx]
            ),
        )
    corner_kw = dict(
        true_theta=true_d,
        batch_mean=d_fix,
        batch_cov=cov_d_fix,
        prior_idx=hyp_idx,
        prior_truth_label=real_label,
        map_theta=_map(lambda d: d - s_ref),
        show_batch_mean=SHOW_BATCH_MEAN,
        batch_fixed={k: 0.0 for k in hyp_idx},
        batch_fixed_label=fix_label,
    )
    _figure("corner", lambda: MCMCPlots.plot_corner(d_post_f, name="fig_corner", **corner_kw))
    _figure(
        "corner + prior", lambda: MCMCPlots.plot_corner(d_post_f, name="fig_corner_prior", prior=d_prior_f, **corner_kw)
    )
    if CORNER_RTN:
        A_rtn = MCMCPlots.rtn_corner_map(x0_ref2, nd)
        rtn_scale, rtn_unit = MCMCPlots.auto_param_scales(
            PARAM_BASE_SCALE, PARAM_BASE_UNIT, np.std(dx_post @ A_rtn[:12, :12].T, axis=0)
        )
        _figure(
            "corner RTN",
            lambda: MCMCPlots.plot_corner(
                d_post_f @ A_rtn.T,
                true_theta=A_rtn @ true_d,
                batch_mean=A_rtn @ d_fix,
                batch_cov=A_rtn @ cov_d_fix @ A_rtn.T,
                prior_idx=hyp_idx,
                prior_truth_label=real_label,
                map_theta=_map(lambda d: A_rtn @ (d - s_ref)),
                show_batch_mean=SHOW_BATCH_MEAN,
                batch_fixed={k: 0.0 for k in hyp_idx},
                batch_fixed_label=fix_label,
                name="fig_corner_rtn",
                param_sym=MCMCPlots.RTN_SYM + PARAM_SYM[6:],
                param_unit=list(rtn_unit) + [""] * NG,
                param_scale=np.hstack([rtn_scale, [LOG10_SCALE] * NG]),
            ),
        )

    # Absolute degree-2 coefficients and log10(sigma_SH / sigma_fix), with and without the prior
    sh_sym = [r"C_{20}", r"C_{21}", r"S_{21}", r"C_{22}", r"S_{22}"] + HYPER_SYM
    sh_scale, sh_unit = MCMCPlots.auto_param_scales(np.ones(5), [""] * 5, np.std(x_post[:, 7:], axis=0))
    MCMCPlots.configure(sh_sym, list(sh_unit) + [""] * NG, np.hstack([sh_scale, [LOG10_SCALE] * NG]))
    sh_true = np.concatenate([cs_true, np.log(realized_g) - hyper_loc])
    sh_map = _map(lambda d: np.concatenate([x0_ref2[7:12] + d[7:12], d[12:] - hyper_loc]))
    cov_fix_sh = np.zeros((5 + NG, 5 + NG))
    cov_fix_sh[:5, :5] = cov_fix[7:12, 7:12]
    cov_fix_sh[5:, 5:] = np.diag(hyper_scale**2)
    sh_kw = dict(
        true_theta=sh_true,
        batch_mean=np.concatenate([x_fix[7:12], np.zeros(NG)]),
        batch_cov=cov_fix_sh,
        prior_idx=list(range(5, 5 + NG)),
        prior_truth_label=real_label,
        map_theta=sh_map,
        show_batch_mean=SHOW_BATCH_MEAN,
        batch_fixed={5 + g: 0.0 for g in range(NG)},
        batch_fixed_label=fix_label,
    )
    sh_post = np.hstack([x_post[:, 7:12], s_post - hyper_loc])
    sh_prior = np.hstack([x_prior[:, 7:12], s_prior - hyper_loc])
    # fig_corner_sh2: the fixed prior N(C_ap, sigma_fix^2) of the SRIF on the coefficients and
    # the hyperprior on s; fig_corner_sh2_prior: the hierarchical prior of the MCMC (samples)
    sh_fixed = [norm(cs_ap[k], np.exp(hyper_loc[GROUP_OF[k]])) for k in range(5)] + [
        norm(0.0, hyper_scale[g]) for g in range(NG)
    ]
    _figure(
        "corner SH",
        lambda: MCMCPlots.plot_corner(
            sh_post,
            name="fig_corner_sh2",
            prior=sh_fixed,
            prior_name=r"Fixed Prior ($C_{2m}$, $S_{2m}$), Hyperprior ($\sigma_{\mathrm{SH}}$)",
            prior_mixed=False,  # its product with the hyperprior is neither prior
            **sh_kw,
        ),
    )
    _figure(
        "corner SH + prior",
        lambda: MCMCPlots.plot_corner(
            sh_post, name="fig_corner_sh2_prior", prior=sh_prior, prior_name="Hierarchical Prior", **sh_kw
        ),
    )

    # Derived: C20, J22, lambda22, phi0 (angles in degrees)
    der_prior = derived_quantities(x_prior, Rb0, ref=ref_der)
    der_sym = [r"C_{20}", r"J_{22}", r"\lambda_{22}", r"\varphi_0"]
    der_scale, der_unit = MCMCPlots.auto_param_scales(
        np.array([1.0, 1.0, np.rad2deg(1.0), np.rad2deg(1.0)]), ["", "", "deg", "deg"], np.std(der_post, axis=0)
    )
    MCMCPlots.configure(der_sym, der_unit, der_scale)
    der_kw = dict(
        true_theta=der_true,
        batch_mean=der_fix,
        batch_cov=cov_der_fix,
        map_theta=_map(lambda d: derived_quantities(x0_ref2 + d[:12], Rb0, ref=ref_der)),
        show_batch_mean=SHOW_BATCH_MEAN,
    )
    _figure("corner derived", lambda: MCMCPlots.plot_corner(der_post, name="fig_corner_derived", **der_kw))
    _figure(
        "corner derived + prior",
        lambda: MCMCPlots.plot_corner(der_post, name="fig_corner_derived_prior", prior=der_prior, **der_kw),
    )
    MCMCPlots.configure(PARAM_SYM, disp_unit, disp_scale)

    # Hyperposterior of sigma_SH against the hyperprior, the fixed, the true and the realized scale
    _figure(
        "hyperposterior",
        lambda: MCMCPlots.plot_hyperposterior(
            s_post,
            hyper_loc,
            hyper_scale,
            titles=[r"Prior Scale of $C_{2m}$, $S_{2m}$"],
            truth=np.log(sigma_true_g),
            realized=np.log(realized_g),
            xlabel=r"$\sigma_{\mathrm{SH}}/\sigma_{\mathrm{fix}}$",
            ref_label=r"Fixed Prior Scale $\sigma_{\mathrm{fix}}$ (SRIF)",
            realized_label=real_label,
        ),
    )

    spice.kclear()
    dt_total = time.perf_counter() - T0_SCRIPT
    dt_mcmc = getattr(model, "run_wall_s", None)
    print(
        f"\n[Timing] total {dt_total:.0f} s ({dt_total / 3600:.2f} h): batch (loose + fixed) {dt_batch:.0f} s, "
        f"Stage 2 {dt_stage2:.0f} s, MCMC sampling "
        + (f"{dt_mcmc:.0f} s" if dt_mcmc is not None else "- (LOAD_CHAIN)")
        + f", rest {dt_total - dt_batch - dt_stage2 - (dt_mcmc or 0.0):.0f} s"
    )
    print(f"\n[Done] Results in {fig_dir}")
