"""
Paper Case 3 (Bennu popper, prior covariance too small): the Case 2a scenario (OSIRIS-REx tracks
a radio popper on a low polar orbit about Bennu with Doppler only) with an a-priori degree-2
field that is right on average, but assumed ten times more precise than it is. The prior
sigma of the SH coefficients is a hyperparameter learned from the data: the sampler answers
"your prior covariance is too small", while the SRIF with the fixed prior (the conventional
answer, the batch of all reports and figures) misses the truth by many of its sigmas.
The hierarchical layer is the library module Hierarchical.py (HierarchicalPrior, variance
component estimation through BatchLSQ.gn_with_vce, HierCoordinates, MCMCModelHier); this script
is its test case.
Results in results/case3_bennu_popper_hierSH_<stamp>/ (--quick: a short test run, folder
suffix _quick; --valley: the chart-free run below, folder suffix _valley).

Scenario
Geometry, popper (DELIVERY seed 1), Doppler data (seed 123), state a priori (truth - prior draw,
seed 42; GM a priori 4.892 m^3/s^2) and MCMC settings are those of case2_bennu_popper.py,
Case 2a (same data). Only the degree-2 prior differs:

- A-priori field: truth + an error drawn from the true prior covariance,
  C_ap = C_true + SH_SIGMA_TRUE z, z ~ N(0, I_5) (seed SH_APRIORI_SEED = 33), SH_SIGMA_TRUE = 3e-4
  for each of C20, C21, S21, C22, S22: the prior mean is unbiased, only its covariance is
  misstated. 3e-4 is the order of the error of a constant-density field (the Bennu shape model
  at constant density differs from the measured field by 6e-4 RMS over the five coefficients).
- Fixed prior (the SRIF's): N(C_ap, sigma_fix^2 I_5), sigma_fix = SH_SIGMA_TRUE / SH_SIGMA_FACTOR
  = 3e-5 (covariance 100 times too small). The realized RMS deviation of the draw is 8.1
  sigma_fix. The seed has one requirement: the fixed-prior SRIF passes the chi2 test at 5 %, so
  the conventional fit gives no warning (seed 33: chi2_red 1.21, p 0.09). The hierarchical
  posterior plays no part in the choice and is reported as it comes out: up to 2.4 sigma off
  (vR; S22 2.1; 2.5 sigma in the linear-Gaussian model of case3_coverage.py, more than in 88 %
  of its realizations, which give the rates over many draws instead of one).
  History: seed 33 was picked with the loose Case 2 priors of the runs before 2026-11-30
  (results in extra/), when the rule also asked for every hierarchical marginal within 2 sigma
  (seed 1, 8.3 sigma_fix, left GM 2.9 sigma off). With the mission priors that condition fails.
  A linear-Gaussian rescan of seeds 1-60 (2026-12-01) found one seed meeting both, 45, but its
  a-priori error is unusually small (5.2 sigma_fix, median 9.8; its fixed-prior SRIF is 1.5 m
  from the truth), so it would understate the failure of the fixed prior. The condition on the
  hierarchical posterior was dropped and seed 33 kept.
- A prior mean equal to the truth would make any sigma harmless and undetectable: a too-small
  covariance shows only through an a-priori error larger than the fixed sigma.

Estimated: x0 = [r0, v0, GM, C20, C21, S21, C22, S22] of the popper and s = ln sigma_SH, the
prior scale of the five coefficients (13 parameters).

The hierarchical model
    p(x0, s | y) ∝ p(y | x0) p(r0, v0, GM) prod_j N(C_j; C_ap,j, sigma_SH^2) p(s)
- p(r0, v0, GM): the Gaussian priors of Case 2 (0.1 km, 2 cm/s about the state a priori; GM
  4.892 +- 0.006 m^3/s^2, Scheeres et al. 2019).
- one scale for the five degree-2 coefficients (P = sigma_SH^2 I_5, the fixed covariance
  scaled by (sigma_SH / sigma_fix)^2); GROUP_OF also takes several groups.
- hyperprior s ~ N(ln sigma_fix, HYPER_SCALE^2), HYPER_SCALE = 1.5 (a factor 4.5 at 1 sigma):
  centred on the fixed scale, wide enough that the data, not the hyperprior, set sigma_SH.
- Parametrization: every coefficient is sampled centred, q = C - C_lin (CENTRED, one rule for
  all five). The three settings tried on 2026-12-12 give the same posterior (means within 0.04
  sd, sds within 5 %) and differ only in mixing:
    all centred      tau_max  2763, 150000 steps, acceptance 0.25 (the paper run)
    mixed ("auto")   tau_max  8422, 450000 steps, acceptance 0.12
    all non-centred  tau_max 15731, 800000 steps, acceptance 0.08
  The textbook rule (centred where the data dominate, non-centred where the prior does, which
  removes Neal's funnel between C and sigma_SH; Papaspiliopoulos et al. 2007) is derived for
  one-parameter-at-a-time samplers. The ensemble moves of emcee see the whole posterior: the
  data tie the coefficients to the orbit state linearly in q, but through C = C_ap + sigma_SH w
  in the non-centred w, which bends those ties wherever sigma_SH moves; the funnel of the
  centred C20 and S22 stays mild because sigma_SH is well determined (sd of ln sigma 0.42).
  CENTRED = "auto" chooses per coefficient from the VCE SRIF of Stage 2 (VCEResult.centring:
  centred where the posterior sd is below sigma* / sqrt 2, here C21, S21, C22 at 0.30, 0.28,
  0.60; C20, S22 at 0.88, 0.81 non-centred); with --valley (no VCE) it takes the same mask
  (CENTRED_VALLEY).
- r0, v0 (and GM) in the symmetry chart of Case 2 (SymmetryChart): the STM surrogate on the
  slice through x_lin, rotated back by delta. The SH coordinates are absolute (body frame); the
  chart's slice SH deviation is R(-delta) C - C_lin (HierCoordinates.theta).
  USE_FLOW_EQUIVARIANCE = False (default True; folder suffix _noequiv) keeps the chart for the
  sampling but evaluates the surrogate at the full deviation to_deviation(theta), as a force
  model that breaks the symmetry (SRP, third body) would need (SymmetryChart.trajectory).
- --valley: the plain two-stage pipeline, Stage 1 (the fixed-prior SRIF) then the MCMC, with no
  knowledge of the symmetry (as USE_VALLEY_MAP of Case 2) and no variance component estimation,
  no expansion point and no surrogate (steps 4-5 below are skipped). No chart (IdentityChart: the
  state part of u is dx about the SRIF); the likelihood is exact (the walkers of a half-ensemble
  propagated in one stacked solve_ivp, MCMCModel.run with vectorize=True), and the walkers move
  in the coordinates of a data-driven valley map (MCMCModel.setup_valley_map along the largest
  eigenvector of the position block of the SRIF covariance, profiled on the exact hierarchical
  posterior in u). The coordinates are centred on the SRIF at s = ln sigma_fix and whitened by
  its covariance and the hyperprior sd; the least-squares fits of the profile move s to the
  scale of the data, and the walkers are drawn from the profile (no MAP search). The SRIF is
  overconfident along the valley, so the profile step and range (VALLEY_DH, VALLEY_H_MAX, in
  SRIF sd) are wider than Case 2's. Shorter step budget (VALLEY_* settings), ~0.2 s per step.

Pipeline
  1) SPICE OREx states, truth popper, Doppler (as Case 2a).
  2) A priori: state as Case 2a, SH field = truth + draw (x0_ref[7:12]).
  3) Stage 1: fixed-prior SRIF, the hierarchical model at s = ln sigma_fix (prior
     N(x0_ref, diag(sig_fix^2)): the Case 2 priors on r0, v0, GM and sigma_fix on the five
     coefficients), the MONTE filter iteration with step halving on the exact MAP cost, on
     growing arcs from the a priori (as Case 2; Case 1 halves too, on its full arc; the plain
     MONTE iteration diverges here, fig_batch_convergence) -> x_fix, cov_fix; data chi2 and
     (truth - x_fix) / sigma.
  4) (not in --valley) Stage 2, from SRIFs only: the prior scale s* by variance component
     estimation (Koch & Kusche 2002; Hierarchical.py through BatchLSQ.gn_with_vce). The fixed-prior SRIF is iteration 0; each next SRIF (as
     Stage 1, prior sd exp(s) on the five coefficients, warm started from the last one) has
     sigma^2 = |C_hat - C_ap|^2 / (r + (s - loc) / scale^2), r = 5 - tr(P_CC) / sigma^2 the
     redundancy (number of coefficients the data determine) and the second term the
     hyperprior, until ln sigma changes by < STAGE2_VCE_TOL (6 SRIFs, 9 s). The fixed point is
     a stationary point of the linear-Gaussian evidence of s. Sigma_s and M = dx_hat / ds in
     closed form from the last SRIF (M = 2 P[:, C] (C_hat - C_ap) / sigma^2, Sigma_s = the
     inverse Hessian of the linear-Gaussian evidence), and so is the centring of each
     coefficient (see Parametrization).
  5) (not in --valley) Expansion point x_lin = x_hat(s*), the exact MAP of x0 given s*, with
     covariance cov_lin = P(s*); an expansion point, not an estimate (not reported, not shown).
     STMs about x_lin (STT_ORDER = 1; 2: second-order STTs, folder + _stt2). Walker start
     d = [0, s*] with the joint covariance [[cov_lin + M Sigma_s M^T, M Sigma_s], [., Sigma_s]].
     History: until 2026-12-01 s*, Sigma_s and M came from a linear-Gaussian model of the
     fixed-prior SRIF (now Hierarchical.LinearGaussianHyper) and x_lin from a
     Gauss-Newton run from its conditional mean (run 261201080301 in extra/results); on
     2026-12-02 s* was the mode of the SRIF Laplace evidence f(s) = J / 2 - log|P| / 2 + sum s
     + hyperprior, found by Brent's method (16 SRIFs, 95 s), with Sigma_s and M by central
     differences (extra/case3_bennu_popper_hierSH_evidence.py, run 261202081451 in
     extra/results). All three give the same posterior (VCE s* 0.06 sd(s) from the evidence
     mode, x_lin within 0.023 sd).
  6) MCMC in u = [chart state (7), SH coordinates (5), s] (HierCoordinates), whitened by the
     predicted covariance (--valley: by the SRIF covariance and the hyperprior sd, valley map);
     chain saved to chain.npz (LOAD_CHAIN replots a saved run). Stranded walkers left out.
  7) Reports: hyperposterior vs the VCE scale s* (not in --valley) vs true and
     realized scale; C20 /
     J22 / lambda22 of truth, a priori, fixed-prior SRIF and hierarchical posterior; exact
     importance check of the surrogate; summary moments.
  8) Figures, all against the fixed-prior SRIF (deviations about it, the hyperprior in the
     log10 sigma_SH panels): residuals (exact; vs hierarchical MAP), traces, autocorrelation,
     corners (dx + log10 sigma_SH, +- prior; RTN; absolute C/S + log10 sigma_SH, +- prior;
     derived C20 / J22 / lambda22 / phi0, +- prior), hyperposterior against the hyperprior, the
     fixed and the true scale (fig_hyperposterior).

Units: km, km/s, s.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import spiceypy as spice
from scipy.integrate import solve_ivp
from scipy.stats import norm

import MCMCPlots
from BatchLSQ import BatchLSQ
from case2_bennu_popper import curvature_metric, load_orex_kernels, spice_states
from extra.scenario_ISL_SH2 import (
    Degree2Gravity,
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
from Hierarchical import HierarchicalPrior, HierCoordinates, MCMCModelHier
from STTPropagationND import STTPropagatorND
from SymmetryChart import IdentityChart, SymmetryChart

MCMCPlots.SHOW_FIGS = False  # long unattended runs: save the PDFs only (case2 import sets True)

SH_NAMES = ["C20", "C21", "S21", "C22", "S22"]
GROUP_NAMES = ["degree 2"]


# ============================================================
# MAIN SCRIPT
# ============================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="short test run (folder suffix _quick)")
    ap.add_argument(
        "--valley",
        action="store_true",
        help="no symmetry chart and no surrogate: exact likelihood, walkers in valley-map "
        "coordinates (folder suffix _valley)",
    )
    args = ap.parse_args()

    HERE = Path(__file__).resolve().parent
    T0_SCRIPT = time.perf_counter()  # [Timing] summary at the end (run.log)

    # --------------------------
    # Settings
    # --------------------------
    STT_ORDER = 1  # surrogate order: 1 = STMs only (as Case 2a), 2 = second-order STTs (folder + _stt2)
    # True: surrogate on the slice, rotated back by delta (equivariant dynamics, as here). False:
    # surrogate at the full deviation to_deviation(theta), still sampled in the chart (force
    # models that break the symmetry: SRP, third body). Folder + _noequiv; not used by --valley.
    USE_FLOW_EQUIVARIANCE = True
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
    SH_APRIORI_SEED = 33  # fixed-prior SRIF passes the chi2 test at 5 %; see the docstring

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

    # Priors of r0, v0, GM (as Case 2a)
    sig_prior_r = 0.1
    sig_prior_v = 2e-5
    GM_APRIORI = 4.892e-9  # km^3/s^2 (Scheeres et al. 2019), as Case 2a
    sig_prior_gm = 0.006e-9  # 0.12 %

    # Hierarchical SH prior
    GROUP_OF = np.zeros(5, dtype=int)  # one prior scale for C20, C21, S21, C22, S22
    HYPER_SCALE = 1.5  # sd of ln sigma_SH
    # Sampling coordinate per coefficient: all centred, q = C - C_lin (one rule for every
    # coefficient; same posterior as the mixed and all non-centred settings, tau_max 2763 vs
    # 8422 and 15731 steps). "auto" = from the VCE SRIF (VCEResult.centring; C21, S21, C22
    # centred, the run of 2026-12-02), or any mask (np.zeros(5, dtype=bool): all non-centred)
    CENTRED = np.ones(5, dtype=bool)
    CENTRED_VALLEY = np.array([False, True, True, True, False])  # "auto" with --valley (no VCE): the mask "auto" gives
    STAGE2_VCE_ITERS = 30  # Stage 2 (variance component estimation): at most this many SRIFs
    STAGE2_VCE_TOL = 1e-3  # stop when no ln sigma changes by more than this

    ivp = dict(method="DOP853", rtol=1e-11, atol=1e-14)
    STAGE1_ARCS_H = [2.0, 4.0, 8.0, 16.0, ARC_HOURS]
    STAGE1_ITERS = 40
    STAGE1_TOL = 1e-3  # converged when every correction is below this many of its sigmas (as MONTE)
    # Also run the plain MONTE iteration (full corrections, no arcs) of the fixed-prior SRIF on
    # the full arc, from the a priori and from the truth (fig_batch_convergence; a few seconds)
    STAGE1_MONTE_CHECK = True
    STAGE1_MONTE_ITERS = 15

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
    # --valley: the exact likelihood costs ~0.2 s per step (128 walkers), so the run is shorter: at
    # least VALLEY_N_SAMPLES steps, then blocks of VALLEY_CHECK_EVERY up to N_TAU x max(tau) or
    # VALLEY_MAX_SAMPLES; valley profile step, stop and fit budget (build_valley_map). h is in sd
    # of the fixed-prior SRIF along the valley (2.7 m), which is ~6.4 times overconfident there
    # (posterior 17.5 m): the profile spans h ~ -95 ... +120 at dlogp 25, so the step and the
    # range are wider than Case 2's 0.2 / 60 (step 1.3 = 0.2 posterior sd, ~170 profile points)
    USE_VALLEY_MAP = args.valley
    VALLEY_N_SAMPLES = 20000
    VALLEY_CHECK_EVERY = 10000
    VALLEY_MAX_SAMPLES = 200000
    VALLEY_DH = 1.3
    VALLEY_DLOGP_STOP = 25.0
    VALLEY_H_MAX = 150.0
    VALLEY_MAX_NFEV = 200
    if USE_VALLEY_MAP:
        n_samples, CHECK_EVERY, MAX_SAMPLES = VALLEY_N_SAMPLES, VALLEY_CHECK_EVERY, VALLEY_MAX_SAMPLES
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
            + ("_valley" if USE_VALLEY_MAP else
               (f"_stt{STT_ORDER}" if STT_ORDER > 1 else "") + ("" if USE_FLOW_EQUIVARIANCE else "_noequiv"))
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
    sig_state = np.array([sig_prior_r] * 3 + [sig_prior_v] * 3 + [sig_prior_gm])  # r0, v0, GM
    x0_ref = x0_true.copy()  # a priori = prior mean of the fixed-prior SRIF and of the MCMC
    x0_ref[:6] = x0_true[:6] - sig_state[:6] * np.random.default_rng(42).standard_normal(12)[:6]  # as Case 2a
    x0_ref[6] = GM_APRIORI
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
    sig_fix = np.concatenate([sig_state, sigma0_g[GROUP_OF]])  # prior sigmas of the fixed-prior SRIF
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
    print(f"[Prior] hyperprior ln sigma ~ N(ln sigma_fix, {HYPER_SCALE}^2)")
    hp = HierarchicalPrior(np.arange(7, 12), cs_ap, GROUP_OF, hyper_loc, hyper_scale)  # Hierarchical.py

    def exact_map_cost_many(X, k=N):
        """Exact MAP cost (chi2 + fixed prior chi2) of absolute states X (n, 12), first k epochs."""
        X = np.atleast_2d(X)
        traj = gravity1.propagate_many(X, tau[:k], **ivp)
        chi2 = np.sum(isl_residuals(traj, orex_state[:k], y_obs[: 2 * k], sigma, obs_weights[: 2 * k]) ** 2, axis=-1)
        return chi2 + np.sum(((X - x0_ref) / sig_fix) ** 2, axis=-1)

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
    # Stage 1: fixed-prior SRIF on growing arcs (the conventional answer: the hierarchical model
    # at s = ln sigma_fix, prior N(x0_ref, diag(sig_fix^2)))
    # --------------------------
    # As Case 2: the MONTE filter iteration (BatchLSQ.gn_with_stm) with step halving, on growing
    # arcs. The plain MONTE iteration (full corrections, full arc) diverges from the a priori
    # (r0, v0 very wide and far off, as Case 2a) and from the truth (STAGE1_MONTE_CHECK,
    # fig_batch_convergence).
    print(
        f"\n[Stage 1] Fixed-prior {BATCH_SOLVER.upper()} (SH prior sd {sigma0_g[0]:.1e} about the a priori) "
        "on growing arcs..."
    )
    x_fix = x0_ref.copy()
    batch_hist = []  # BatchLSQ.history of each arc (batch convergence figure)
    t_batch = time.perf_counter()
    for T_arc in STAGE1_ARCS_H:
        k = int(np.searchsorted(tau, T_arc * 3600.0 + 1e-6))
        print(f"\n[Stage 1] arc 0-{tau[k - 1] / 3600:.1f} h ({int(vis_mask[:k].sum())} visible)")
        batch = make_batch(k)
        x_fix, _, cov_fix = batch.gn_with_stm(
            x0_ref=x_fix,
            priors=[norm(loc=m, scale=s) for m, s in zip(x0_ref - x_fix, sig_fix)],
            max_iter=STAGE1_ITERS,
            tol=STAGE1_TOL,
            rtol=ivp["rtol"],
            atol=ivp["atol"],
            method=ivp["method"],
            verbose=True,
            solver=BATCH_SOLVER,
        )
        batch_hist.append(batch.history)
        print(f"[Stage 1] exact MAP cost on the arc: {exact_map_cost_many(x_fix, k)[0]:.6f}")
    dt_batch = time.perf_counter() - t_batch
    sd_fix = np.sqrt(np.diag(cov_fix))
    chi2_fix = float(data_chi2_exact(x_fix)[0])
    prior_chi2_fix = float(np.sum(((x_fix - x0_ref) / sig_fix) ** 2))
    print(f"[Timing] fixed-prior SRIF (Stage 1, all arcs) wall time {dt_batch:.1f} s")
    print(
        f"[Stage 1] data chi2_red {chi2_fix / dof:.3f} (chi2 {chi2_fix:.1f}, dof {dof}); prior chi2 "
        f"{prior_chi2_fix:.1f} (SH part {np.sum(((x_fix - x0_ref)[7:] / sig_fix[7:]) ** 2):.1f}, 5 coefficients)"
    )
    print("[Stage 1] SRIF sigma:", sd_fix)
    print("[Stage 1] (truth - SRIF) / SRIF sigma:", np.round((x0_true - x_fix) / sd_fix, 1))
    # Pre-fit residuals of the a priori on the full arc (the last batch)
    _figure(
        "batch pre-fit residuals",
        lambda: MCMCPlots.plot_batch_prefit(
            tau,
            batch.residuals(x0_ref, rtol=ivp["rtol"], atol=ivp["atol"], method=ivp["method"]),
            vis_mask,
            components=[0, 1] if USE_RANGE else [1],
        ),
    )
    # The plain MONTE iteration of the fixed-prior SRIF on the full arc (no halving, no growing
    # arcs), from the a priori and from the truth (last panel of fig_batch_convergence)
    monte_checks = []
    if STAGE1_MONTE_CHECK:
        for label, x_start in (("From the A Priori", x0_ref), ("From the Truth", x0_true)):
            print(f"\n[Stage 1] plain MONTE iteration on the full arc, {label.lower()}:")
            batch.gn_with_stm(
                x0_ref=x_start,
                priors=[norm(loc=m, scale=s) for m, s in zip(x0_ref - x_start, sig_fix)],
                max_iter=STAGE1_MONTE_ITERS,
                tol=STAGE1_TOL,
                rtol=ivp["rtol"],
                atol=ivp["atol"],
                method=ivp["method"],
                verbose=False,
                solver=BATCH_SOLVER,
                halving=False,
            )
            monte_checks.append((label, batch.history))
            print(
                "[Stage 1]   MAP cost per iteration: "
                + ", ".join(f"{rec['cost']:.3g}" for rec in batch.history)
                + f" -> {'converged' if batch.converged else 'not converged (' + batch.history[-1]['status'] + ')'}"
            )
    # Batch iterations of the fixed-prior SRIF: pre-fit RMS, halvings and largest correction of
    # every arc, and the plain MONTE iteration
    _figure(
        "batch convergence",
        lambda: MCMCPlots.plot_batch_convergence(
            batch_hist,
            arc_hours=[tau[int(np.searchsorted(tau, T * 3600.0 + 1e-6)) - 1] / 3600.0 for T in STAGE1_ARCS_H],
            checks=monte_checks or None,
            tol=STAGE1_TOL,
        ),
    )

    nd = 12 + n_groups
    if USE_VALLEY_MAP:
        # --------------------------
        # --valley: Stage 2 starts at the fixed-prior SRIF. No variance component estimation, no
        # expansion point, no surrogate: the deviations are about x_c = x_fix, the walker start
        # is d = [0, ln sigma_fix] with covariance diag(cov_fix, hyperprior variances) (the
        # whitening), and the least-squares fits of the valley profile on the exact posterior
        # move s to the scale of the data.
        # --------------------------
        print("\n[Stage 2] --valley: coordinates about the fixed-prior SRIF at s = ln sigma_fix (no expansion point, no surrogate)")
        x_c, s_c = x_fix.copy(), hyper_loc.copy()
        cov_d = np.zeros((nd, nd))
        cov_d[:12, :12] = cov_fix
        cov_d[12:, 12:] = np.diag(hyper_scale**2)
        chart = IdentityChart(x_c)
        dt_stage2 = 0.0
        CENTRED = CENTRED_VALLEY if isinstance(CENTRED, str) else CENTRED
    else:
        # --------------------------
        # Stage 2: the expansion point, from SRIFs only, by variance component estimation
        # (Hierarchical.py; BatchLSQ.gn_with_vce): the fixed-prior SRIF is iteration 0, each next
        # SRIF (as Stage 1, prior sd exp(s_g) on the SH coefficients of group g, warm started from
        # the last one) has s re-estimated from the last SRIF,
        #   sigma_g^2 <- |d_g|^2 / (r_g + (s_g - loc_g) / scale_g^2),  r_g = n_g - tr(P_gg) / sigma_g^2,
        # until no s_g changes by more than STAGE2_VCE_TOL. Expansion point x_lin = x_hat(s*), the
        # exact MAP of x0 given s*, cov_lin = P(s*) (an expansion point, not an estimate: not
        # reported, not shown). From the same SRIF, in closed form: the walker start covariance
        # (M = dx_hat / ds, Sigma_s; VCEResult.start_covariance) and the centring of each
        # coefficient (VCEResult.centring, CENTRED = "auto").
        # --------------------------
        print("\n[Stage 2] SRIFs with the SH prior scale from variance component estimation...")
        t_lin = time.perf_counter()
        vce = make_batch(N).gn_with_vce(
            hp,
            x0_ref,
            sig_fix,
            x_start=x_fix,
            P_start=cov_fix,
            vce_tol=STAGE2_VCE_TOL,
            vce_max_iter=STAGE2_VCE_ITERS,
            max_iter=STAGE1_ITERS,
            tol=STAGE1_TOL,
            rtol=ivp["rtol"],
            atol=ivp["atol"],
            method=ivp["method"],
            verbose=False,
            solver=BATCH_SOLVER,
        )
        s_star, x_lin, cov_lin, M_s, Sigma_s = vce.s, vce.x, vce.P, vce.M, vce.Sigma_s
        chi2_lin = float(data_chi2_exact(x_lin)[0])
        dt_lin = time.perf_counter() - t_lin
        print(f"[Timing] Stage 2 SRIFs ({vce.n_srif}, VCE): {dt_lin:.1f} s")
        for g, nm in enumerate(GROUP_NAMES):
            print(
                f"[Stage 2] {nm}: s* = ln sigma {s_star[g]:.4f}, sigma / sigma_fix {np.exp(s_star[g] - hyper_loc[g]):.3f}, "
                f"sd(s) {np.sqrt(Sigma_s[g, g]):.3f}"
            )
        print(f"[Stage 2] SRIF at s*: data chi2 {chi2_lin:.1f} (chi2_red {chi2_lin / dof:.3f})")
        print("[Stage 2] (x_lin - fixed-prior SRIF) / its sigma:", np.round((x_lin - x_fix) / sd_fix, 1))

        # Walker start: d* = [0 (x_lin), s*], cov_d = [[cov_lin + M Sigma_s M^T, M Sigma_s], [., Sigma_s]]
        cov_d = vce.start_covariance()
        post_sd = np.sqrt(np.diag(cov_lin)[7:]) / hp.sd(s_star)
        if isinstance(CENTRED, str):  # "auto"
            CENTRED = vce.centring()
        print(
            "[Stage 2] posterior sd / sigma* "
            + ", ".join(f"{SH_NAMES[j]} {post_sd[j]:.2f}" for j in range(5))
            + f"; centred: {[SH_NAMES[j] for j in np.flatnonzero(CENTRED)] or 'none'}"
        )

    if not USE_VALLEY_MAP:
        # --------------------------
        # Stage 2: STMs (STTs) about x_lin, symmetry chart
        # --------------------------
        print(f"\n[Stage 2] Propagating x_lin with {'STMs' if STT_ORDER == 1 else f'STTs of order {STT_ORDER}'}...")
        t_stage2 = time.perf_counter()
        sol_ref, stts_ref = prop2.propagate(x0=x_lin, t_eval=tau, **ivp)
        dt_stage2 = time.perf_counter() - t_stage2 + dt_lin  # with the expansion point
        stts_ref6 = {k: np.asarray(v)[:, :6] for k, v in stts_ref.items()}
        chart = SymmetryChart(x_lin, pole_i)

        def stt_trajectory(dx):
            """r, v (N, 6) of the deviation dx about x_lin (surrogate)."""
            return prop2.propagate_deviation(sol_ref, stts_ref6, dx)[1]

        def residuals_normalized(theta):
            """
            Doppler residuals of chart coordinates theta: surrogate on the slice, rotated back
            (USE_FLOW_EQUIVARIANCE = False: surrogate at the full deviation to_deviation(theta)).
            """
            x6 = chart.trajectory(theta, stt_trajectory, equivariant=USE_FLOW_EQUIVARIANCE)
            return isl_residuals(x6, orex_state, y_obs, sigma, obs_weights)

        if not USE_FLOW_EQUIVARIANCE:
            print("[Chart] surrogate at the full deviation to_deviation(theta) (no flow equivariance)")

        # Walker start: d* = [0 (x_lin), s*] with covariance cov_d (above)
        x_c, s_c = x_lin, s_star

    hier = HierCoordinates.from_prior(chart, x_c, hp, CENTRED, state_mean=(x0_ref - x_c)[:7], state_std=sig_state)

    _exact_failed = {}  # failed exact solves (--valley): count, residual width

    def residuals_exact_many(DX):
        """
        Exact Doppler residuals (n, 2N) of deviations DX (n, 12) about x_c (one stacked solve).

        A failed solve (e.g. a proposal whose trajectory hits the body) is bisected; the rows
        that fail alone get NaN residuals (log p = -inf in log_posterior_batch).
        """
        DX = np.atleast_2d(DX)
        try:
            traj = gravity1.propagate_many(x_c + DX, tau, **ivp)
        except RuntimeError:
            if DX.shape[0] > 1:
                k = DX.shape[0] // 2
                return np.vstack([residuals_exact_many(DX[:k]), residuals_exact_many(DX[k:])])
            if "n_res" not in _exact_failed:
                _exact_failed["n_res"] = residuals_exact_many(np.zeros((1, 12))).shape[1]
            _exact_failed["n"] = _exact_failed.get("n", 0) + 1
            return np.full((1, _exact_failed["n_res"]), np.nan)
        return isl_residuals(traj, orex_state, y_obs, sigma, obs_weights)

    def residuals_hier_many(U):
        """Exact Doppler residuals (n, 2N) of hierarchical coordinates U (n, 13) (--valley)."""
        return residuals_exact_many(hier.to_display(np.atleast_2d(U))[:, :12])

    if USE_VALLEY_MAP:  # no surrogate: exact likelihood

        def residuals_hier(u):
            """Exact Doppler residuals of the hierarchical coordinates u (nonlinear propagation)."""
            return residuals_hier_many(u)[0]

    else:

        def residuals_hier(u):
            """Doppler residuals of the hierarchical coordinates u."""
            return residuals_normalized(hier.theta(u))

    # Walker start d* = [0 (x_c), s_c] with covariance cov_d, mapped to u (at dx = 0 the chart map
    # is its linearization, as the whitening of Case 2)
    d_star = np.concatenate([np.zeros(12), s_c])
    u_star = hier.from_display(d_star)
    J_U = numeric_jacobian(hier.from_display, d_star, 1e-4 * np.sqrt(np.diag(cov_d)))
    cov_u = J_U @ cov_d @ J_U.T
    cov_u = 0.5 * (cov_u + cov_u.T)
    print("[Start] u* =", np.array2string(u_star, precision=4))
    print("[Start] sd(u) =", np.array2string(np.sqrt(np.diag(cov_u)), precision=3))

    # --------------------------
    # MCMC in the hierarchical coordinates u
    # --------------------------
    if not USE_VALLEY_MAP:
        chi2_ref = float(np.sum(residuals_normalized(np.zeros(12)) ** 2))
        print(f"\n[Stage 2] At x_lin: chi2_red = {chi2_ref / dof:.3f} (surrogate; exact {chi2_lin / dof:.3f})")
    param_priors = hier.param_priors(s_c)  # approximate Gaussians in u (whitening, walker spread)

    print(
        "\n[MCMC] Running in the hierarchical coordinates (start: "
        + (
            "valley profile from the fixed-prior SRIF"
            if USE_VALLEY_MAP
            else "SRIF at s*"
        )
        + ")..."
    )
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
    if USE_VALLEY_MAP:
        # Exact likelihood, vectorized over the walkers; valley map along the largest-variance
        # position direction of the start covariance (no symmetry used), profiled on the exact
        # hierarchical posterior: -log p(u) = |r|^2 / 2 + const with r = [data, prior residuals
        # (HierCoordinates.prior_residuals)]
        model.residuals_batch = residuals_hier_many

        def valley_residuals_many(Z):
            """Residuals of whitened u (n, 13) with -log p = |r|^2 / 2 + const."""
            U = np.atleast_2d(Z) @ model.whiten_L.T + model.whiten_mean
            D = hier.to_display(U)
            return np.hstack([residuals_exact_many(D[:, :12]), hier.prior_residuals(U, D)])

        _, evec_v = np.linalg.eigh(cov_u[:3, :3])
        g_valley = np.zeros(nd)
        g_valley[:3] = evec_v[:, -1]
        print(f"\n[Valley] direction g = {np.round(evec_v[:, -1], 3)} (position block of the start covariance)")
        z_chk = 0.5 * np.random.default_rng(3).standard_normal((3, nd))
        r_chk = valley_residuals_many(z_chk)
        lp_chk = [model.log_prob_whitened(z) + 0.5 * float(r @ r) for z, r in zip(z_chk, r_chk)]
        print(f"[Valley] -log p - |r|^2/2 at 3 points: spread {np.ptp(lp_chk):.2e} (must be 0)")
        if not LOAD_CHAIN:
            model.setup_valley_map(
                g_valley,
                residuals=lambda z: valley_residuals_many(z[None])[0],
                residuals_batch=valley_residuals_many,
                dh=VALLEY_DH,
                dlogp_stop=VALLEY_DLOGP_STOP,
                h_max=VALLEY_H_MAX,
                max_nfev=VALLEY_MAX_NFEV,
            )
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
            **(dict(use_optimize=False, vectorize=True, valley_start=True) if USE_VALLEY_MAP else {}),
        )
        if USE_VALLEY_MAP:
            print(f"[Run] exact solves that failed (log p = -inf, e.g. impact): {_exact_failed.get('n', 0)}")
        burn_in, thin = model.burn_in, model.thin
        model.save_chain(  # before the samples are edited in place (stranded walkers)
            fig_dir / "chain.npz",
            **(
                dict(use_valley_map=np.array(True), likelihood=np.array("exact"))  # deviations about x_fix
                if USE_VALLEY_MAP
                else dict(stage2=np.array("vce"), s_star=s_star, Sigma_s=Sigma_s, M_s=M_s, x_lin=x_lin, cov_lin=cov_lin)
            ),
            x_fix=x_fix,
            cov_fix=cov_fix,
            sig_fix=sig_fix,
            x0_true=x0_true,
            x0_ref=x0_ref,
            cs_ap=cs_ap,
            hyper_loc=hyper_loc,
            hyper_scale=hyper_scale,
            group_of=GROUP_OF,
            centred=CENTRED,
            stt_order=np.array(STT_ORDER),
            **({} if USE_FLOW_EQUIVARIANCE or USE_VALLEY_MAP else dict(flow_equivariance=np.array(False))),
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
    x_post = x_c + dx_post

    # Mode of the displayed density p(d) = p(u) / |dd/du|, mapped to d
    d_map = None
    if SHOW_MAP:
        u_map = model.find_map(log_target=lambda u: model.log_posterior(u) - float(hier.log_jacobian_display(u)))
        d_map = hier.to_display(u_map)

    def _map(f):
        return None if d_map is None else f(d_map)

    # --------------------------
    # Hyperposterior: MCMC vs the VCE scale s* (not in --valley) vs true and realized scale
    # --------------------------
    print("\n[Hyper] sigma / sigma_fix (sigma_fix = fixed prior sd), 16 / 50 / 84 %:")
    print("   group      MCMC                      true     realized  P(sigma > sigma_fix)  median shift [hyperprior sd]")
    for g, nm in enumerate(GROUP_NAMES):
        qm = np.quantile(s_post[:, g], [0.16, 0.5, 0.84])
        s2_note = "" if USE_VALLEY_MAP else f"; VCE s* {s_star[g]:.3f} sd {np.sqrt(Sigma_s[g, g]):.3f}"
        print(
            f"   {nm:9s}  {' / '.join(f'{np.exp(v - hyper_loc[g]):7.3g}' for v in qm)}   "
            f"{sigma_true_g[g] / sigma0_g[g]:6.3g}   "
            f"{realized_g[g] / sigma0_g[g]:7.3g}   {np.mean(s_post[:, g] > hyper_loc[g]):8.3f}   "
            f"{(qm[1] - hyper_loc[g]) / HYPER_SCALE:+6.2f}"
        )
        print(f"   {'':9s}  ln sigma: MCMC median {qm[1]:.3f} sd {np.std(s_post[:, g]):.3f}{s2_note}")

    # Truth, a priori, fixed-prior SRIF and hierarchical posterior
    ref_der = derived_quantities(x_fix, Rb0)
    der_post = derived_quantities(x_post, Rb0, ref=ref_der)
    der_true = derived_quantities(x0_true, Rb0, ref=ref_der)
    der_ap = derived_quantities(x0_ref, Rb0, ref=ref_der)
    der_fix = derived_quantities(x_fix, Rb0, ref=ref_der)

    def _der_cov(x, cov):
        J = numeric_jacobian(lambda z: derived_quantities(z, Rb0, ref=ref_der), x, 1e-4 * np.sqrt(np.diag(cov)))
        return J @ cov @ J.T

    cov_der_fix = _der_cov(x_fix, cov_fix)
    print("\n[Compare] estimate +- sigma, and (truth - estimate) / sigma; last column: MCMC sd / SRIF sigma:")
    rows = [("C20", 0, 1.0, 7), ("C21", None, 1.0, 8), ("S21", None, 1.0, 9), ("C22", None, 1.0, 10),
            ("S22", None, 1.0, 11), ("J22", 1, 1.0, None), ("lambda22 [deg]", 2, np.rad2deg(1.0), None)]
    print(
        f"   {'':15s}{'truth':>12s}{'a priori':>12s}   {'fixed-prior SRIF':>26s}   {'hierarchical MCMC':>26s}"
        f"   {'MCMC / SRIF sd':>14s}"
    )
    for lab, i_der, sc, i_x in rows:
        if i_der is not None:
            tv, av = der_true[i_der], der_ap[i_der]
            ests = [(der_fix[i_der], np.sqrt(cov_der_fix[i_der, i_der])),
                    (np.median(der_post[:, i_der]), np.std(der_post[:, i_der]))]
        else:
            tv, av = x0_true[i_x], cs_ap[i_x - 7]
            ests = [(x_fix[i_x], sd_fix[i_x]), (np.median(x_post[:, i_x]), np.std(x_post[:, i_x]))]
        cells = "".join(f"   {sc * e:11.4e} +- {sc * s:8.2e} ({(tv - e) / s:+6.1f})" for e, s in ests)
        print(f"   {lab:15s}{sc * tv:12.4e}{sc * av:12.4e}{cells}   {ests[1][1] / ests[0][1]:14.2f}")
    chi2_map = float(data_chi2_exact(x_c + d_map[:12])[0]) if d_map is not None else float("nan")
    print(
        f"[Compare] exact data chi2_red: fixed-prior SRIF {chi2_fix / dof:.3f}, hierarchical MAP {chi2_map / dof:.3f}"
    )
    print(
        "[Compare] |r0 - r0_true| [m]: fixed-prior SRIF "
        f"{1e3 * np.linalg.norm((x_fix - x0_true)[:3]):.2f}, "
        f"hierarchical median {1e3 * np.linalg.norm(np.median(x_post[:, :3], axis=0) - x0_true[:3]):.2f}"
    )

    # --------------------------
    # Exact check of the surrogate (importance weights of posterior samples)
    # --------------------------
    rng_chk = np.random.default_rng(0)
    idx = rng_chk.choice(dx_post.shape[0], size=min(N_EXACT_CHECK, dx_post.shape[0]), replace=False)
    print(f"\n[Check] Propagating {idx.size} posterior samples exactly...")
    c_exact = data_chi2_exact(x_post[idx])
    if USE_VALLEY_MAP:  # the sampled likelihood is the exact one
        c_used = c_exact.copy()
    else:
        c_used = np.array([np.sum(residuals_hier(model.samples[i]) ** 2) for i in idx])
    dc = c_exact - c_used
    lw = -0.5 * (dc - dc.min())
    w_is = np.exp(lw - lw.max())
    print(
        f"[Check] exact - surrogate: ESS {w_is.sum() ** 2 / np.sum(w_is**2):.0f}/{idx.size}, median |dchi2| "
        f"{np.median(np.abs(dc)):.3g}, 90% |dchi2| {np.quantile(np.abs(dc), 0.9):.3g}"
    )

    # --------------------------
    # Summary moments (prior = hierarchical prior; batch = fixed-prior SRIF, which holds s fixed)
    # --------------------------
    rng_pr = np.random.default_rng(1)
    n_pr = 200_000
    s_prior = hyper_loc + hyper_scale * rng_pr.standard_normal((n_pr, n_groups))
    x_prior = np.empty((n_pr, 12))
    x_prior[:, :7] = x0_ref[:7] + sig_state * rng_pr.standard_normal((n_pr, 7))
    x_prior[:, 7:] = cs_ap + np.exp(s_prior[:, GROUP_OF]) * rng_pr.standard_normal((n_pr, 5))
    d_prior = np.hstack([x_prior - x_c, s_prior])
    print("\n[Summary] x0 and s = ln sigma_SH (prior = hierarchical prior, batch = fixed-prior SRIF):")
    names = ["dx0", "dy0", "dz0", "dvx0", "dvy0", "dvz0", "dGM"] + ["d" + n for n in SH_NAMES] + [
        "s_" + n[:3] for n in GROUP_NAMES
    ]
    sd_b = np.concatenate([sd_fix, np.full(n_groups, np.nan)])  # s: fixed in the SRIF
    for i, nm in enumerate(names):
        print(moments_row(nm, d_post[:, i], np.std(d_prior[:, i]), sd_b[i]))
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
    # Figures: batch = fixed-prior SRIF (the conventional answer). The state and coefficient
    # panels show the deviations from it (0 = the SRIF; display only: disp_ref, the samples are
    # deviations about x_c). It holds sigma_SH at sigma_fix: its s entries hold the hyperprior
    # (prior_idx, centred on sigma_fix), and batch_fixed draws the SRIF there (line on the s
    # diagonal; on the coefficient x s panels its ellipses collapse to the segment at
    # sigma_fix; one SRIF legend entry covers both). s is displayed as log10(sigma_SH / sigma_fix), 0 = the fixed scale.
    # The marker of s is the RMS a priori error RMS(C_ap - C_true) (the realized deviation
    # scale), not the generative sigma_true: the data see only the five realized deviations,
    # so that is the value the hierarchical posterior can recover. Hollow star / dotted line
    # (prior_truth_label); the true scale is in fig_hyperposterior.
    # --------------------------
    disp_ref = np.concatenate([x_fix - x_c, hyper_loc])
    d_post_f, d_prior_f = d_post - disp_ref, d_prior - disp_ref
    true_d = np.concatenate([x0_true - x_fix, np.log(realized_g) - hyper_loc])
    real_label = "RMS A Priori Error"
    hyp_idx = list(range(12, nd))
    d_fix = np.zeros(nd)
    cov_d_fix = np.zeros((nd, nd))
    cov_d_fix[:12, :12] = cov_fix
    cov_d_fix[12:, 12:] = np.diag(hyper_scale**2)
    # Display units from the posterior sigmas
    disp_scale, disp_unit = MCMCPlots.auto_param_scales(PARAM_BASE_SCALE, PARAM_BASE_UNIT, np.std(dx_post, axis=0))
    disp_scale = np.hstack([disp_scale, [LOG10_SCALE] * NG])
    disp_unit = list(disp_unit) + [""] * NG
    MCMCPlots.configure(PARAM_SYM, disp_unit, disp_scale)

    traj_fix = gravity1.propagate_many(np.atleast_2d(x_fix), tau, **ivp)[0]
    if d_map is not None:
        traj_map = gravity1.propagate_many(np.atleast_2d(x_c + d_map[:12]), tau, **ivp)[0]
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
                transform=lambda u: hier.to_display(u) - disp_ref,
                logp_truth_theta=hier.from_display(true_d + disp_ref),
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
        map_theta=_map(lambda d: d - disp_ref),
        show_batch_mean=SHOW_BATCH_MEAN,
        batch_fixed={k: 0.0 for k in hyp_idx},
    )
    _figure("corner", lambda: MCMCPlots.plot_corner(d_post_f, name="fig_corner", **corner_kw))
    _figure(
        "corner + prior", lambda: MCMCPlots.plot_corner(d_post_f, name="fig_corner_prior", prior=d_prior_f, **corner_kw)
    )
    if CORNER_RTN:
        A_rtn = MCMCPlots.rtn_corner_map(x_fix, nd)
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
                map_theta=_map(lambda d: A_rtn @ (d - disp_ref)),
                show_batch_mean=SHOW_BATCH_MEAN,
                batch_fixed={k: 0.0 for k in hyp_idx},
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
    sh_map = _map(lambda d: np.concatenate([x_c[7:12] + d[7:12], d[12:] - hyper_loc]))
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
        map_theta=_map(lambda d: derived_quantities(x_c + d[:12], Rb0, ref=ref_der)),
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
            ref_label=MCMCPlots.BATCH_LABEL,  # the SRIF holds sigma_SH at sigma_fix (x = 1)
            realized_label=real_label,
        ),
    )

    spice.kclear()
    dt_total = time.perf_counter() - T0_SCRIPT
    dt_mcmc = getattr(model, "run_wall_s", None)
    dt_valley = getattr(model, "valley_build_s", None) if USE_VALLEY_MAP and not LOAD_CHAIN else None
    print(
        f"\n[Timing] total {dt_total:.0f} s ({dt_total / 3600:.2f} h): batch (fixed-prior SRIF) {dt_batch:.0f} s, "
        + ("" if USE_VALLEY_MAP else f"Stage 2 (expansion point, STMs) {dt_stage2:.0f} s, ")
        + (f"valley map {dt_valley:.0f} s, " if dt_valley is not None else "")
        + "MCMC sampling "
        + (f"{dt_mcmc:.0f} s" if dt_mcmc is not None else "- (LOAD_CHAIN)")
        + f", rest {dt_total - dt_batch - dt_stage2 - (dt_valley or 0.0) - (dt_mcmc or 0.0):.0f} s"
    )
    print(f"\n[Done] Results in {fig_dir}")
