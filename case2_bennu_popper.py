"""
Paper Case 2 (Bennu popper): OSIRIS-REx (SPICE trajectory, as in Case 1) tracks a radio popper
on a low polar orbit about Bennu with Doppler only, built so that the degree-2 gravity
posterior is both informed by the data and non-Gaussian (a crescent in C22-S22).

Paper cases (CASE in the settings)
- "2a": Gaussian priors on C20, C21, S21, C22, S22 + posterior split (GMM) and STM propagation
  past the arc (step 7). Results in results/case2a_bennu_popper_<stamp>/.
- "2b": uniform (box) priors on C20, C21, S21, C22, S22 (SH_PRIOR = "uniform"), no GMM
  propagation. Results in results/case2b_bennu_popper_uniform_<stamp>/.

Geometry
- Bennu: unnormalized degree-2 field of get_CS_unnormalized.bennu_10_10 (R_ref = 0.290 km),
  IAU constant spin of bennu_v17.tpc about utc0 (pole RA 85.459, Dec -60.365 deg, period
  4.296 h, prime meridian W(et0); get_CS_unnormalized.bennu_spin_spice): the body-fixed frame is
  SPICE IAU_BENNU (frame rotations, body +Z = pole, spin +omega).
- Observer: OSIRIS-REx from SPICE (OSIRIS-REX w.r.t. BENNU, J2000, no aberration correction)
  during Detailed Survey, north polar station (2019-03-16T18:00 + 24 h: 5.9-6.7 km from Bennu,
  2.4-3.3 deg from the spin axis, azimuth about the axis drifting by 25 deg).
- Popper: a radio probe without propulsion, released by a spring from a mothercraft hovering at
  the release point. Planned orbit: circular polar orbit of radius ORBIT_RADIUS whose plane
  contains the mean azimuth of OREx about the spin axis (ORBIT_RAAN_DEG = None). DELIVERY = True
  (default) adds the release error, DELIVERY_SIGMA_R / DELIVERY_SIGMA_V per axis (20 m, 1 cm/s),
  drawn with DELIVERY_SEED; a draw that comes within DELIVERY_R_MIN of the center or beyond
  DELIVERY_R_MAX within DELIVERY_CHECK_HOURS is a failed deployment and is redrawn (the scenario
  is conditioned on a probe that survives the arc and the prediction). The delivered orbit is
  inclined, eccentric and off the OREx meridian by a few degrees. DELIVERY = False keeps the exact
  planned orbit (results folder suffix _circular). ARC_HOURS arc, one-way Doppler (range-rate) every DT_OBS_MIN minutes, occulted
  by the sphere of radius R_ref. USE_RANGE adds range.
- Estimated: x0 = [r0, v0, GM, C20, C21, S21, C22, S22] of the popper (12 parameters).

Priors (PRIOR_SET = "mission"): what OSIRIS-REx knew at Detailed Survey
- r0, v0: truth - draw (seed 42) at 100 m and 2 cm/s per axis (release state of the popper).
- GM: 4.892 +- 0.006 m^3/s^2 (0.12 %), the radio-science value of Approach, Preliminary Survey
  and Orbit A (Scheeres et al. 2019, Nat. Astron. 3, 352), 0.26 sigma above the truth (4.8904).
- C20, C22, S22: a priori = the constant-density field of the shape model Bennu2019.obj (2.6 %
  off in C20, 11 % in J22, 3.6 deg in lambda22). sigma 2.5e-3 (C20, 6 %), 1e-3 (C22, S22, half
  of J22): random density variations of 10 % on 50 m scales inside the shape give 2.6e-3 and
  8e-4 (Bennu turned out more uniform: 1.1e-3 and 3e-4).
- C21, S21: a priori 0, sigma 1e-4: Bennu spins about its axis of maximum inertia, so the
  degree-2 field has no C21, S21 in IAU_BENNU up to the tilt of that axis from the pole (1e-4 =
  0.12 deg). The constant-density shape would give C21 = 6e-4, from its 1.4 m center-of-mass offset.
PRIOR_SET = "loose" keeps the priors of the 2026-11-26 runs (a priori = truth - draw; GM 5 %,
C20 50 %, 3e-3 on the others; folder + _loose).

Why this posterior is not Gaussian
The dynamics are invariant under the one-parameter group g_delta (scenario_ISL_SH2.py): rotate
r0, v0 by delta about the pole, (C21, S21) by delta and (C22, S22) by 2 delta; the new orbit is
the old one rotated by delta. An observer on the spin axis cannot see delta, so the data fix
J22 = hypot(C22, S22) and the phase of the popper relative to the long axis but not lambda22:
the posterior is a crescent along the symmetry orbit (scenario_ISL_SH2.py). OREx is 2-3 deg off
the axis, which breaks the symmetry at first order through the transverse terms of the
range-rate. With the popper orbit in the meridian plane of OREx these terms vanish (the motion
along g_delta is normal to the plane that contains OREx, the popper position and its velocity)
and only the 25 deg azimuth drift of OREx and the 2-3 deg tilt are left. The pure g_delta still
costs data chi2 (the [Symmetry] table), but g_delta combined with small changes of the other
parameters is nearly free: the data pin J22 to a few % and lambda22 only to several degrees
(2 lambda22 to ~10-20 deg), and the posterior bends along the symmetry orbit. With the orbit
plane 90 deg away from OREx, lambda22 is known to a few degrees and the posterior is close to a
Gaussian ellipse.

Sampling (as scenario_ISL_SH2.py)
- The STT is evaluated on the slice through x0_ref1 (symmetry chart) and the trajectory rotated
  back by delta: exact in delta for the dynamics for any observer (OREx enters only through
  the measurement of the rotated trajectory). USE_SYMMETRY_CHART = False samples dx directly.
- USE_FLOW_EQUIVARIANCE = True (default) is that propagation. False (results folder suffix
  _noequiv) still samples in the chart, with the same prior and chart Jacobian, but evaluates
  the STT at the full deviation dx = to_deviation(theta) (SymmetryChart.trajectory). The chart
  coordinates hold for any force model; the rotation trick needs equivariant dynamics, so a
  force that breaks the symmetry (SRP, third body) needs False. With the present gravity-only
  dynamics, False gives the plain STT's error along the crescent.
- MCMC in chart coordinates theta (MCMCModelChart); the exact check (nonlinear propagation of
  N_EXACT_CHECK posterior samples) reports the importance-sampling ESS of the surrogate.
- STT_ORDER = 1 (default): the Stage-2 surrogate uses the STMs only; 2 adds the second-order
  STT (results folder suffix _stt2). Stage 1 does not depend on it.
- USE_VALLEY_MAP = True (default False; results folder suffix _valley): a run that needs no
  knowledge of the symmetry. No chart (theta = dx) and no surrogate: the likelihood is exact
  (all the walkers of a half-ensemble propagated in one stacked solve_ivp, MCMCModel.run with
  vectorize=True), and the walkers move in the coordinates of a data-driven valley map
  (MCMCModel.setup_valley_map: profile of the exact posterior along the batch's least-determined
  position direction, the largest eigenvector of the position block of cov1). The walkers start
  about ref1 (no MAP search); shorter step budget (VALLEY_* settings), ~0.2 s per step. The
  symmetry chart only enters the printed diagnostics (data chi2 along g_delta, arc-angle
  spread).
- SH_PRIOR = "uniform" (CASE = "2b") replaces the Gaussian priors of C20, C21, S21, C22, S22 by
  boxes x0_ref +- UNIFORM_HALF_WIDTH prior sigmas (GM, r0, v0 stay Gaussian; results folder
  suffix _uniform). Stage 1 only needs a reference point: it uses Gaussians with the mean and sd
  of the boxes; the MCMC samples the box prior itself.

Pipeline
  1) SPICE: OREx states at the epochs; truth popper orbit, noisy Doppler on the visible epochs.
  2) A priori x0_ref: r0, v0 = truth - prior draw; GM, degree 2 as in Priors.
  3) Stage 1: batch SRIF (BatchLSQ, STMs; BATCH_SOLVER = "ud": Bierman U-D), the MONTE filter
     iteration with step halving on the exact MAP cost, on growing arcs: x0_ref1 = exact MAP
     of the full arc, cov1 = SRIF covariance. The plain MONTE iteration (full corrections, full
     arc) does not converge here, from the a priori nor from the truth: the a priori is very
     wide and far off (see Stage 1 in the main; fig_batch_convergence). Figures of the
     iterations: fig_batch_prefit (pre-fit residuals of the a priori), fig_batch_convergence.
  4) Stage 2: STMs (STT_ORDER = 1) or STTs about x0_ref1; data chi2 along g_delta (exact /
     plain STT / chart STT).
  5) MCMC in chart coordinates; chain saved to chain.npz (LOAD_CHAIN replots a saved run).
  6) Checks (arc angle, Gelman-Rubin, exact importance check), summary table, curvature of the
     degree-2 pairs, figures: geometry, residuals, traces, autocorrelation, corners
     (deviations, RTN, absolute C/S, derived C20 / J22 / lambda22 / phi0, each with and without
     the prior).
  7) Case 2a only (GMM_PROPAGATION): posterior split (GMM) + per-component STM propagation to
     gmm_target_hours (past the arc), checked against an exact Monte Carlo of posterior samples
     (gmm_prediction, the GMM block of extra_ryugu_probe.py): fig_gmm_stm_propagation (+ _rtn),
     fig_gmm_prediction_history.

The degree-2 dynamics and the helpers (gmm_prediction included) are imported from
extra/scenario_ISL_SH2.py, the symmetry chart from SymmetryChart.py.

Units: km, km/s, s.
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import spiceypy as spice
import trimesh
from scipy.integrate import solve_ivp
from scipy.stats import norm, uniform

import MCMCPlots
from BatchLSQ import BatchLSQ
from get_CS_unnormalized import bennu_10_10, bennu_spin_spice
from extra.scenario_ISL_SH2 import (
    Degree2Gravity,
    _Rx_act,
    _Rz_act,
    _Tee,
    derived_quantities,
    gmm_prediction,
    isl_residuals,
    make_bennu_rotation_matrix,
    moments_row,
    numeric_jacobian,
    occultation_mask,
    range_rangerate_and_partials,
)
from STTPropagationND import STTPropagatorND
from SymmetryChart import IdentityChart, MCMCModelChart, SymmetryChart

MCMCPlots.SHOW_FIGS = True  # plt.show() after each figure is saved


# ============================================================
# SPICE
# ============================================================


def load_orex_kernels(kernel_root):
    """Furnish the OREx trajectory kernels, leap seconds, PCK and the Bennu ephemeris."""
    kernel_root = Path(kernel_root)
    kernels = sorted(str(p) for p in (kernel_root / "orex" / "orex_trajectories").iterdir() if p.is_file())
    kernels += [
        str(kernel_root / "naif0012.tls"),
        str(kernel_root / "pck00010.tpc"),
        str(kernel_root / "de424.bsp"),
        str(kernel_root / "bennu_v17.tpc"),
        str(kernel_root / "orex" / "bennu_refdrmc_v1.bsp"),
    ]
    for k in kernels:
        if not Path(k).is_file():
            raise FileNotFoundError(f"Kernel not found: {k}")
        spice.furnsh(k)
    return kernels


def spice_states(target, et0, tau, frame, abcorr, center):
    """States (N, 6) of target w.r.t. center at et0 + tau [km, km/s]."""
    return np.array([spice.spkezr(target, float(et0 + t), frame, abcorr, center)[0] for t in tau], dtype=float)


# ============================================================
# Helpers
# ============================================================


def shape_degree2(path, R):
    """
    Unnormalized C20, C21, S21, C22, S22 of a homogeneous body (closed mesh in km, body-fixed
    frame) about its center of mass, from the second moments J_ij = int x_i x_j dm / M:
    C20 = (J_zz - (J_xx + J_yy) / 2) / R^2, C21 = J_xz / R^2, S21 = J_yz / R^2,
    C22 = (J_xx - J_yy) / (4 R^2), S22 = J_xy / (2 R^2).
    """
    m = trimesh.load(path, force="mesh")
    m.apply_translation(-m.center_mass)
    inertia = m.moment_inertia / m.volume  # unit density, per unit mass
    J = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    return np.array(
        [
            (J[2, 2] - 0.5 * (J[0, 0] + J[1, 1])) / R**2,
            J[0, 2] / R**2,
            J[1, 2] / R**2,
            (J[0, 0] - J[1, 1]) / (4.0 * R**2),
            J[0, 1] / (2.0 * R**2),
        ]
    )


def curvature_metric(a, b):
    """
    Bend of b along a: least squares b = c0 + c1 a + c2 a^2 on standardized samples, returned
    as |c2| * 4 / sd(residual) (the sagitta of the fitted parabola over a = +-2 sd in units of
    the scatter about it). Gaussian samples give ~0 (sampling noise ~0.1); a value above ~1.5
    is a visibly curved pair.
    """
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    A = np.column_stack([np.ones_like(a), a, a * a])
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return abs(c[2]) * 4.0 / np.std(b - A @ c)


# ============================================================
# MAIN SCRIPT
# ============================================================

if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent
    T0_SCRIPT = time.perf_counter()  # [Timing] summary at the end (run.log)

    # --------------------------
    # Settings
    # --------------------------
    # Paper case: "2a" = Gaussian SH priors + GMM propagation, "2b" = uniform SH priors (no GMM)
    CASE = "2a"
    STT_ORDER = 1  # surrogate order: 1 = STMs only, 2 = second-order STTs (on the slice; folder + _stt2)
    USE_SYMMETRY_CHART = True  # False: sample dx with the plain STT (fails along the crescent)
    # True: STT on the slice, trajectory rotated back by delta (needs equivariant dynamics, as
    # here). False: STT at the full deviation to_deviation(theta), still sampled in the chart;
    # for force models that break the symmetry (SRP, third body). Folder + _noequiv; only
    # matters with the symmetry chart.
    USE_FLOW_EQUIVARIANCE = True
    # Chart-free run (folder + _valley; see the docstring): exact likelihood, walkers in valley-map
    # coordinates; USE_SYMMETRY_CHART and STT_ORDER then only set the diagnostics
    USE_VALLEY_MAP = False
    # Stage-1 batch solver: "srif" (square-root information filter, Householder) or "ud"
    # (Bierman U-D, one scalar measurement at a time); same MAP and covariance. "ud" adds
    # "_ud" to the results folder.
    BATCH_SOLVER = "srif"
    # "uniform": boxes on C20, C21, S21, C22, S22 (folder + _uniform); set by CASE
    SH_PRIOR = "uniform" if CASE == "2b" else "gaussian"
    UNIFORM_HALF_WIDTH = 3.0  # box half-width in prior sigmas, centered on the a priori x0_ref
    # Saved chain: every run writes chain.npz into its results folder. Set LOAD_CHAIN to such
    # a file to skip the sampling and redo the diagnostics and figures from it (set CASE to the
    # case of that run).
    LOAD_CHAIN = None  # e.g. "results/case2a_bennu_popper_<stamp>/chain.npz"
    CORNER_RTN = True
    # Mark the posterior mode (MCMCModel.find_map, an optimum, not the best sample) and the
    # batch estimate ref1 on every corner plot.
    SHOW_MAP = True
    SHOW_BATCH_MEAN = True

    # SPICE (as Case 1)
    KERNEL_ROOT = HERE / "data" / "kernels"
    SC_NAME = "OSIRIS-REX"
    CENTER = "BENNU"
    FRAME_I = "J2000"
    ABCORR = "NONE"
    utc0 = "2019-03-16T18:00:00"  # Detailed Survey, north polar station

    # Bennu (unnormalized degree-2 coefficients of the OSIRIS-REx field)
    R_ref = 0.290  # km
    GM_true, C_unn, S_unn = bennu_10_10()
    cs_true = np.array([C_unn[2, 0], C_unn[2, 1], S_unn[2, 1], C_unn[2, 2], S_unn[2, 2]])
    # Pole, spin rate and prime meridian: the IAU model of bennu_v17.tpc about utc0, set after the
    # kernels are loaded (alpha_true, delta_true, omega_true, w0_true)
    SHAPE_PATH = HERE / "data" / "kernels" / "orex" / "bennu_radar_v20.obj"  # orbit scene figure only

    # Popper: planned release state = circular (point-mass speed) orbit in the body-equatorial
    # frame at t = 0
    ORBIT_RADIUS = 0.4  # km
    ORBIT_INC_DEG = 90.0
    ORBIT_RAAN_DEG = None  # None: orbit plane through the mean azimuth of OREx about the axis
    ORBIT_U0_DEG = 0.0  # argument of latitude at t = 0
    # Release error of the probe (no propulsion: the delivered orbit is what the spring gives).
    # False: the probe starts exactly on the planned orbit (folder + _circular).
    DELIVERY = True
    DELIVERY_SIGMA_R = 0.02  # km per axis (20 m: mothercraft navigation at release)
    DELIVERY_SIGMA_V = 1e-5  # km/s per axis (1 cm/s: spring separation speed and direction)
    DELIVERY_SEED = 1
    DELIVERY_CHECK_HOURS = 48.0  # survival window (arc + GMM prediction)
    DELIVERY_R_MIN = 1.05 * R_ref  # km: closer = contact with the ridge / field not valid
    DELIVERY_R_MAX = 2.0  # km: farther = escaping

    # Tracking: one-way Doppler (range-rate) from OREx
    ARC_HOURS = 24.0
    DT_OBS_MIN = 10.0
    USE_RANGE = False  # True: range as well
    sigma_range = 1e-3  # km (1 m; weight 0 unless USE_RANGE)
    sigma_range_rate = 1e-7  # km/s (0.1 mm/s)

    # Prior (1 sigma) on x0 = [r0, v0, GM, C20, C21, S21, C22, S22]. PRIOR_SET = "mission": what
    # OSIRIS-REx knew at Detailed Survey (see Priors in the docstring); "loose": the priors of the
    # 2026-11-26 runs (a priori = truth - draw; GM 5 %, C20 50 %, 3e-3 on the others; folder
    # + _loose)
    PRIOR_SET = "mission"
    sig_prior_r = 0.1  # km
    sig_prior_v = 2e-5  # km/s (2 cm/s)
    if PRIOR_SET == "mission":
        GM_APRIORI = 4.892e-9  # km^3/s^2: Scheeres et al. 2019 (Nat. Astron. 3, 352), +- 0.006 m^3/s^2
        sig_prior_gm = 0.006e-9  # 0.12 %
        SH_APRIORI_SHAPE = HERE / "data" / "shape_models" / "Bennu2019.obj"  # constant density
        # C20, C21, S21, C22, S22: heterogeneity (C20, C22, S22) and principal-axis tilt (C21, S21)
        sig_prior_sh = np.array([2.5e-3, 1e-4, 1e-4, 1e-3, 1e-3])
    elif PRIOR_SET == "loose":
        sig_prior_gm = 0.05 * GM_true  # 5 %
        sig_prior_sh = np.array([0.5 * abs(cs_true[0])] + [3e-3] * 4)  # 50 % of |C20|; 3e-3 > J22
    else:
        raise ValueError(f"PRIOR_SET = {PRIOR_SET!r}: 'mission' or 'loose'")

    # Integration (truth, batch, STTs), as in all the paper cases
    ivp = dict(method="DOP853", rtol=1e-11, atol=1e-14)
    STAGE1_ARCS_H = [2.0, 4.0, 8.0, 16.0, ARC_HOURS]  # batch continuation (see Stage 1)
    STAGE1_ITERS = 40  # max SRIF iterations per arc
    STAGE1_TOL = 1e-3  # converged when every correction is below this many of its sigmas (as MONTE)
    # Also run the plain MONTE iteration (full corrections, no arcs) on the full arc, from the a
    # priori and from the truth, at most STAGE1_MONTE_ITERS iterations: it does not converge
    # (last panel of fig_batch_convergence; a few seconds)
    STAGE1_MONTE_CHECK = True
    STAGE1_MONTE_ITERS = 15

    # MCMC settings (the same in all the paper cases): walkers start from N(MAP, batch
    # covariance) (whitened by the batch covariance in theta, spread 1); at least n_samples
    # steps, then on in blocks of CHECK_EVERY steps until n_steps >= N_TAU x max(tau) (at most
    # MAX_SAMPLES; tau without the stranded walkers); every THIN_BY-th step stored; burn-in
    # 2 x max(tau), thinning 0.5 x min(tau)
    n_walkers = 128
    n_samples = 100000  # minimum
    N_TAU = 50
    CHECK_EVERY = 50000
    MAX_SAMPLES = 1000000
    THIN_BY = 10
    burn_in = None  # None: 2 x max(tau)
    thin = None  # None: 0.5 x min(tau)
    spherical_spread = 1.0  # walker start, whitened by the batch covariance in theta
    SEED_WALKERS = 7
    STRANDED_DLOGP = 100.0  # walkers this far below the ensemble median are left out of tau
    N_EXACT_CHECK = 1000  # posterior samples propagated exactly (importance check)
    # USE_VALLEY_MAP: the exact likelihood costs ~0.2 s per step (128 walkers), so the run is
    # shorter: at least VALLEY_N_SAMPLES steps, then blocks of VALLEY_CHECK_EVERY up to
    # N_TAU x max(tau) or VALLEY_MAX_SAMPLES; valley profile step and stop (build_valley_map)
    VALLEY_N_SAMPLES = 20000
    VALLEY_CHECK_EVERY = 10000
    VALLEY_MAX_SAMPLES = 150000
    VALLEY_DH = 0.2
    VALLEY_DLOGP_STOP = 25.0
    VALLEY_H_MAX = 60.0

    # Posterior split (GMM) + STM propagation past the arc (as extra_ryugu_probe.py); Case 2a
    GMM_PROPAGATION = CASE == "2a"
    gmm_target_hours = 48.0  # [h since utc0]; the arc ends at ARC_HOURS
    # K = 8 (as the Ryugu probe) puts part of the crescent's sag into the mean-motion direction:
    # ~2.5x the Monte Carlo spread at 48 h. K = 32 matches the 1-sigma spread but two thin
    # components still leak the sag into along-track lobes at 48 h (2.6 % of the GMM mass with no
    # Monte Carlo support, 43 vs 6 m along-track for one of them), visible at 3 sigma. K = 64
    # removes them (1.0 %, the Monte Carlo level); K = 128 gains little, ~40 s more than K = 32.
    gmm_n_components = 64
    gmm_select_bic = False  # True: K in 1..12 by BIC
    GMM_FIT_CHART = False  # True: fit in chart coordinates (see gmm_prediction)
    n_mc_prop = 1000  # posterior samples propagated exactly (one stacked solve)
    n_t_prop = 97  # output epochs (every 30 min to 48 h)
    # Nested 1, 2, 3 sigma regions (2-D masses 39.3, 86.5, 98.9 %, as the corner plots) of
    # the GMM and SRIF in fig_gmm_stm_propagation(_rtn); a float draws one region (e.g. 0.99)
    gmm_prob = tuple(1.0 - np.exp(-0.5 * k**2) for k in (1.0, 2.0, 3.0))
    GMM_BATCH = True  # also propagate the batch Gaussian N(0, cov1)
    GMM_RTN = True  # also save the RTN version of fig_gmm_stm_propagation
    GMM_SHOW_MC = True  # grey cloud of the exact Monte Carlo (n_mc_prop samples)
    GMM_SHOW_COMPONENTS = False
    GMM_SHOW_EPOCH = False  # True: also the posterior at the epoch (top row) in fig_gmm_stm_propagation(_rtn)

    # Figures: parameter symbols and display units (km -> m, km/s -> mm/s, km^3/s^2 ->
    # m^3/s^2; rescaled by powers of ten from the batch sigmas after Stage 1)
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
    ]
    PARAM_BASE_SCALE = np.array([1e3] * 3 + [1e6] * 3 + [1e9] + [1.0] * 5)
    PARAM_BASE_UNIT = ["m"] * 3 + ["mm/s"] * 3 + [r"m$^3$/s$^2$"] + [""] * 5
    MCMCPlots.configure(
        PARAM_SYM,
        PARAM_BASE_UNIT,
        PARAM_BASE_SCALE,
        rotation=make_bennu_rotation_matrix,
        body="Bennu",
        target="Popper",
        obs_word="Epoch",
        site_label="Deployment Site",
        resid_labels=("Range", "Range-Rate"),
        fallback_dir=Path.home() / "bennu_figures_fallback",
    )
    # Folder name: case<CASE>_bennu_popper(_uniform)_YYMMDDHHMMSS, e.g.
    # results/case2a_bennu_popper_261122133644 (+ _circular without the release error,
    # + _stt<order> with STT_ORDER > 1, + _plain without the symmetry chart, + _noequiv with
    # USE_FLOW_EQUIVARIANCE = False, + _ud with the U-D batch; USE_VALLEY_MAP: + _valley
    # instead of _stt<order> / _plain / _noequiv)
    fig_dir = MCMCPlots.set_figure_dir(
        HERE
        / "results"
        / (
            f"case{CASE}_bennu_popper"
            + ("_uniform" if SH_PRIOR == "uniform" else "")
            + "_"
            + datetime.now().strftime("%y%m%d%H%M%S")
            + ("" if DELIVERY else "_circular")
            + ("_valley" if USE_VALLEY_MAP else
               (f"_stt{STT_ORDER}" if STT_ORDER > 1 else "") + ("" if USE_SYMMETRY_CHART else "_plain")
               + ("" if USE_FLOW_EQUIVARIANCE or not USE_SYMMETRY_CHART else "_noequiv"))
            + ("_ud" if BATCH_SOLVER == "ud" else "")
            + ("_loose" if PRIOR_SET == "loose" else "")
        )
    )
    # Screen output also goes to run.log in the results folder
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
    # SPICE kernels; Bennu's rotation (R_ib(t) = spice.pxform("J2000", "IAU_BENNU", et0 + t))
    # --------------------------
    print("\n[SPICE] Loading kernels...")
    load_orex_kernels(KERNEL_ROOT)
    et0 = spice.str2et(utc0)
    alpha_true, delta_true, omega_true, w0_true = bennu_spin_spice(et0)
    print(
        f"[SPICE] Bennu pole RA {np.rad2deg(alpha_true):.5f} deg, Dec {np.rad2deg(delta_true):.5f} deg, "
        f"period {2 * np.pi / omega_true / 3600:.6f} h, W(et0) {np.rad2deg(w0_true):.4f} deg"
    )

    # --------------------------
    # Dynamics and propagators
    # --------------------------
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
    M0 = gravity1.M0  # body-equatorial frame (R_ib(0) without the prime meridian angle)
    Rb0 = gravity1.R_ib(0.0)  # R_ib(0): body-fixed frame at t = 0 (for the body longitude phi0)
    pole_i = gravity1.pole

    # --------------------------
    # SPICE: OREx states
    # --------------------------
    print("\n[SPICE] OREx states...")
    tau = np.arange(0.0, ARC_HOURS * 3600.0 + 1e-6, DT_OBS_MIN * 60.0)
    N = tau.size
    tau_dense = np.linspace(0.0, tau[-1], 2001)
    orex_state = spice_states(SC_NAME, et0, tau, FRAME_I, ABCORR, CENTER)
    orex_dense = spice_states(SC_NAME, et0, tau_dense, FRAME_I, ABCORR, CENTER)

    # OREx about the spin axis: distance, angle from the axis, azimuth in the body-equatorial
    # frame at t = 0 (inertial)
    ro_eq = orex_state[:, :3] @ M0.T
    dist_o = np.linalg.norm(ro_eq, axis=1)
    beta_o = np.rad2deg(np.arccos(ro_eq[:, 2] / dist_o))
    az_o = np.arctan2(ro_eq[:, 1], ro_eq[:, 0])
    az_mean = np.arctan2(np.mean(np.sin(az_o)), np.mean(np.cos(az_o)))
    print(
        f"[SPICE] OREx {utc0} + {ARC_HOURS:g} h: {dist_o.min():.2f}-{dist_o.max():.2f} km from Bennu, "
        f"{beta_o.min():.2f}-{beta_o.max():.2f} deg from the spin axis, azimuth "
        f"{np.rad2deg(az_o.min()):.1f} to {np.rad2deg(az_o.max()):.1f} deg (mean {np.rad2deg(az_mean):.1f})"
    )

    # --------------------------
    # Truth: popper initial state, measurements
    # --------------------------
    raan = az_mean if ORBIT_RAAN_DEG is None else np.deg2rad(ORBIT_RAAN_DEG)
    u0 = np.deg2rad(ORBIT_U0_DEG)
    Q_orb = _Rz_act(raan) @ _Rx_act(np.deg2rad(ORBIT_INC_DEG))
    v_circ = np.sqrt(GM_true / ORBIT_RADIUS)
    r0_true = M0.T @ Q_orb @ (ORBIT_RADIUS * np.array([np.cos(u0), np.sin(u0), 0.0]))
    v0_true = M0.T @ Q_orb @ (v_circ * np.array([-np.sin(u0), np.cos(u0), 0.0]))
    x0_true = np.concatenate([r0_true, v0_true, [GM_true], cs_true])

    def body_elements(x):
        """Osculating inclination, node [deg] (body-equatorial frame at t = 0), e, a [km] of x."""
        rb, vb = M0 @ x[:3], M0 @ x[3:6]
        h = np.cross(rb, vb)
        e_vec = np.cross(vb, h) / GM_true - rb / np.linalg.norm(rb)
        a = 1.0 / (2.0 / np.linalg.norm(rb) - vb @ vb / GM_true)
        inc = np.rad2deg(np.arccos(h[2] / np.linalg.norm(h)))
        return inc, np.rad2deg(np.arctan2(h[0], -h[1])), np.linalg.norm(e_vec), a

    if DELIVERY:
        # Spring release without propulsion: draw the release error, redraw failed deployments

        def _contact(t, y):
            return np.linalg.norm(y[:3]) - DELIVERY_R_MIN

        def _escape(t, y):
            return np.linalg.norm(y[:3]) - DELIVERY_R_MAX

        _contact.terminal = _escape.terminal = True
        rng_del = np.random.default_rng(DELIVERY_SEED)
        x0_plan = x0_true.copy()
        for n_draw in range(1, 101):
            dr0 = DELIVERY_SIGMA_R * rng_del.standard_normal(3)
            dv0 = DELIVERY_SIGMA_V * rng_del.standard_normal(3)
            x_try = x0_plan.copy()
            x_try[0:3] += dr0
            x_try[3:6] += dv0
            chk = solve_ivp(
                lambda t, y: gravity1.f_func(*y, t),
                (0.0, DELIVERY_CHECK_HOURS * 3600.0),
                x_try,
                events=(_contact, _escape),
                **ivp,
            )
            if chk.t_events[0].size == 0 and chk.t_events[1].size == 0:
                break
            fate = "contact" if chk.t_events[0].size else "escape"
            print(
                f"[Delivery] draw {n_draw}: |dr| {np.linalg.norm(dr0) * 1e3:.1f} m, |dv| "
                f"{np.linalg.norm(dv0) * 1e5:.2f} cm/s -> {fate} at {chk.t[-1] / 3600:.1f} h, redrawn"
            )
        else:
            raise RuntimeError("[Delivery] no surviving release in 100 draws")
        x0_true = x_try
        r0_true, v0_true = x0_true[0:3], x0_true[3:6]
        i_p, n_p, _, _ = body_elements(x0_plan)
        i_d, n_d, e_d, a_d = body_elements(x0_true)
        print(
            f"[Delivery] seed {DELIVERY_SEED}, draw {n_draw} survives {DELIVERY_CHECK_HOURS:g} h: release "
            f"error dr = {np.round(dr0 * 1e3, 1)} m, dv = {np.round(dv0 * 1e5, 2)} cm/s "
            f"(sigma {DELIVERY_SIGMA_R * 1e3:g} m, {DELIVERY_SIGMA_V * 1e5:g} cm/s per axis)"
        )
        print(
            f"[Delivery] planned: inclination {i_p:.2f} deg, node {n_p:.2f} deg, e 0 | delivered: "
            f"inclination {i_d:.2f} deg, node {n_d:.2f} deg ({(n_d - n_p + 180) % 360 - 180:+.2f} deg "
            f"from the OREx meridian), e {e_d:.3f}, a {a_d:.3f} km (osculating, t = 0)"
        )

    print("\n[Truth] Propagating the popper...")
    sol_true = prop1.propagate_state_only(x0_true, tau, show_progress=False, **ivp)
    x_true = sol_true.y[:12].T
    x_dense = prop1.propagate_state_only(x0_true, tau_dense, show_progress=False, **ivp).y[:12].T
    r_dense = np.linalg.norm(x_dense[:, :3], axis=1)
    vis_mask = occultation_mask(orex_state[:, :3], x_true[:, :3], R_ref)

    print(f"[Truth] GM = {GM_true:.6e} km^3/s^2, (C20, C21, S21, C22, S22) = {cs_true}")
    J22_true = np.hypot(cs_true[3], cs_true[4])
    print(
        f"[Truth] J22 = {J22_true:.4e}, lambda22 = "
        f"{np.rad2deg(0.5 * np.arctan2(cs_true[4], cs_true[3])):.2f} deg"
    )
    if DELIVERY:
        print(
            f"[Truth] popper (delivered): radius {r_dense.min():.3f}-{r_dense.max():.3f} km (R_ref "
            f"{R_ref} km), speed {np.linalg.norm(v0_true) * 1e5:.2f} cm/s (planned {v_circ * 1e5:.2f}), "
            f"period {2 * np.pi * np.sqrt(a_d**3 / GM_true) / 3600:.2f} h (osculating)"
        )
    else:
        print(
            f"[Truth] popper: inclination {ORBIT_INC_DEG:g} deg, node {np.rad2deg(raan):.1f} deg "
            f"({'OREx mean azimuth' if ORBIT_RAAN_DEG is None else 'set'}), radius "
            f"{r_dense.min():.3f}-{r_dense.max():.3f} km (R_ref {R_ref} km), speed {v_circ * 1e5:.2f} cm/s, "
            f"period {2 * np.pi * np.sqrt(ORBIT_RADIUS**3 / GM_true) / 3600:.2f} h"
        )
    print(f"[Truth] {vis_mask.sum()}/{N} epochs visible from OREx")
    if r_dense.min() < 1.05 * R_ref:
        print("[WARNING] The popper orbit comes within 5 % of R_ref (field not valid inside)")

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
    n_visible = int(vis_mask.sum())
    n_meas = int(np.count_nonzero(obs_weights))
    dof = n_meas - 12

    _figure(
        "observation geometry",
        lambda: MCMCPlots.plot_observation_geometry(
            tau, orex_state, x_true, vis_mask, tau_line=tau_dense, sc_line=orex_dense, pt_line=x_dense
        ),
    )
    _figure(
        "orbit scene",
        lambda: MCMCPlots.plot_scene_orbit(
            trimesh.load(SHAPE_PATH, force="mesh", process=False),
            tau,
            x_true,
            vis_mask,
            pt_line=x_dense,
            sc_line=orex_dense,
            alpha=alpha_true,
            delta=delta_true,
            omega=omega_true,
            w0=w0_true,
            observer="OSIRIS-REx",
        ),
    )

    # --------------------------
    # A priori reference and priors
    # --------------------------
    prior_sigma = np.concatenate([[sig_prior_r] * 3, [sig_prior_v] * 3, [sig_prior_gm], sig_prior_sh])
    rng_ref = np.random.default_rng(42)
    x0_ref = x0_true - prior_sigma * rng_ref.standard_normal(12)  # r0, v0 (and all with "loose")
    if PRIOR_SET == "mission":
        cs_shape = shape_degree2(SH_APRIORI_SHAPE, R_ref)
        x0_ref[6] = GM_APRIORI
        x0_ref[7:12] = [cs_shape[0], 0.0, 0.0, cs_shape[3], cs_shape[4]]
        print(
            f"\n[Prior] mission: GM a priori {GM_APRIORI * 1e9:.3f} m^3/s^2; degree 2 of {SH_APRIORI_SHAPE.name} "
            f"at constant density (C21 = S21 = 0): {np.array2string(x0_ref[7:12], precision=4)}"
        )
    print("\n[Prior] sigmas:", prior_sigma)
    print("[Reference] truth - a priori, in prior sigmas:", np.round((x0_true - x0_ref) / prior_sigma, 2))
    # Box priors on the degree-2 coefficients (SH_PRIOR = "uniform"): x0_ref +- UNIFORM_HALF_WIDTH
    # prior sigmas. From here on prior_sigma is the sd of each prior (box: half-width / sqrt 3);
    # Stage 1 uses Gaussians with these means and sds, Stage 2 the boxes (priors_ref1).
    is_unif = np.zeros(12, dtype=bool)
    if SH_PRIOR == "uniform":
        is_unif[7:12] = True
        unif_lo = x0_ref - UNIFORM_HALF_WIDTH * prior_sigma
        unif_hi = x0_ref + UNIFORM_HALF_WIDTH * prior_sigma
        prior_sigma = np.where(is_unif, UNIFORM_HALF_WIDTH / np.sqrt(3.0) * prior_sigma, prior_sigma)
        print(
            f"[Prior] uniform on C20, C21, S21, C22, S22: a priori +- {UNIFORM_HALF_WIDTH:g} sigma; "
            f"sd {prior_sigma[7:12]}"
        )
    elif SH_PRIOR != "gaussian":
        raise ValueError(f"SH_PRIOR = {SH_PRIOR!r}: 'gaussian' or 'uniform'")

    def exact_map_cost_many(X, k=N):
        """Exact MAP cost (chi2 + prior chi2, as BatchLSQ) of absolute states X (n, 12), first k epochs."""
        X = np.atleast_2d(X)
        traj = gravity1.propagate_many(X, tau[:k], **ivp)
        chi2 = np.sum(
            isl_residuals(traj, orex_state[:k], y_obs[: 2 * k], sigma, obs_weights[: 2 * k]) ** 2, axis=-1
        )
        return chi2 + np.sum(((X - x0_ref) / prior_sigma) ** 2, axis=-1)

    def exact_map_cost(X):
        return float(exact_map_cost_many(X)[0])

    # --------------------------
    # Stage 1: batch SRIF (STMs) on growing arcs
    # --------------------------
    # The MONTE filter iteration (BatchLSQ.gn_with_stm: nominal = a priori, a priori fixed, SRIF
    # correction, stop at max |correction| / sigma < STAGE1_TOL, last pass for the covariance)
    # with two additions. The plain iteration does not converge here: the a priori is very wide
    # and far off (100 m and 2 cm/s per axis on a 0.4 km, 9 cm/s orbit; x0_ref is ~130 m and
    # ~5 cm/s from the truth), so the full corrections leave the region where the linearization
    # holds and diverge, from the a priori and from the planned release state alike. The wide
    # prior also leaves lambda22 loose, so the best fit lies on the curved C22-S22 crescent, ~2
    # sigma from the truth: even started at the truth the first full correction leaves the
    # valley (2a: MAP cost 104 -> 9e5). Hence (1) step halving: the correction is halved until it
    # lowers the exact MAP cost (on the full arc, halved corrections alone stall: 2a MAP cost
    # ~5e7), and (2) growing arcs: each arc of STAGE1_ARCS_H starts from the solution of the
    # previous one, with the priors kept centred on x0_ref (full corrections on growing arcs fail
    # at 21 h, even in 15 min increments). STAGE1_MONTE_CHECK reruns the plain iteration for
    # fig_batch_convergence.
    print(f"\n[Stage 1] Batch {BATCH_SOLVER.upper()} (first-order STMs, Gauss-Newton iterations) on growing arcs...")
    x0_ref1 = x0_ref.copy()
    batch_hist = []  # BatchLSQ.history of each arc (batch convergence figure)
    t_batch = time.perf_counter()
    for T_arc in STAGE1_ARCS_H:
        k = int(np.searchsorted(tau, T_arc * 3600.0 + 1e-6))
        print(f"\n[Stage 1] arc 0-{tau[k - 1] / 3600:.1f} h ({int(vis_mask[:k].sum())} visible)")
        batch = BatchLSQ(
            propagator=prop1,
            tau=tau[:k],
            sc_state=orex_state[:k],
            y_obs=y_obs[: 2 * k],
            sigma=sigma,
            obs_weights=obs_weights[: 2 * k],
            measurement=range_rangerate_and_partials,
            rel_dim=6,
        )
        x0_ref1, delta_hat1, cov1 = batch.gn_with_stm(
            x0_ref=x0_ref1,
            priors=[norm(loc=m, scale=s) for m, s in zip(x0_ref - x0_ref1, prior_sigma)],
            max_iter=STAGE1_ITERS,
            tol=STAGE1_TOL,
            rtol=ivp["rtol"],
            atol=ivp["atol"],
            method=ivp["method"],
            verbose=True,
            solver=BATCH_SOLVER,
        )
        batch_hist.append(batch.history)
        print(f"[Stage 1] exact MAP cost on the arc: {exact_map_cost_many(x0_ref1, k)[0]:.6f}")

    dt_batch = time.perf_counter() - t_batch
    print(f"[Timing] batch (Stage 1, all arcs) wall time {dt_batch:.1f} s")
    print(f"[Stage 1] exact MAP cost at ref1: {exact_map_cost(x0_ref1):.6f}")
    sd1 = np.sqrt(np.diag(cov1))
    print("\n[Stage 1] batch sigma:", sd1)
    print("[Stage 1] batch / prior sigma:", np.round(sd1 / prior_sigma, 4))
    print("[Stage 1] (truth - batch) / batch sigma:", np.round((x0_true - x0_ref1) / sd1, 2))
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
    # The plain MONTE iteration on the full arc (no halving, no growing arcs), from the a priori
    # and from the truth, for the last panel of fig_batch_convergence
    monte_checks = []
    if STAGE1_MONTE_CHECK:
        for label, x_start in (("From the A Priori", x0_ref), ("From the Truth", x0_true)):
            print(f"\n[Stage 1] plain MONTE iteration on the full arc, {label.lower()}:")
            batch.gn_with_stm(
                x0_ref=x_start,
                priors=[norm(loc=m, scale=s) for m, s in zip(x0_ref - x_start, prior_sigma)],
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
    # Batch iterations: pre-fit RMS, halvings and largest correction of every arc, and the plain
    # MONTE iteration
    _figure(
        "batch convergence",
        lambda: MCMCPlots.plot_batch_convergence(
            batch_hist,
            arc_hours=[tau[int(np.searchsorted(tau, T * 3600.0 + 1e-6)) - 1] / 3600.0 for T in STAGE1_ARCS_H],
            checks=monte_checks or None,
            tol=STAGE1_TOL,
        ),
    )

    # Display units: a power of ten per parameter so that its batch sigma reads well
    disp_scale, disp_unit = MCMCPlots.auto_param_scales(PARAM_BASE_SCALE, PARAM_BASE_UNIT, sd1)
    MCMCPlots.configure(PARAM_SYM, disp_unit, disp_scale)

    # --------------------------
    # Stage 2: STTs about ref1, symmetry chart
    # --------------------------
    print(f"\n[Stage 2] Propagating ref1 with {'STMs' if STT_ORDER == 1 else f'STTs of order {STT_ORDER}'}...")
    t_stage2 = time.perf_counter()
    sol_ref, stts_ref = prop2.propagate(x0=x0_ref1, t_eval=tau, **ivp)
    dt_stage2 = time.perf_counter() - t_stage2
    print(f"[Stage 2] propagation wall time {dt_stage2:.1f} s")
    stts_ref6 = {k: np.asarray(v)[:, :6] for k, v in stts_ref.items()}  # r, v rows only

    sym = SymmetryChart(x0_ref1, pole_i)  # always used for the diagnostics
    chart = sym if USE_SYMMETRY_CHART and not USE_VALLEY_MAP else IdentityChart(x0_ref1)
    print(
        f"[Chart] {'none (valley map, exact likelihood)' if USE_VALLEY_MAP else 'symmetry chart' if USE_SYMMETRY_CHART else 'identity (plain STT)'}; "
        f"distance of r0 from the spin axis rho_ref = {sym.rho_ref:.4f} km"
    )
    if not USE_FLOW_EQUIVARIANCE and USE_SYMMETRY_CHART and not USE_VALLEY_MAP:
        print("[Chart] surrogate at the full deviation to_deviation(theta) (no flow equivariance)")

    def stt_trajectory(dx):
        """r, v (N, 6) of the deviation dx about ref1 (STT)."""
        return prop2.propagate_deviation(sol_ref, stts_ref6, dx)[1]

    def residuals_normalized(theta):
        """
        Doppler residuals of chart coordinates theta: STT on the slice, rotated back
        (USE_FLOW_EQUIVARIANCE = False: STT at the full deviation dx = to_deviation(theta)).
        """
        x6 = chart.trajectory(theta, stt_trajectory, equivariant=USE_FLOW_EQUIVARIANCE)
        return isl_residuals(x6, orex_state, y_obs, sigma, obs_weights)

    _exact_failed = {}  # failed exact solves (--valley): count, residual width

    def residuals_exact_many(DX):
        """
        Exact Doppler residuals (n, 2N) of deviations DX (n, 12) about ref1 (one stacked solve).

        A failed solve (e.g. a proposal whose trajectory hits the body) is bisected; the rows
        that fail alone get NaN residuals (log p = -inf in log_posterior_batch).
        """
        DX = np.atleast_2d(DX)
        try:
            traj = gravity1.propagate_many(x0_ref1 + DX, tau, **ivp)
        except RuntimeError:
            if DX.shape[0] > 1:
                k = DX.shape[0] // 2
                return np.vstack([residuals_exact_many(DX[:k]), residuals_exact_many(DX[k:])])
            if "n_res" not in _exact_failed:
                _exact_failed["n_res"] = residuals_exact_many(np.zeros((1, 12))).shape[1]
            _exact_failed["n"] = _exact_failed.get("n", 0) + 1
            return np.full((1, _exact_failed["n_res"]), np.nan)
        return isl_residuals(traj, orex_state, y_obs, sigma, obs_weights)

    if USE_VALLEY_MAP:  # no surrogate: theta = dx, exact likelihood

        def residuals_normalized(theta):
            """Exact Doppler residuals of dx = theta (nonlinear propagation)."""
            return residuals_exact_many(theta)[0]

    def chi2_plain_stt(dx):
        return float(np.sum(isl_residuals(stt_trajectory(dx), orex_state, y_obs, sigma, obs_weights) ** 2))

    def chi2_sym_stt(dx):
        theta = sym.from_deviation(dx)
        x6 = sym.rotate(stt_trajectory(sym.slice_deviation(theta)), sym.angle(theta))
        return float(np.sum(isl_residuals(x6, orex_state, y_obs, sigma, obs_weights) ** 2))

    chi2_ref = float(np.sum(residuals_normalized(np.zeros(12)) ** 2))
    print(
        f"[Stage 2] At ref1: chi2_red = {chi2_ref / dof:.3f} (chi2 = {chi2_ref:.2f}, dof = {dof}, "
        f"n_vis = {n_visible})"
    )

    # Near-symmetry: data chi2 along the pure g_delta(ref1) (OREx breaks it; the posterior
    # follows g_delta combined with small changes of the other parameters), exact vs plain STT
    # vs symmetry-reduced STT (exact in delta for the dynamics)
    print("\n[Symmetry] data chi2 - chi2(ref1) at g_delta(ref1):")
    print("   delta [deg]       exact    plain STT   symmetry STT")
    angles = np.deg2rad([-20.0, -10.0, -5.0, 5.0, 10.0, 20.0])
    X_rot = sym.rotate(np.tile(x0_ref1, (angles.size, 1)), angles)
    traj_rot = gravity1.propagate_many(np.vstack([x0_ref1, X_rot]), tau, **ivp)
    chi2_ex = np.sum(isl_residuals(traj_rot, orex_state, y_obs, sigma, obs_weights) ** 2, axis=-1)
    for a, X, c_ex in zip(angles, X_rot, chi2_ex[1:]):
        dx = X - x0_ref1
        print(
            f"   {np.rad2deg(a):+8.1f}   {c_ex - chi2_ex[0]:+11.3e}  {chi2_plain_stt(dx) - chi2_ref:+11.3e}"
            f"  {chi2_sym_stt(dx) - chi2_ref:+11.3e}"
        )

    # Priors on dx about ref1 (centered on the a priori x0_ref)
    priors_ref1 = [norm(loc=-ds, scale=s) for ds, s in zip(x0_ref1 - x0_ref, prior_sigma)]
    for i in np.flatnonzero(is_unif):  # boxes (SH_PRIOR = "uniform")
        priors_ref1[i] = uniform(loc=unif_lo[i] - x0_ref1[i], scale=unif_hi[i] - unif_lo[i])
    true_delta = x0_true - x0_ref1

    # --------------------------
    # MCMC in chart coordinates
    # --------------------------
    print("\n[MCMC] Running in chart coordinates (starting about ref1)...")
    model = MCMCModelChart(
        residuals_func=residuals_normalized,
        initial_params=np.zeros(12),
        param_priors=priors_ref1,
        observed_data=y_obs,
        chart=chart,
    )
    # Whitening: batch covariance mapped to theta (exact Jacobian of the chart at theta = 0)
    J_chart = chart.jacobian_at_ref()
    J_inv = np.linalg.inv(J_chart)
    P_theta = J_inv @ cov1 @ J_inv.T
    model.setup_whitening(cov=0.5 * (P_theta + P_theta.T))
    if USE_VALLEY_MAP:
        # Exact likelihood, vectorized over the walkers; valley map along the batch's
        # least-determined position direction (no symmetry used), profiled on the exact posterior
        # (boxes of 2b: Gaussian stand-ins with their mean and sd; only the map's efficiency
        # depends on them)
        model.residuals_batch = residuals_exact_many
        _, evec_v = np.linalg.eigh(cov1[:3, :3])
        g_valley = np.zeros(12)
        g_valley[:3] = evec_v[:, -1]
        print(f"\n[Valley] direction g = {np.round(evec_v[:, -1], 3)} (position block of cov1)")
        z_chk = np.random.default_rng(3).standard_normal((3, 12))
        r_chk = model.whitened_residuals_batch(z_chk)
        lp_chk = [model.log_prob_whitened(z) + 0.5 * float(r @ r) for z, r in zip(z_chk, r_chk)]
        print(f"[Valley] -log p - |r|^2/2 at 3 points: spread {np.ptp(lp_chk):.2e} (0 for Gaussian priors)")
        if not LOAD_CHAIN:
            model.setup_valley_map(
                g_valley,
                residuals=lambda z: model.whitened_residuals_batch(z[None])[0],
                residuals_batch=model.whitened_residuals_batch,
                dh=VALLEY_DH,
                dlogp_stop=VALLEY_DLOGP_STOP,
                h_max=VALLEY_H_MAX,
            )
            n_samples, CHECK_EVERY, MAX_SAMPLES = VALLEY_N_SAMPLES, VALLEY_CHECK_EVERY, VALLEY_MAX_SAMPLES
    if LOAD_CHAIN:
        model.load_chain(LOAD_CHAIN)  # figures from a saved run (no sampling)
        burn_in, thin = model.burn_in, model.thin
    else:
        np.random.seed(SEED_WALKERS)  # walker start (MCMCModel.run draws from np.random)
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
        model.save_chain(
            fig_dir / "chain.npz",
            **(dict(use_valley_map=np.array(True), likelihood=np.array("exact")) if USE_VALLEY_MAP else {}),
            **({} if USE_FLOW_EQUIVARIANCE or not USE_SYMMETRY_CHART or USE_VALLEY_MAP
               else dict(flow_equivariance=np.array(False))),
            x0_ref1=x0_ref1,
            cov1=cov1,
            x0_true=x0_true,
            x0_ref=x0_ref,
            use_symmetry_chart=np.array(USE_SYMMETRY_CHART),
            stt_order=np.array(STT_ORDER),
            sh_prior=np.array(SH_PRIOR),
            uniform_half_width=np.array(UNIFORM_HALF_WIDTH),
        )

    theta_hat, _ = model.get_estimate_and_covariance()
    chi2_mcmc = float(np.sum(residuals_normalized(theta_hat) ** 2))
    print(f"\n[MCMC] At the MAP sample: chi2_red = {chi2_mcmc / dof:.3f} (chi2 = {chi2_mcmc:.2f}, dof = {dof})")
    model.summary()
    model.print_regression_diagnostics()
    try:
        model.gelman_rubin_diagnostic()
    except Exception as err:
        print(f"[Gelman-Rubin] skipped: {type(err).__name__}: {err}")

    samples_dx = chart.to_deviation(np.asarray(model.samples, dtype=float))
    x_post = x0_ref1 + samples_dx

    # Posterior mode of the plotted density, the one of dx (the log-prior in theta holds the
    # chart Jacobian, taken out here), mapped to dx; on the SH and derived corners its image.
    dx_map = None
    if SHOW_MAP:
        theta_map = model.find_map(
            log_target=lambda th: model.log_posterior(th) - float(chart.log_jacobian(th))
        )
        dx_map = chart.to_deviation(theta_map)

    def _map(f):
        return None if dx_map is None else f(dx_map)

    # --------------------------
    # Checks
    # --------------------------
    # Arc angle about the spin axis: MCMC vs batch (linearized) spread
    g_delta = np.zeros(12)
    g_delta[:3] = sym.e_phi / sym.rho_ref
    sd_delta_batch = np.sqrt(g_delta @ cov1 @ g_delta)
    sd_delta_mcmc = np.std(sym.azimuth(samples_dx))
    print(
        f"\n[Check] arc angle delta: MCMC sigma {np.rad2deg(sd_delta_mcmc):.2f} deg, "
        f"batch (linearized) {np.rad2deg(sd_delta_batch):.2f} deg"
    )

    # Exact check: nonlinear propagation of posterior samples, data chi2 exact vs surrogate
    rng_chk = np.random.default_rng(0)
    idx = rng_chk.choice(samples_dx.shape[0], size=min(N_EXACT_CHECK, samples_dx.shape[0]), replace=False)
    print(f"[Check] Propagating {idx.size} posterior samples exactly...")
    traj = gravity1.propagate_many(x0_ref1 + samples_dx[idx], tau, **ivp)
    c_exact = np.sum(isl_residuals(traj, orex_state, y_obs, sigma, obs_weights) ** 2, axis=-1)
    if USE_VALLEY_MAP:  # the sampled likelihood is the exact one
        c_used = c_exact.copy()
    else:
        c_used = np.array([np.sum(residuals_normalized(model.samples[i]) ** 2) for i in idx])
    c_plain = np.array([chi2_plain_stt(samples_dx[i]) for i in idx])
    for lab, c_s in (("sampled " + ("likelihood (exact)" if USE_VALLEY_MAP else "surrogate"), c_used), ("plain STT", c_plain)):
        dc = c_exact - c_s
        lw = -0.5 * (dc - dc.min())
        w = np.exp(lw - lw.max())
        ess = w.sum() ** 2 / np.sum(w**2)
        print(
            f"[Check] exact - {lab}: ESS {ess:.0f}/{idx.size}, median |dchi2| "
            f"{np.median(np.abs(dc)):.3g}, 90% |dchi2| {np.quantile(np.abs(dc), 0.9):.3g}"
        )

    # Summary: sigmas, skewness and excess kurtosis of every parameter and derived quantity
    print("\n[Summary] dx about ref1 (sigma in internal units; prior / batch / MCMC):")
    names = ["dx0", "dy0", "dz0", "dvx0", "dvy0", "dvz0", "dGM", "dC20", "dC21", "dS21", "dC22", "dS22"]
    for i, nm in enumerate(names):
        print(moments_row(nm, samples_dx[:, i], prior_sigma[i], sd1[i]))

    ref_der = derived_quantities(x0_ref1, Rb0)
    der_post = derived_quantities(x_post, Rb0, ref=ref_der)
    rng_pr = np.random.default_rng(1)
    x_prior = x0_ref + prior_sigma * rng_pr.standard_normal((200_000, 12))
    if is_unif.any():
        x_prior[:, is_unif] = rng_pr.uniform(unif_lo[is_unif], unif_hi[is_unif], (200_000, int(is_unif.sum())))
    der_prior = derived_quantities(x_prior, Rb0, ref=ref_der)
    J_der = numeric_jacobian(lambda x: derived_quantities(x, Rb0, ref=ref_der), x0_ref1, 1e-4 * sd1)
    cov_der = J_der @ cov1 @ J_der.T
    der_true = derived_quantities(x0_true, Rb0, ref=ref_der)
    print("[Summary] derived quantities (angles in rad):")
    for i, nm in enumerate(["C20", "J22", "lambda22", "phi0"]):
        print(moments_row(nm, der_post[:, i], np.std(der_prior[:, i]), np.sqrt(cov_der[i, i])))
    phase = der_post[:, 3] - der_post[:, 2]
    print(
        f"  phi0 - lambda22: MCMC sigma {np.rad2deg(np.std(phase)):.3f} deg "
        f"(lambda22 alone {np.rad2deg(np.std(der_post[:, 2])):.2f} deg)"
    )
    print(
        "[Summary] truth (C20, J22, lambda22 [deg], phi0 [deg]): "
        f"{der_true[0]:.5e}, {der_true[1]:.5e}, {np.rad2deg(der_true[2]):.2f}, {np.rad2deg(der_true[3]):.2f}"
    )
    print(
        "[Summary] MCMC median                            : "
        f"{np.median(der_post[:, 0]):.5e}, {np.median(der_post[:, 1]):.5e}, "
        f"{np.rad2deg(np.median(der_post[:, 2])):.2f}, {np.rad2deg(np.median(der_post[:, 3])):.2f}"
    )

    # Curvature of the degree-2 pairs (absolute coefficients): b bent along a
    sh_names = ["C20", "C21", "S21", "C22", "S22"]
    bends = sorted(
        (
            (curvature_metric(x_post[:, 7 + i], x_post[:, 7 + j]), sh_names[i], sh_names[j])
            for i in range(5)
            for j in range(5)
            if i != j
        ),
        reverse=True,
    )
    print("[Summary] curvature of the C/S pairs (sagitta / scatter over +-2 sd; Gaussian ~0, curved > 1.5):")
    print("  " + ", ".join(f"{b} along {a}: {m:.2f}" for m, a, b in bends[:6]))

    # --------------------------
    # Figures
    # --------------------------
    to_dx = chart.to_deviation
    _figure(
        "post-fit residuals",
        lambda: MCMCPlots.plot_mcmc_residuals(
            model, tau, vis_mask, np.zeros(12), components=[0, 1] if USE_RANGE else [1]
        ),
    )
    _figure(
        "traces",
        lambda: MCMCPlots.plot_mcmc_traces(
            model,
            burn_in,
            true_theta=true_delta,
            batch_theta=np.zeros(12),
            transform=to_dx,
            logp_truth_theta=chart.from_deviation(true_delta),
        ),
    )
    _figure(
        "autocorrelation",
        lambda: MCMCPlots.plot_mcmc_autocorrelation(model, burn_in, thin, transform=to_dx),
    )
    corner_kw = dict(
        true_theta=true_delta,
        batch_mean=np.zeros(12),
        batch_cov=cov1,
        map_theta=_map(lambda d: d),
        show_batch_mean=SHOW_BATCH_MEAN,
    )
    _figure("corner", lambda: MCMCPlots.plot_corner(samples_dx, name="fig_corner", **corner_kw))
    _figure(
        "corner + prior",
        lambda: MCMCPlots.plot_corner(samples_dx, name="fig_corner_prior", prior=priors_ref1, **corner_kw),
    )
    if CORNER_RTN:
        A_rtn = MCMCPlots.rtn_corner_map(x0_ref1, 12)
        rtn_scale, rtn_unit = MCMCPlots.auto_param_scales(
            PARAM_BASE_SCALE, PARAM_BASE_UNIT, np.sqrt(np.diag(A_rtn @ cov1 @ A_rtn.T))
        )
        _figure(
            "corner RTN",
            lambda: MCMCPlots.plot_corner(
                samples_dx @ A_rtn.T,
                true_theta=A_rtn @ true_delta,
                batch_mean=np.zeros(12),
                batch_cov=A_rtn @ cov1 @ A_rtn.T,
                map_theta=_map(lambda d: A_rtn @ d),
                show_batch_mean=SHOW_BATCH_MEAN,
                name="fig_corner_rtn",
                param_sym=MCMCPlots.RTN_SYM + PARAM_SYM[6:],
                param_unit=rtn_unit,
                param_scale=rtn_scale,
            ),
        )

    # Absolute degree-2 coefficients (5 parameters), with and without the prior
    sh_sym = [r"C_{20}", r"C_{21}", r"S_{21}", r"C_{22}", r"S_{22}"]
    sh_scale, sh_unit = MCMCPlots.auto_param_scales(np.ones(5), [""] * 5, sd1[7:12])
    MCMCPlots.configure(sh_sym, sh_unit, sh_scale)
    sh_kw = dict(
        true_theta=x0_true[7:12],
        batch_mean=x0_ref1[7:12],
        batch_cov=cov1[7:12, 7:12],
        map_theta=_map(lambda d: (x0_ref1 + d)[7:12]),
        show_batch_mean=SHOW_BATCH_MEAN,
    )
    _figure("corner SH", lambda: MCMCPlots.plot_corner(x_post[:, 7:12], name="fig_corner_sh2", **sh_kw))
    _figure(
        "corner SH + prior",
        lambda: MCMCPlots.plot_corner(
            x_post[:, 7:12],
            name="fig_corner_sh2_prior",
            prior=[
                uniform(loc=unif_lo[i], scale=unif_hi[i] - unif_lo[i])
                if is_unif[i]
                else norm(loc=x0_ref[i], scale=prior_sigma[i])
                for i in range(7, 12)
            ],
            **sh_kw,
        ),
    )

    # Derived: C20, J22, lambda22, phi0 (angles in degrees)
    der_sym = [r"C_{20}", r"J_{22}", r"\lambda_{22}", r"\varphi_0"]
    der_scale, der_unit = MCMCPlots.auto_param_scales(
        np.array([1.0, 1.0, np.rad2deg(1.0), np.rad2deg(1.0)]),
        ["", "", "deg", "deg"],
        np.sqrt(np.diag(cov_der)),
    )
    MCMCPlots.configure(der_sym, der_unit, der_scale)
    der_kw = dict(
        true_theta=der_true,
        batch_mean=ref_der,
        batch_cov=cov_der,
        map_theta=_map(lambda d: derived_quantities(x0_ref1 + d, Rb0, ref=ref_der)),
        show_batch_mean=SHOW_BATCH_MEAN,
    )
    _figure("corner derived", lambda: MCMCPlots.plot_corner(der_post, name="fig_corner_derived", **der_kw))
    _figure(
        "corner derived + prior",
        lambda: MCMCPlots.plot_corner(der_post, name="fig_corner_derived_prior", prior=der_prior, **der_kw),
    )
    MCMCPlots.configure(PARAM_SYM, disp_unit, disp_scale)  # back to the 12 parameters

    # --------------------------
    # Posterior split (GMM) + STM propagation, checked against an exact Monte Carlo
    # --------------------------
    if GMM_PROPAGATION:
        t_gmm = gmm_target_hours * 3600.0
        utc_gmm = spice.et2utc(et0 + t_gmm, "ISOC", 0).replace("T", " ")
        gmm_prediction(
            samples_dx,
            x0_ref1,
            cov1,
            x0_true,
            prop1,
            gravity1.propagate_many,
            np.linspace(0.0, t_gmm, n_t_prop),
            tau[-1],
            ivp,
            (
                f"Posterior at Epoch ({utc0.replace('T', ' ')} UTC)",
                f"Predicted at {utc_gmm} UTC (+{gmm_target_hours:.2f} h)",
            ),
            n_components=gmm_n_components,
            select_bic=gmm_select_bic,
            n_mc=n_mc_prop,
            prob=gmm_prob,
            batch=GMM_BATCH,
            rtn=GMM_RTN,
            show_mc=GMM_SHOW_MC,
            show_components=GMM_SHOW_COMPONENTS,
            show_epoch=GMM_SHOW_EPOCH,
            r_ref=R_ref,
            chart=sym if GMM_FIT_CHART else None,
            figure=_figure,
        )

    # Wall times of the stages (the MCMC one is also in chain.npz, run_wall_s); the rest is the
    # setup (symbolic derivatives, truth, data), the exact check, the GMM propagation and the
    # figures
    dt_total = time.perf_counter() - T0_SCRIPT
    dt_mcmc = getattr(model, "run_wall_s", None)
    dt_valley = getattr(model, "valley_build_s", None) if USE_VALLEY_MAP and not LOAD_CHAIN else None
    print(
        f"\n[Timing] total {dt_total:.0f} s ({dt_total / 3600:.2f} h): batch {dt_batch:.0f} s, "
        f"Stage 2 {dt_stage2:.0f} s, "
        + (f"valley map {dt_valley:.0f} s, " if dt_valley is not None else "")
        + "MCMC sampling "
        + (f"{dt_mcmc:.0f} s" if dt_mcmc is not None else "- (LOAD_CHAIN)")
        + f", rest {dt_total - dt_batch - dt_stage2 - (dt_valley or 0.0) - (dt_mcmc or 0.0):.0f} s"
    )
    print(f"\n[Done] Results in {fig_dir}")
