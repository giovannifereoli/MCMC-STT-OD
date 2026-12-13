"""
Hierarchical prior scales: a layer of the estimation pipeline (Stage 1 batch SRIF, Stage 2
expansion point and surrogate, MCMC) for parameters whose prior covariance cannot be trusted.

The model. The parameters j of a block of the state (indices idx: e.g. the SH coefficients of
an a-priori gravity field) have the prior

    x_j ~ N(m_j, sigma_g(j)^2),    s_g = ln sigma_g ~ N(loc_g, scale_g^2),

one unknown scale sigma_g per group g of the block, with a Gaussian hyperprior on its log
(centred on the analyst's value: loc_g = ln sigma_fix). The other parameters keep their fixed
priors. The sampler draws (x, s) jointly, so the posterior is marginalized over the scale
instead of conditioned on a guess of it.

What each stage gets from this module:

- Batch (Stage 1 -> Stage 2): variance component estimation (VCE; Koch & Kusche 2002, the usual
  way to weight the prior of SH coefficients in gravity-field determination; the same fixed
  point as MacKay 1992). BatchLSQ.gn_with_vce reruns the SRIF with the prior sd of each group
  re-estimated from the last SRIF (HierarchicalPrior.vce_step),

      sigma_g^2 <- |d_g|^2 / (r_g + (s_g - loc_g) / scale_g^2),   r_g = n_g - tr(P_gg) / sigma_g^2,

  d = x_hat - m on the block, r_g the redundancy (the number of parameters of group g the data
  determine), the second term the hyperprior, until s stops changing. The fixed point s* is a
  stationary point of the linear-Gaussian evidence of s, so no evidence, determinant or search
  is needed. The converged SRIF x_lin = x_hat(s*) is the exact MAP of x given s*: the
  expansion point of the STMs (and the empirical-Bayes estimate).
- Walker start (Stage 2): the joint Gaussian of (x, s) about (x_lin, s*) in closed form from
  the same SRIF (VCEResult.start_covariance): the sensitivity M = dx_hat / ds (implicit
  function theorem on the SRIF normal equations) and Sigma_s, the inverse Hessian of the
  linear-Gaussian evidence of s.
- Parametrization (Stage 2): per parameter, centred (q = x_j - x_lin,j) or non-centred
  (w = (x_j - m_j) / sigma_g) sampling coordinates, set by the caller (HierCoordinates
  ``centred``). VCEResult.centring offers the textbook rule from the same SRIF: centred where
  the data carry more information than the prior (posterior sd < sigma* / sqrt 2), non-centred
  where the prior dominates, which removes Neal's funnel between x_j and sigma_g there
  (Papaspiliopoulos, Roberts & Skold 2007). Paper Case 3 samples all centred, which mixed
  fastest there with emcee (see VCEResult.centring).
- MCMC: HierCoordinates maps the sampled u = [chart state, block coordinates, s] to the
  deviations about x_lin and gives the log-prior of u; HierCoordinates.prior_residuals gives
  the same log-prior as |r|^2 / 2 (least-squares form, for valley profiles and MAP searches);
  MCMCModelHier is the chart MCMC model (SymmetryChart.MCMCModelChart) with that log-prior.
- Linear-Gaussian reference (LinearGaussianHyper): the hyperposterior p(s | y) and the
  conditionals x | s, y in closed form when the measurement model is linear about an SRIF.
  The pipeline does not need it; case3_coverage.py uses it for its realizations, and it checks
  the MCMC hyperposterior of a run.

Classes
-------
HierarchicalPrior
    The hierarchical block (indices, prior mean, groups, hyperprior) and the VCE iteration.
VCEResult
    Converged VCE: expansion point, scale, start covariance and centring rule.
HierCoordinates
    Sampled coordinates u of the hierarchical model, their chart image and log-prior.
MCMCModelHier
    MCMC model in the coordinates u.
LinearGaussianHyper
    Hyperposterior and conditionals of the hierarchical model, linear-Gaussian likelihood.

Layout: the sampled model (HierCoordinates, MCMCModelHier) puts the hierarchical block at the
end of the state, after the n_s = n_x - n_h parameters the chart acts on (paper Case 3:
x = [r0, v0, GM, C20, C21, S21, C22, S22], n_s 7, idx = 7..11). HierarchicalPrior,
BatchLSQ.gn_with_vce and LinearGaussianHyper take any block idx.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from SymmetryChart import MCMCModelChart


class HierarchicalPrior:
    """
    Gaussian prior with unknown scales on a block of the state, and its VCE update.

    Each parameter j of the block has the prior N(mean_j, sigma_g(j)^2), g(j) = group_of[j],
    and each group scale has the hyperprior s_g = ln sigma_g ~ N(hyper_loc_g, hyper_scale_g^2).

    Parameters
    ----------
    idx : array_like of int, shape (n_h,)
        Indices of the hierarchical block in the state vector (n_x entries).
    mean : array_like, shape (n_h,)
        Prior mean m of the block (the a priori, e.g. the a-priori SH coefficients).
    group_of : array_like of int, shape (n_h,)
        Group of each parameter of the block: an index into s, using every group 0 .. G-1.
    hyper_loc : float or array_like, shape (G,)
        Hyperprior mean of s = ln sigma per group (usually ln of the analyst's prior sd).
    hyper_scale : float or array_like, shape (G,)
        Hyperprior sd of s per group (natural-log units; 1.5 lets sigma range over about a
        factor 20 at one sd).

    Attributes
    ----------
    idx, mean, group_of, hyper_loc, hyper_scale : ndarray
        Copies of the arguments (hyper_loc, hyper_scale at least 1-D).
    n : int
        Number of parameters of the block, n_h.
    n_groups : int
        Number of scale groups, G.
    groups : list of ndarray of int
        groups[g]: positions within the block (not state indices) of the parameters of group g.

    Raises
    ------
    ValueError
        If mean or group_of do not match idx in length, hyper_loc and hyper_scale differ in
        length, or group_of does not use exactly the groups 0 .. G-1.
    """

    def __init__(self, idx, mean, group_of, hyper_loc, hyper_scale):
        self.idx = np.asarray(idx, dtype=int).copy()
        self.mean = np.asarray(mean, dtype=float).copy()
        self.group_of = np.asarray(group_of, dtype=int).copy()
        self.hyper_loc = np.atleast_1d(np.asarray(hyper_loc, dtype=float)).copy()
        self.hyper_scale = np.atleast_1d(np.asarray(hyper_scale, dtype=float)).copy()
        self.n = self.idx.size
        self.n_groups = self.hyper_loc.size
        for name, a in (("mean", self.mean), ("group_of", self.group_of)):
            if a.shape != (self.n,):
                raise ValueError(f"{name} has shape {a.shape}; idx has {self.n} entries")
        if self.hyper_scale.shape != (self.n_groups,):
            raise ValueError("hyper_loc and hyper_scale have different lengths")
        if self.group_of.min() < 0 or self.group_of.max() != self.n_groups - 1:
            raise ValueError("group_of must use the groups 0 .. G-1 (G = len(hyper_loc))")
        self.groups = [np.flatnonzero(self.group_of == g) for g in range(self.n_groups)]

    def sd(self, s):
        """
        Prior sd of each parameter of the block.

        Parameters
        ----------
        s : float or array_like, shape (G,)
            Log prior sd of each group, s_g = ln sigma_g.

        Returns
        -------
        ndarray, shape (n_h,)
            sigma_g(j) = exp(s_g(j)) for each parameter j of the block.
        """
        s = np.atleast_1d(np.asarray(s, dtype=float))
        return np.exp(s[self.group_of])

    def log_hyperprior(self, s):
        """
        Log density of the hyperprior, sum over the groups of log N(s_g; hyper_loc_g, hyper_scale_g^2).

        Parameters
        ----------
        s : array_like, shape (..., G)
            Log prior sds; any leading axes.

        Returns
        -------
        ndarray, shape (...)
            Normalized log density (a float array of shape () for one point).
        """
        return np.sum(norm.logpdf(s, self.hyper_loc, self.hyper_scale), axis=-1)

    def vce_step(self, x_hat, P, s):
        """
        One variance component update from a SRIF run with the prior sd exp(s) on the block.

        Parameters
        ----------
        x_hat : ndarray, shape (n_x,)
            SRIF estimate (MAP of the linearized problem) of the full state.
        P : ndarray, shape (n_x, n_x)
            Its covariance.
        s : ndarray, shape (G,)
            Log prior sds the SRIF was run with.

        Returns
        -------
        s_new : ndarray, shape (G,)
            Updated log prior sds,
            s_new_g = ln(|d_g|^2 / max(r_g + (s_g - hyper_loc_g) / hyper_scale_g^2, 1e-3)) / 2,
            d = x_hat[idx] - mean.
        r : ndarray, shape (G,)
            Redundancies r_g = n_g - tr(P_gg) / sigma_g^2: the number of parameters of group g
            the data determine (0: prior only, n_g: data only).

        Notes
        -----
        The floor 1e-3 on the denominator keeps the update finite when the data determine none
        of a group's parameters and the hyperprior term is negative.
        """
        sig2 = np.exp(2.0 * s)
        d = x_hat[self.idx] - self.mean
        r = np.array(
            [ix.size - np.trace(P[np.ix_(self.idx[ix], self.idx[ix])]) / sig2[g] for g, ix in enumerate(self.groups)]
        )
        den = r + (s - self.hyper_loc) / self.hyper_scale**2
        s_new = 0.5 * np.log(np.array([np.sum(d[ix] ** 2) for ix in self.groups]) / np.maximum(den, 1e-3))
        return s_new, r

    def vce(self, srif, x0, P0=None, s0=None, tol=1e-3, max_iter=30, verbose=True):
        """
        Variance component estimation: SRIFs with the prior scale re-estimated until it stops
        changing.

        Each iteration updates s from the last SRIF (vce_step) and, unless converged, reruns
        the SRIF at the new s, started from the last estimate.

        Parameters
        ----------
        srif : callable
            ``srif(s, x_start) -> (x_hat, P)``: the SRIF of the full state with the prior sd
            exp(s_g) on the block (fixed priors elsewhere), started from x_start.
            BatchLSQ.gn_with_vce builds it from BatchLSQ.gn_with_stm.
        x0 : ndarray, shape (n_x,)
            SRIF estimate at s0 (iteration 0; e.g. the Stage-1 SRIF with the fixed prior), or,
            with P0 None, the start of the SRIF computed here at s0.
        P0 : ndarray, shape (n_x, n_x), optional
            Covariance of x0. None: the SRIF at s0 is run here from x0.
        s0 : array_like, shape (G,), optional
            Log prior sds of (x0, P0). Default hyper_loc (the fixed prior of Stage 1).
        tol : float, optional
            Convergence: no ln sigma_g changes by more than tol in an update (1e-3: 0.1 % in
            sigma).
        max_iter : int, optional
            Maximum number of updates.
        verbose : bool, optional
            Print the redundancies and sigma / exp(hyper_loc) of each update.

        Returns
        -------
        VCEResult
            The last s and the SRIF computed with it (when not converged: the last iterate,
            with a warning printed).
        """
        s_k = (self.hyper_loc if s0 is None else np.atleast_1d(np.asarray(s0, dtype=float))).copy()
        n_srif = 0
        if P0 is None:
            x0, P0 = srif(s_k, x0)
            n_srif += 1
        x_k, P_k = x0, P0
        history = []
        converged = False
        for it in range(1, max_iter + 1):
            s_new, r = self.vce_step(x_k, P_k, s_k)
            history.append((s_k.copy(), r, s_new))
            if verbose:
                print(
                    f"[VCE {it:2d}] redundancy {np.array2string(r, precision=3)}, sigma / exp(hyper_loc) "
                    f"{np.array2string(np.exp(s_k - self.hyper_loc), precision=4)} -> "
                    f"{np.array2string(np.exp(s_new - self.hyper_loc), precision=4)}"
                )
            if np.max(np.abs(s_new - s_k)) < tol:
                converged = True
                break
            s_k = s_new
            x_k, P_k = srif(s_k, x_k)
            n_srif += 1
        if not converged:
            print(f"[VCE] no convergence in {max_iter} iterations (last change {np.max(np.abs(s_new - s_k)):.1e})")
        return VCEResult(self, s_k, x_k, P_k, n_srif, converged, history)


@dataclass
class VCEResult:
    """
    Converged variance component estimation (HierarchicalPrior.vce).

    Parameters
    ----------
    prior : HierarchicalPrior
        The hierarchical block the VCE ran on.
    s : ndarray, shape (G,)
        Converged log prior sds s* (the SRIF x, P was computed with them).
    x : ndarray, shape (n_x,)
        SRIF estimate at s*: x_lin, the MAP of x given s* and the expansion point of the STMs.
    P : ndarray, shape (n_x, n_x)
        Its covariance.
    n_srif : int
        Number of SRIFs run by the VCE (not counting a start supplied by the caller).
    converged : bool
        Whether the last update changed no ln sigma_g by more than the tolerance.
    history : list of tuple
        One (s, r, s_new) per update: log sds before, redundancies, log sds after.

    Attributes
    ----------
    M : ndarray, shape (n_x, G)
        Sensitivity dx_hat / ds of the SRIF estimate to the log prior sds, at s*.
    Sigma_s : ndarray, shape (G, G)
        Inverse Hessian of -log p(y | s) p(s) at s* (linear-Gaussian evidence): the Laplace
        covariance of s.

    Notes
    -----
    With d = x - mean on the block, sigma_g^2 = exp(2 s*_g), P_gk the block of P between groups
    g and k, M and Sigma_s are computed on creation from the converged SRIF alone:

        M[:, g] = 2 P[:, idx_g] d_g / sigma_g^2
        H_gk    = 2 delta_gk (|d_g|^2 + tr P_gg) / sigma_g^2
                  - (4 d_g^T P_gk d_k + 2 |P_gk|_F^2) / (sigma_g^2 sigma_k^2) + delta_gk / scale_g^2
        Sigma_s = H^-1

    (implicit function theorem on the normal equations of the SRIF for M, the second derivative
    of the linear-Gaussian log evidence plus the hyperprior for H).
    """

    prior: HierarchicalPrior
    s: np.ndarray
    x: np.ndarray
    P: np.ndarray
    n_srif: int
    converged: bool
    history: list = field(repr=False)

    def __post_init__(self):
        p = self.prior
        sig2 = np.exp(2.0 * self.s)
        d = self.x[p.idx] - p.mean
        self.M = np.column_stack([2.0 * self.P[:, p.idx[ix]] @ d[ix] / sig2[g] for g, ix in enumerate(p.groups)])
        H = np.diag(1.0 / p.hyper_scale**2)
        for g, ig in enumerate(p.groups):
            H[g, g] += 2.0 * (np.sum(d[ig] ** 2) + np.trace(self.P[np.ix_(p.idx[ig], p.idx[ig])])) / sig2[g]
            for k, ik in enumerate(p.groups):
                P_gk = self.P[np.ix_(p.idx[ig], p.idx[ik])]
                H[g, k] -= (4.0 * d[ig] @ P_gk @ d[ik] + 2.0 * np.sum(P_gk**2)) / (sig2[g] * sig2[k])
        self.Sigma_s = np.linalg.inv(H)

    @property
    def redundancy(self):
        """
        Redundancies of the last update.

        Returns
        -------
        ndarray, shape (G,)
            r_g = n_g - tr(P_gg) / sigma_g^2 at the converged scale.
        """
        return self.history[-1][1]

    def start_covariance(self):
        """
        Joint Gaussian covariance of (x, s) about (x_lin, s*), for the walker start.

        Returns
        -------
        ndarray, shape (n_x + G, n_x + G)
            Covariance of d = [x - x_lin, s - s*]:
            [[P + M Sigma_s M^T, M Sigma_s], [Sigma_s M^T, Sigma_s]] (x | s Gaussian with mean
            x_lin + M (s - s*) and covariance P, s ~ N(s*, Sigma_s)).
        """
        n, G = self.x.size, self.s.size
        cov = np.zeros((n + G, n + G))
        cov[:n, :n] = self.P + self.M @ self.Sigma_s @ self.M.T
        cov[:n, n:] = self.M @ self.Sigma_s
        cov[n:, :n] = cov[:n, n:].T
        cov[n:, n:] = self.Sigma_s
        return cov

    def centring(self, threshold=1.0 / math.sqrt(2.0)):
        """
        Centred or non-centred sampling coordinate for each parameter of the block.

        Parameters
        ----------
        threshold : float, optional
            A parameter is centred when its posterior sd in the converged SRIF is below
            threshold * sigma*_g. Default 1/sqrt 2: the data carry more information on it than
            the prior (posterior precision > 2 x prior precision).

        Returns
        -------
        ndarray of bool, shape (n_h,)
            True: centred coordinate (data-dominated); False: non-centred (prior-dominated).
            The ``centred`` argument of HierCoordinates.

        Notes
        -----
        The rule is the textbook one (Papaspiliopoulos, Roberts & Skold 2007), derived for
        samplers that update one parameter at a time. With an ensemble sampler (emcee) it need
        not be the fastest: in paper Case 3 all centred mixed 3 times faster than this rule's
        mix and 6 times faster than all non-centred (tau_max 2763, 8422, 15731 steps), with the
        same posterior, because the data tie the block to the other parameters linearly in the
        centred coordinates and the scale was well determined (sd of ln sigma 0.42).
        """
        p = self.prior
        return np.sqrt(np.diag(self.P)[p.idx]) < threshold * p.sd(self.s)


class HierCoordinates:
    """
    Sampled coordinates u of the hierarchical model, their chart image and the display.

    The state x has n_x = x_ref.size entries: the n_s parameters the chart acts on, then the
    hierarchical block of n_h = c_ap.size parameters (paper Case 3: [r0, v0, GM] and the
    degree-2 field C20..S22, n_s 7; any degree and order with a chart built on that layout,
    e.g. SymmetryChart(x_ref, pole, sh_pairs=sh_layout(3)[1]) for 3x3, n_x = 19).

    u = [theta_state (n_s), c (n_h), s (G)]:

    - theta_state: chart coordinates of the first n_s parameters (theta[0:n_s] of the chart;
      SymmetryChart: the angle delta about the pole is in the position part);
    - c_j, the coordinate of the block parameter C_j (absolute; SH: body frame): centred,
      q_j = C_j - x_ref[n_s + j]; non-centred, w_j = (C_j - C_ap,j) / sigma_g(j);
    - s_g = ln sigma_g of the groups.

    The display d = [dx (n_x), s (G)] holds the deviations about x_ref (dx = chart image, with
    dx[n_s:] = C - x_ref[n_s:]) and s. log|d d / d u| = chart log-Jacobian + sum of s_g(j) over
    the non-centred parameters. All maps take arrays with any leading axes (..., n_x + G).

    Parameters
    ----------
    chart : SymmetryChart or IdentityChart
        Chart about x_ref (theta -> dx). A SymmetryChart's sh_pairs must be the layout of the
        hierarchical block.
    x_ref : array_like, shape (n_x,)
        Reference state: the chart's x_ref (x_lin, the expansion point of the STMs; --valley:
        the fixed-prior SRIF).
    c_ap : array_like, shape (n_h,)
        Prior mean of the block (HierarchicalPrior.mean).
    group_of : array_like of int, shape (n_h,)
        Group (index into s) of each block parameter.
    centred : array_like of bool, shape (n_h,)
        Centred (True) or non-centred (False) coordinate of each block parameter
        (VCEResult.centring).
    state_mean, state_std : array_like, shape (n_s,)
        Mean and sd of the Gaussian priors of dx[0:n_s] (deviations about x_ref).
    hyper_loc, hyper_scale : array_like, shape (G,)
        Gaussian hyperpriors of s.

    Attributes
    ----------
    n_x, n_s, n_sh, n_groups : int
        Sizes of the state, its chart part, the block and s.
    ndim : int
        Number of sampled coordinates, n_x + G.
    c_ref : ndarray, shape (n_h,)
        x_ref on the block (the origin of the centred coordinates).

    Raises
    ------
    ValueError
        If group_of or centred do not have n_h entries, the chart has a different number of
        parameters than x_ref, or state_mean / state_std do not have n_s entries.
    """

    def __init__(self, chart, x_ref, c_ap, group_of, centred, state_mean, state_std, hyper_loc, hyper_scale):
        self.chart = chart
        self.x_ref = np.asarray(x_ref, dtype=float).copy()
        self.n_x = self.x_ref.size
        self.c_ap = np.asarray(c_ap, dtype=float).copy()
        self.n_sh = self.c_ap.size  # hierarchical block
        self.n_s = self.n_x - self.n_sh  # chart (state) part
        self.c_ref = self.x_ref[self.n_s :].copy()
        self.group_of = np.asarray(group_of, dtype=int).copy()
        self.centred = np.asarray(centred, dtype=bool).copy()
        for name, a in (("group_of", self.group_of), ("centred", self.centred)):
            if a.shape != (self.n_sh,):
                raise ValueError(f"{name} has shape {a.shape}; c_ap has {self.n_sh} entries")
        if np.asarray(chart.x_ref).size != self.n_x:
            raise ValueError(f"chart has {np.asarray(chart.x_ref).size} parameters, x_ref {self.n_x}")
        self.state_mean = np.asarray(state_mean, dtype=float).copy()
        self.state_std = np.asarray(state_std, dtype=float).copy()
        if self.state_mean.shape != (self.n_s,) or self.state_std.shape != (self.n_s,):
            raise ValueError(f"state_mean and state_std need shape ({self.n_s},)")
        self.hyper_loc = np.asarray(hyper_loc, dtype=float).copy()
        self.hyper_scale = np.asarray(hyper_scale, dtype=float).copy()
        self.n_groups = self.hyper_loc.size
        self.ndim = self.n_x + self.n_groups
        self._half_ln2pi = 0.5 * math.log(2.0 * math.pi)
        self._state_norm = -float(np.sum(np.log(self.state_std))) - self.n_s * self._half_ln2pi
        self._hyper_norm = -float(np.sum(np.log(self.hyper_scale))) - self.n_groups * self._half_ln2pi

    @classmethod
    def from_prior(cls, chart, x_ref, prior, centred, state_mean, state_std):
        """
        HierCoordinates of a HierarchicalPrior.

        Parameters
        ----------
        chart : SymmetryChart or IdentityChart
            Chart about x_ref.
        x_ref : array_like, shape (n_x,)
            Reference state.
        prior : HierarchicalPrior
            Hierarchical block; it must be the trailing block of the state
            (prior.idx = n_x - n_h .. n_x - 1).
        centred : array_like of bool, shape (n_h,)
            Centred coordinate of each block parameter (VCEResult.centring).
        state_mean, state_std : array_like, shape (n_s,)
            Gaussian priors of dx[0:n_s] about x_ref.

        Returns
        -------
        HierCoordinates

        Raises
        ------
        ValueError
            If the block is not the trailing block of the state.
        """
        n_x = np.asarray(x_ref).size
        if not np.array_equal(prior.idx, np.arange(n_x - prior.n, n_x)):
            raise ValueError("the hierarchical block must be the trailing block of the state")
        return cls(
            chart, x_ref, prior.mean, prior.group_of, centred, state_mean, state_std, prior.hyper_loc, prior.hyper_scale
        )

    def sh_absolute(self, u):
        """
        Absolute block parameters of u.

        Parameters
        ----------
        u : array_like, shape (..., n_x + G)
            Sampled coordinates.

        Returns
        -------
        ndarray, shape (..., n_h)
            C = c_ref + q (centred) or c_ap + sigma_g w (non-centred).
        """
        u = np.asarray(u, dtype=float)
        sig = np.exp(u[..., self.n_x + self.group_of])
        c = u[..., self.n_s : self.n_x]
        return np.where(self.centred, self.c_ref + c, self.c_ap + sig * c)

    def theta(self, u):
        """
        Chart coordinates of u.

        Parameters
        ----------
        u : array_like, shape (..., n_x + G)
            Sampled coordinates.

        Returns
        -------
        ndarray, shape (..., n_x)
            theta[0:n_s] = u[0:n_s]; the block part is the slice deviation R(-delta) C - C_ref
            (SymmetryChart: each SH pair (C_nm, S_nm) rotated by -m delta, the zonals unchanged;
            degree 2: (C21, S21) by -delta, (C22, S22) by -2 delta), so that the chart maps
            theta back to the absolute C of u.
        """
        u = np.asarray(u, dtype=float)
        th = np.zeros(u.shape[:-1] + (self.n_x,))
        th[..., 0 : self.n_s] = u[..., 0 : self.n_s]
        X = np.zeros_like(th)
        X[..., self.n_s :] = self.sh_absolute(u)
        th[..., self.n_s :] = self.chart.rotate(X, -self.chart.angle(th))[..., self.n_s :] - self.c_ref
        return th

    def to_display(self, u):
        """
        Display coordinates of u: deviations about x_ref and s.

        Parameters
        ----------
        u : array_like, shape (..., n_x + G)
            Sampled coordinates.

        Returns
        -------
        ndarray, shape (..., n_x + G)
            d = [dx, s], dx = chart.to_deviation(theta(u)) with dx[n_s:] = C - c_ref exactly.
        """
        u = np.asarray(u, dtype=float)
        dx = self.chart.to_deviation(self.theta(u))
        dx[..., self.n_s :] = self.sh_absolute(u) - self.c_ref
        return np.concatenate([dx, u[..., self.n_x :]], axis=-1)

    def from_display(self, d):
        """
        Inverse of to_display.

        Parameters
        ----------
        d : array_like, shape (..., n_x + G)
            Display coordinates [dx, s].

        Returns
        -------
        ndarray, shape (..., n_x + G)
            Sampled coordinates u.
        """
        d = np.asarray(d, dtype=float)
        dx, s = d[..., : self.n_x], d[..., self.n_x :]
        u = np.empty(d.shape)
        u[..., 0 : self.n_s] = self.chart.from_deviation(dx)[..., 0 : self.n_s]
        C = self.c_ref + dx[..., self.n_s :]
        sig = np.exp(s[..., self.group_of])
        u[..., self.n_s : self.n_x] = np.where(self.centred, C - self.c_ref, (C - self.c_ap) / sig)
        u[..., self.n_x :] = s
        return u

    def log_jacobian_display(self, u):
        """
        Log-Jacobian of the map u -> display d.

        Parameters
        ----------
        u : array_like, shape (..., n_x + G)
            Sampled coordinates.

        Returns
        -------
        ndarray, shape (...)
            log|d d / d u| = chart log-Jacobian + sum of s_g(j) over the non-centred parameters.
        """
        u = np.asarray(u, dtype=float)
        lj = self.chart.log_jacobian(self.theta(u))
        return lj + np.sum(np.where(self.centred, 0.0, u[..., self.n_x + self.group_of]), axis=-1)

    def log_prior(self, u):
        """
        Log-prior density of the sampled coordinates (one point).

        Parameters
        ----------
        u : array_like, shape (n_x + G,)
            Sampled coordinates.

        Returns
        -------
        float
            log N(dx[0:n_s]; state prior) + chart log-Jacobian + per block parameter: centred
            log N(C; C_ap, sigma_g^2) (= -s_g - ln(2 pi)/2 - z^2/2), non-centred log N(w; 0, 1)
            (the Jacobian sigma_g of C(w) cancels the 1/sigma_g of N(C; C_ap, sigma_g^2)), plus
            the hyperpriors of s. -inf outside one period of the chart angle (|delta| >= pi) or
            where the chart is singular.
        """
        u = np.asarray(u, dtype=float)
        th = self.theta(u)
        if abs(float(self.chart.angle(th))) >= np.pi:
            return -np.inf
        lj = float(self.chart.log_jacobian(th))
        if not np.isfinite(lj):
            return -np.inf
        dx = self.chart.to_deviation(th)
        z = (dx[0 : self.n_s] - self.state_mean) / self.state_std
        s = u[self.n_x :]
        sg = s[self.group_of]
        zc = np.where(self.centred, (self.sh_absolute(u) - self.c_ap) / np.exp(sg), u[self.n_s : self.n_x])
        zh = (s - self.hyper_loc) / self.hyper_scale
        lp = (
            self._state_norm
            - 0.5 * float(z @ z)
            + lj
            - self.n_sh * self._half_ln2pi
            - 0.5 * float(zc @ zc)
            - float(np.sum(sg[self.centred]))
            + self._hyper_norm
            - 0.5 * float(zh @ zh)
        )
        return lp if np.isfinite(lp) else -np.inf

    def prior_residuals(self, U, D=None):
        """
        Log-prior of the sampled coordinates in least-squares form.

        Parameters
        ----------
        U : array_like, shape (n, n_x + G) or (n_x + G,)
            Sampled coordinates, one point per row.
        D : ndarray, shape (n, n_x + G), optional
            to_display(U), if already computed.

        Returns
        -------
        ndarray, shape (n, n_s + n_h + G)
            Residuals r with -log prior = |r|^2 / 2 + const: [state prior, block (centred:
            (C - C_ap) / sigma; non-centred: w), (s - loc) / scale + n_c scale], n_c the number
            of centred parameters of each group (their -n_c s term completes the square of the
            hyperprior).

        Notes
        -----
        The chart log-Jacobian is left out: exact with IdentityChart, a small term near the
        reference with SymmetryChart.
        """
        U = np.atleast_2d(U)
        D = self.to_display(U) if D is None else D
        sg = U[:, self.n_x + self.group_of]
        zs = (D[:, : self.n_s] - self.state_mean) / self.state_std
        zc = np.where(self.centred, (self.sh_absolute(U) - self.c_ap) / np.exp(sg), U[:, self.n_s : self.n_x])
        n_c = np.array([np.sum(self.centred & (self.group_of == g)) for g in range(self.n_groups)], dtype=float)
        zh = (U[:, self.n_x :] - self.hyper_loc) / self.hyper_scale + n_c * self.hyper_scale
        return np.hstack([zs, zc, zh])

    def param_priors(self, s_ref):
        """
        Approximate Gaussian priors in u, for MCMCModel.

        MCMCModel uses them for the whitening mean, the least-squares stage of find_map and the
        walker spread without whitening; the log-prior of the sampler is log_prior.

        Parameters
        ----------
        s_ref : float or array_like, shape (G,)
            Log prior sds at which the centred coordinates get their prior sd (e.g. s*).

        Returns
        -------
        list of scipy.stats.norm, length n_x + G
            The state priors; per block parameter centred N(C_ap - C_ref, sigma(s_ref)^2) or
            non-centred N(0, 1); the hyperpriors of s.
        """
        s_ref = np.atleast_1d(np.asarray(s_ref, dtype=float))
        pri = [norm(loc=m, scale=w) for m, w in zip(self.state_mean, self.state_std)]
        for j in range(self.n_sh):
            if self.centred[j]:
                pri.append(norm(loc=self.c_ap[j] - self.c_ref[j], scale=np.exp(s_ref[self.group_of[j]])))
            else:
                pri.append(norm(loc=0.0, scale=1.0))
        return pri + [norm(loc=m, scale=w) for m, w in zip(self.hyper_loc, self.hyper_scale)]


class MCMCModelHier(MCMCModelChart):
    """
    Chart MCMC model whose sampled parameters are the hierarchical coordinates u.

    The log-prior is HierCoordinates.log_prior; param_priors are only approximate Gaussians in
    u (HierCoordinates.param_priors).

    Parameters
    ----------
    residuals_func : callable
        ``residuals_func(u) -> r``: normalized measurement residuals at the sampled coordinates
        u (shape (n_x + G,)); the log-likelihood is -|r|^2 / 2.
    initial_params : array_like, shape (n_x + G,)
        Starting point in u.
    param_priors : sequence of scipy.stats.norm, length n_x + G
        Approximate priors in u (HierCoordinates.param_priors).
    observed_data : array_like
        Measurements (as MCMCModel).
    chart : SymmetryChart or IdentityChart
        The chart of hier.
    hier : HierCoordinates
        Coordinates and log-prior of the hierarchical model.
    """

    def __init__(self, residuals_func, initial_params, param_priors, observed_data, chart, hier):
        self.hier = hier  # before the parent constructor, in case it evaluates the log-prior
        super().__init__(residuals_func, initial_params, param_priors, observed_data, chart)

    def log_prior(self, theta):
        """
        Log-prior of the sampled coordinates.

        Parameters
        ----------
        theta : array_like, shape (n_x + G,)
            Sampled coordinates u.

        Returns
        -------
        float
            HierCoordinates.log_prior(theta).
        """
        return self.hier.log_prior(theta)


class LinearGaussianHyper:
    """
    Hyperposterior p(s | y) and conditionals x | s, y of the hierarchical model with a
    linear-Gaussian likelihood.

    The data information is taken from an SRIF of the full state with independent Gaussian
    priors N(x_ref, sigma_prior^2) (Case 3: the fixed-prior SRIF): posterior covariance cov_b
    about its estimate x_b. The data alone then give the information Ld = cov_b^-1 -
    diag(1 / sigma_prior^2) and the information vector b = -(x_ref - x_b) / sigma_prior^2
    (dx = 0 is the SRIF estimate). The hierarchical prior replaces the SRIF prior on the block
    prior.idx by N(prior.mean, sigma_g(j)^2) and keeps sigma_prior elsewhere.

    Parameters
    ----------
    prior : HierarchicalPrior
        Hierarchical block, its prior mean, groups and hyperprior.
    cov_b : array_like, shape (n_x, n_x)
        SRIF covariance (symmetrized here).
    x_b : array_like, shape (n_x,)
        SRIF estimate.
    x_ref : array_like, shape (n_x,)
        A priori of the SRIF (mean of its priors).
    sigma_prior : array_like, shape (n_x,)
        Prior sds of the SRIF.

    Attributes
    ----------
    n : int
        Number of state parameters n_x.
    sd : ndarray, shape (n_x,)
        SRIF sds, sqrt diag cov_b: the unit of the scaled deviations y = dx / sd.
    Ld : ndarray, shape (n_x, n_x)
        Data information in scaled units.
    b : ndarray, shape (n_x,)
        Data information vector in scaled units.
    mu : ndarray, shape (n_x,)
        Mean of the hierarchical prior, deviation about x_b in scaled units.

    Notes
    -----
    Everything runs in units of the SRIF sds (y = dx / sd). With lam = sd^2 / sigma_h^2
    (sigma_h = sigma_prior outside the block, sigma_g(j) on it), D = diag(lam^-1/2),
    B = I + D Ld D and r = b - Ld mu:

        log p(y | s) = -log|B| / 2 + (D r)^T B^-1 (D r) / 2 + const
        E[y | s]     = mu + D B^-1 D r,   cov[y | s] = D B^-1 D

    (a rearrangement of the usual form without the large canceling terms of a tight prior).
    With a tight SRIF prior Ld is the small difference of two large terms on the block (Case 3:
    the data information is ~1e-3 of the prior's in SRIF-sd units), so a few digits are lost:
    conditional at the SRIF's own scale returns the SRIF to ~1e-10 of its sds.
    """

    def __init__(self, prior, cov_b, x_b, x_ref, sigma_prior):
        cov_b = 0.5 * (np.asarray(cov_b, dtype=float) + np.asarray(cov_b, dtype=float).T)
        sigma_prior = np.asarray(sigma_prior, dtype=float)
        x_b = np.asarray(x_b, dtype=float)
        self.prior = prior
        self.n = x_b.size
        if cov_b.shape != (self.n, self.n) or sigma_prior.shape != (self.n,):
            raise ValueError(f"cov_b and sigma_prior must match x_b ({self.n} parameters)")
        idx = prior.idx
        self.sd = np.sqrt(np.diag(cov_b))
        corr = cov_b / np.outer(self.sd, self.sd)
        mu_b = np.asarray(x_ref, dtype=float) - x_b
        Ld = np.linalg.inv(corr) - np.diag(self.sd**2 / sigma_prior**2)
        self.Ld = 0.5 * (Ld + Ld.T)
        self.b = -(self.sd / sigma_prior**2) * mu_b
        mu = mu_b.copy()
        mu[idx] = prior.mean - x_b[idx]
        self.mu = mu / self.sd
        self.r = self.b - self.Ld @ self.mu
        self._lam_fixed = self.sd**2 / sigma_prior**2  # lam outside the block
        self._sd2_block = self.sd[idx] ** 2

    def _parts(self, s):
        """
        D and B of the Notes at s.

        Parameters
        ----------
        s : array_like, shape (..., G)
            Log prior sds.

        Returns
        -------
        D : ndarray, shape (..., n_x)
        B : ndarray, shape (..., n_x, n_x)
        """
        s = np.asarray(s, dtype=float)
        # Fortran order: the memory layout (hence the summation order of conditional_many, which
        # B's conditioning makes visible at ~1e-7) of the former case3_coverage.py version
        lam = np.empty(s.shape[:-1] + (self.n,), order="F")
        lam[...] = self._lam_fixed
        lam[..., self.prior.idx] = self._sd2_block * np.exp(-2.0 * s[..., self.prior.group_of])
        D = 1.0 / np.sqrt(lam)
        B = np.eye(self.n) + D[..., :, None] * self.Ld * D[..., None, :]
        return D, B

    def log_evidence(self, s):
        """
        Log evidence p(y | s), up to a constant.

        Parameters
        ----------
        s : array_like, shape (..., G)
            Log prior sds.

        Returns
        -------
        ndarray, shape (...)
        """
        D, B = self._parts(s)
        _, logdet = np.linalg.slogdet(B)
        Dr = D * self.r
        v = np.linalg.solve(B, Dr[..., None])[..., 0]
        return -0.5 * logdet + 0.5 * np.sum(Dr * v, axis=-1)

    def log_hyperposterior(self, s):
        """
        Log hyperposterior p(s | y), up to a constant.

        Parameters
        ----------
        s : array_like, shape (..., G)
            Log prior sds.

        Returns
        -------
        ndarray, shape (...)
            log p(y | s) + log p(s).
        """
        return self.log_evidence(s) + self.prior.log_hyperprior(np.asarray(s, dtype=float))

    def data_chi2_change(self, dx):
        """
        Change of the data chi2 from x_b to x_b + dx (linear-Gaussian).

        Parameters
        ----------
        dx : array_like, shape (n_x,)
            Deviation about x_b.

        Returns
        -------
        float
        """
        y = np.asarray(dx, dtype=float) / self.sd
        return float(y @ self.Ld @ y - 2.0 * self.b @ y)

    def conditional(self, s):
        """
        Gaussian conditional x | s, y at one scale.

        Parameters
        ----------
        s : array_like, shape (G,)
            Log prior sds.

        Returns
        -------
        mean : ndarray, shape (n_x,)
            Conditional mean, deviation about x_b.
        cov : ndarray, shape (n_x, n_x)
            Conditional covariance.
        """
        D, B = self._parts(s)
        Binv = np.linalg.inv(B)
        y = self.mu + D * (Binv @ (D * self.r))
        cov_y = D[:, None] * Binv * D[None, :]
        return self.sd * y, cov_y * np.outer(self.sd, self.sd)

    def conditional_many(self, S):
        """
        Gaussian conditionals x | s, y at several scales (conditional at each row of S).

        Parameters
        ----------
        S : array_like, shape (n, G)
            Log prior sds, one scale per row.

        Returns
        -------
        mean : ndarray, shape (n, n_x)
            Conditional means, deviations about x_b.
        cov : ndarray, shape (n, n_x, n_x)
            Conditional covariances.
        """
        D, B = self._parts(np.atleast_2d(S))
        Binv = np.linalg.inv(B)
        y = self.mu + D * np.einsum("nij,nj->ni", Binv, D * self.r)
        cov_y = D[:, :, None] * Binv * D[:, None, :]
        return self.sd * y, cov_y * np.outer(self.sd, self.sd)

    def grid(self, n=97, span=(-5.0, 11.0)):
        """
        Log hyperposterior on a regular grid.

        Parameters
        ----------
        n : int, optional
            Points per group.
        span : tuple of float, optional
            Range of each axis in hyperprior sds about hyper_loc: axis g is
            hyper_loc_g + hyper_scale_g * linspace(span[0], span[1], n).

        Returns
        -------
        axes : list of ndarray, shape (n,)
            Grid axis of each group.
        lp : ndarray, shape (n,) * G
            log p(s | y) up to a constant (1 to 3 groups; the first axis is evaluated one slab
            at a time).

        Raises
        ------
        ValueError
            If there are more than 3 groups.
        """
        axes = [m + w * np.linspace(span[0], span[1], n) for m, w in zip(self.prior.hyper_loc, self.prior.hyper_scale)]
        G = len(axes)
        if not 1 <= G <= 3:
            raise ValueError("grid: 1 to 3 groups expected")
        if G == 1:
            return axes, self.log_hyperposterior(axes[0][:, None])
        lp = np.empty((n,) * G)
        rest = list(np.meshgrid(*axes[1:], indexing="ij"))  # NumPy 2 returns a tuple
        for i, a0 in enumerate(axes[0]):
            S = np.stack([np.full(rest[0].shape, a0)] + rest, axis=-1)
            lp[i] = self.log_hyperposterior(S)
        return axes, lp
