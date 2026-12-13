"""
Stage-1 batch MAP estimate shared by the scenario scripts: iterated batch square-root
information filter (SRIF), or the same batch processed with the U-D covariance factorization.

Measurements are stacked pairs y = [a0, b0, a1, b1, ...] (RA/Dec, or range/range rate), one pair
per epoch of `tau`, with sigmas (sigma_a, sigma_b) and per-row visibility weights. The model is
a function of the relative state x[:, :rel_dim] - sc_state[:, :rel_dim] that returns
(a, b, da/drel, db/drel).

gn_with_stm(...) is the iterated batch of the MONTE filter (MONTE docs, Algorithms > Monte
Filter: "Iteration", "SRI Filter Algorithms"; as rcvo_batch_od.m), with step halving. The nominal
starts at the a priori x0 and the a priori stays fixed (MONTE's constrained nominals). Each pass
integrates the nominal with its STMs, maps the whitened measurement rows to the epoch
(H_k Phi(t_k, t0)) and solves the linearized MAP problem for the correction d,

    min ||r - J d||^2 + ||R0 (d - d0)||^2,   R0 = diag(1 / prior sigma),  d0 = prior mean - delta,

(delta = nominal - x0: the a priori data equation about the current nominal, so the prior is
counted once) with one of two square-root solvers (Bierman 1977; Tapley, Schutz & Born 2004,
ch. 5):

- solver="srif" (default): batch SRIF. The a priori information array [R0 | R0 d0] is updated
  epoch by epoch with Householder triangularizations of [R z; J_k r_k]; then R d = z by back
  substitution and P = R^-1 R^-T.
- solver="ud": the same batch, one scalar measurement at a time, with Bierman's U-D measurement
  update of P = U D U^T from P0 = diag(prior sigma^2). The measurements are mapped to the epoch,
  so there is no time update.

Both work on the raw parameters. Neither forms the normal matrix or truncates small singular
values, so directions whose prior sigmas are many decades apart (0.1 km for r0, 1e-17 for C21)
are all kept without column scaling. The iteration stops when every correction is below tol
(default 1e-3) of its sigma (MONTE: "the deltas no longer change"); a last pass about the final
nominal gives the covariance.

The one departure from MONTE: the new nominal is nominal + d when that lowers the exact MAP cost,
else nominal + d/2, d/4, ... (step halving, Hartley 1961; the direction is always the SRIF one).
halving=False is the plain MONTE iteration (full corrections). In the paper cases the plain
iteration does not converge from the a priori (Case 1 converges, to the other minimum; Cases 2
and 3 diverge, see the README, Stage-1 batch). MONTE's data editing is not done (simulated
Gaussian data). The legacy options make_chart (step in symmetry-chart coordinates) and
rank_cutoff (lstsq singular-value cutoff) are in extra/BatchLSQ_legacy.py.

gn_with_vce(...) is the same batch with hierarchical prior scales (Hierarchical.py): the SRIF is
rerun with the prior sd of a block of parameters re-estimated by variance component estimation
until it stops changing (paper Case 3: the degree-2 SH coefficients).

Each gn_with_stm call leaves its passes in BatchLSQ.history (residuals, MAP cost, correction,
halvings and trial costs at every nominal; read only, the iterations are the same with or without
it) and BatchLSQ.converged, and residuals(x0) gives the whitened residuals of any nominal (e.g.
the pre-fit residuals of the a priori on the full arc): MCMCPlots.plot_batch_convergence and
MCMCPlots.plot_batch_prefit draw them.
"""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import norm


def _prior_moments(priors, n_upd):
    """
    Prior mean and sd of the solve-for deltas.

    Parameters
    ----------
    priors : list of scipy.stats frozen distributions, length n_upd, or None
        Priors of the deltas; None: flat.
    n_upd : int
        Number of solve-for deltas.

    Returns
    -------
    prior_mean, prior_sig : ndarray, shape (n_upd,)
        Means and sds (0 and inf for a flat prior).
    """
    if priors is None:
        return np.zeros(n_upd), np.full(n_upd, np.inf)
    prior_mean = np.array([p.mean() for p in priors], dtype=float)
    prior_sig = np.array([p.std() for p in priors], dtype=float)
    return prior_mean, prior_sig


def _embed_cov(cov_upd, update_idx, n):
    """
    Covariance of the full state from that of the solve-for parameters.

    Parameters
    ----------
    cov_upd : ndarray, shape (n_upd, n_upd)
        Covariance of the solve-for parameters.
    update_idx : ndarray of int, shape (n_upd,)
        Their indices in the state.
    n : int
        Size of the state.

    Returns
    -------
    ndarray, shape (n, n)
        cov_upd on update_idx, inf elsewhere (parameters not solved for).
    """
    cov_full = np.full((n, n), np.inf)
    cov_full[np.ix_(update_idx, update_idx)] = cov_upd
    return cov_full


def srif_solve(R0, z0, J, r, row_blocks=None, rcond=None):
    """
    Batch SRIF: least-squares solution of [R0; J] d ~ [z0; r].

    The information array [R z] starts at [R0 z0] and takes the rows of each block with a
    Householder triangularization (LAPACK geqrf through numpy.linalg.qr), keeping the n x (n+1)
    upper block. R d = z is solved by back substitution, or, with rcond, with the SVD of R
    keeping the singular values above rcond times the largest (minimum-norm solution).

    Parameters
    ----------
    R0 : ndarray, shape (n, n)
        A priori square-root information matrix (zeros: no a priori information).
    z0 : ndarray, shape (n,)
        A priori information vector, R0 d0.
    J, r : ndarray, shapes (m, n), (m,)
        Whitened measurement rows (mapped to the epoch) and residuals.
    row_blocks : list of index arrays, or None
        Rows processed together (one block per epoch); None: all rows in one block.
    rcond : float or None
        Relative singular-value cutoff of the solve (None: full rank).

    Returns
    -------
    d : ndarray, shape (n,)
    P : ndarray, shape (n, n)
        R^-1 R^-T.
    """
    n = R0.shape[0]
    Rz = np.column_stack([R0, z0])
    for rows in [np.arange(len(r))] if row_blocks is None else row_blocks:
        Rz = np.linalg.qr(np.vstack([Rz, np.column_stack([J[rows], r[rows]])]), mode="r")[:n]
    R, z = Rz[:, :n], Rz[:, n]
    if np.any(np.diag(R) == 0.0):
        raise np.linalg.LinAlgError("SRIF: singular information matrix (unobservable parameter with a flat prior)")
    R_inv = solve_triangular(R, np.eye(n))
    if rcond is None:
        return R_inv @ z, R_inv @ R_inv.T
    U, sv, Vt = np.linalg.svd(R)
    keep = sv > rcond * sv[0]
    return Vt[keep].T @ ((U[:, keep].T @ z) / sv[keep]), R_inv @ R_inv.T


def udu_factor(P):
    """
    U D U^T factorization of a symmetric positive definite matrix.

    Parameters
    ----------
    P : array_like, shape (n, n)
        Symmetric positive definite matrix (not modified).

    Returns
    -------
    U : ndarray, shape (n, n)
        Unit upper triangular factor.
    D : ndarray, shape (n,)
        Diagonal factor.
    """
    P = np.array(P, dtype=float)
    n = P.shape[0]
    U, D = np.eye(n), np.zeros(n)
    for j in range(n - 1, -1, -1):
        D[j] = P[j, j]
        U[:j, j] = P[:j, j] / D[j]
        P[:j, :j] -= D[j] * np.outer(U[:j, j], U[:j, j])
    return U, D


def ud_solve(P0, d0, J, r):
    """
    Bierman U-D measurement updates: least-squares solution of the same problem as srif_solve,
    processing the rows of J one at a time (unit-variance scalar measurements).

    Parameters
    ----------
    P0 : ndarray, shape (n,) or (n, n)
        A priori covariance (its diagonal when 1-D: then U = I, D = P0); must be finite.
    d0 : ndarray, shape (n,)
        A priori estimate.
    J, r : ndarray, shapes (m, n), (m,)
        Whitened measurement rows (mapped to the epoch) and residuals.

    Returns
    -------
    d : ndarray, shape (n,)
    P : ndarray, shape (n, n)
        U D U^T.
    """
    n = d0.size
    P0 = np.asarray(P0, dtype=float)
    U, D = (np.eye(n), P0.copy()) if P0.ndim == 1 else udu_factor(P0)
    d = np.array(d0, dtype=float)
    for h, y in zip(J, r):
        if not np.any(h):
            continue
        f = U.T @ h
        v = D * f
        b = np.zeros(n)  # unnormalized gain
        alpha = 1.0  # innovation variance, built up column by column
        for j in range(n):
            alpha_prev, alpha = alpha, alpha + v[j] * f[j]
            D[j] *= alpha_prev / alpha
            u_j = U[:j, j].copy()
            U[:j, j] = u_j - (f[j] / alpha_prev) * b[:j]
            b[:j] += v[j] * u_j
            b[j] = v[j]
        d = d + b * ((y - h @ d) / alpha)
    return d, (U * D) @ U.T


class BatchLSQ:
    """
    Batch MAP estimate of the initial state (and parameters) from one pass of measurements.

    Parameters
    ----------
    propagator : object
        STTPropagatorND-like: ``propagate(x0=x0, t_eval=tau, **kw) -> (sol, stts)``, sol with
        ``status`` and ``y`` (n, N), stts[1] the STMs Phi(t_k, t0) (N, n, n) or flattened.
    tau : ndarray, shape (N,)
        Measurement epochs [s since the initial epoch].
    sc_state : ndarray, shape (N, >= rel_dim)
        Observer state at tau, in the frame of the propagated state.
    y_obs : ndarray, shape (2N,)
        Stacked measurement pairs [a0, b0, a1, b1, ...].
    sigma : tuple of float
        (sigma of the even rows a, sigma of the odd rows b).
    obs_weights : ndarray, shape (2N,)
        Visibility weights of the rows (0: not visible, the epoch is skipped by the SRIF).
    measurement : callable
        ``measurement(rel) -> (a, b, da_drel, db_drel)`` for the relative states rel
        (N, rel_dim); a, b (N,), the partials (N, rel_dim).
    rel_dim : int, optional
        3: line of sight (angles); 6: relative position and velocity (range, range rate).
    wrap : callable or None, optional
        Applied to the even-row residuals (e.g. wrap_to_pi for RA).

    Attributes
    ----------
    w : ndarray, shape (2N,)
        Sigma of each row.
    epoch_rows : list of ndarray
        Row pairs of the epochs with a nonzero weight (the SRIF row blocks).
    n_used : int
        Number of rows with a nonzero weight (the measurements used).
    history : list of dict
        Passes of the last gn_with_stm call (empty before the first), one entry per nominal:
        see gn_with_stm.
    converged : bool
        Whether the last gn_with_stm call met its stop rule (False before the first).
    """

    def __init__(
        self,
        propagator,
        tau,
        sc_state,
        y_obs,
        sigma,
        obs_weights,
        measurement,
        rel_dim=3,
        wrap=None,
    ):
        self.propagator = propagator
        self.tau = tau
        self.sc_state = sc_state
        self.y_obs = y_obs
        self.sigma = tuple(sigma)
        self.obs_weights = obs_weights
        self.measurement = measurement
        self.rel_dim = rel_dim
        self.wrap = wrap

        self.w = np.empty_like(y_obs, dtype=float)
        self.w[0::2] = self.sigma[0]
        self.w[1::2] = self.sigma[1]

        # SRIF row blocks: the two rows of each epoch with a nonzero weight
        w2 = np.asarray(obs_weights, dtype=float).reshape(-1, 2)
        self.epoch_rows = [np.array([2 * k, 2 * k + 1]) for k in np.flatnonzero(np.any(w2 != 0.0, axis=1))]
        self.n_used = int(np.count_nonzero(w2))
        self.history = []
        self.converged = False

    # ------------------------------------------------------------------ model pieces

    def _model(self, x):
        """
        Measurement model at the propagated states.

        Parameters
        ----------
        x : ndarray, shape (N, >= rel_dim)
            Propagated states at tau.

        Returns
        -------
        tuple
            measurement(x[:, :rel_dim] - sc_state[:, :rel_dim]): (a, b, da_drel, db_drel).
        """
        rel = x[:, : self.rel_dim] - self.sc_state[:, : self.rel_dim]
        return self.measurement(rel)

    def _residuals(self, y0, y1):
        """
        Normalized, visibility-weighted residuals.

        Parameters
        ----------
        y0, y1 : ndarray, shape (N,)
            Computed even-row and odd-row measurements.

        Returns
        -------
        ndarray, shape (2N,)
            (y_obs - y) / sigma * obs_weights (even rows through wrap).
        """
        res = np.empty_like(self.y_obs)
        d0 = self.y_obs[0::2] - y0
        res[0::2] = self.wrap(d0) if self.wrap is not None else d0
        res[1::2] = self.y_obs[1::2] - y1
        return res / self.w * self.obs_weights

    def _jacobian(self, dy0, dy1, Phi, update_idx):
        """
        Normalized Jacobian of the measurements with respect to the solve-for deltas at t0.

        Parameters
        ----------
        dy0, dy1 : ndarray, shape (N, rel_dim)
            Partials of the even-row and odd-row measurements with respect to the relative
            state.
        Phi : ndarray, shape (N, n, n)
            STMs Phi(t_k, t0).
        update_idx : ndarray of int, shape (n_upd,)
            Solve-for indices.

        Returns
        -------
        ndarray, shape (2N, n_upd)
            H_k Phi(t_k, t0) per epoch (STM chain rule), divided by sigma and weighted.
        """
        n = Phi.shape[1]
        J = np.zeros((2 * len(self.tau), len(update_idx)), dtype=float)
        for k in range(len(self.tau)):
            Hy = np.zeros((2, n), dtype=float)  # dy_k / dx_k
            Hy[0, : dy0.shape[1]] = dy0[k, :]
            Hy[1, : dy1.shape[1]] = dy1[k, :]
            Hx0 = Hy @ Phi[k]
            J[2 * k : 2 * k + 2, :] = Hx0[:, update_idx]
        J[0::2, :] /= self.sigma[0]
        J[1::2, :] /= self.sigma[1]
        return J * self.obs_weights[:, None]

    def _linearize(self, x0, update_idx, prop_kw):
        """
        Propagate a reference with its STMs and linearize the measurements about it.

        Parameters
        ----------
        x0 : ndarray, shape (n,)
            Reference state at t0.
        update_idx : ndarray of int, shape (n_upd,)
            Solve-for indices.
        prop_kw : dict
            Keyword arguments of propagator.propagate (rtol, atol, method).

        Returns
        -------
        r : ndarray, shape (2N,)
            Whitened residuals.
        J : ndarray, shape (2N, n_upd)
            Whitened Jacobian.

        Raises
        ------
        RuntimeError
            If the propagation fails.
        """
        n = x0.size
        N = len(self.tau)
        sol, stts = self.propagator.propagate(x0=x0, t_eval=self.tau, **prop_kw)
        if sol.status != 0 or sol.y.shape[1] != N:
            raise RuntimeError(f"propagation of the reference failed (status {sol.status}): the iterate diverged")
        x = sol.y[:n, :].T
        Phi = np.asarray(stts[1], dtype=float).reshape(N, n, n)  # Phi(t_k, t0)
        y0, y1, dy0, dy1 = self._model(x)
        return self._residuals(y0, y1), self._jacobian(dy0, dy1, Phi, update_idx)

    def residuals(self, x0, rtol=1e-12, atol=1e-12, method="LSODA"):
        """
        Whitened residuals of a reference, e.g. the pre-fit residuals of the a priori.

        Parameters
        ----------
        x0 : array_like, shape (n,)
            Reference state at t0.
        rtol, atol : float, optional
            Integration tolerances, passed to the propagator.
        method : str, optional
            Integration method, passed to the propagator.

        Returns
        -------
        ndarray, shape (2N,)
            (y_obs - y) / sigma * obs_weights of the propagated x0 (as in gn_with_stm).

        Raises
        ------
        RuntimeError
            If the propagation fails.
        """
        r, _ = self._linearize(np.asarray(x0, dtype=float), np.arange(np.size(x0)), dict(rtol=rtol, atol=atol, method=method))
        return r

    # ------------------------------------------------------------------ Gauss-Newton

    def gn_with_stm(
        self,
        x0_ref,
        priors=None,
        update_idx=None,
        max_iter=20,
        tol=1e-3,
        rtol=1e-12,
        atol=1e-12,
        method="LSODA",
        verbose=True,
        solver="srif",
        halving=True,
        max_halvings=20,
    ):
        """
        Iterated batch SRIF as the MONTE filter iteration, with step halving.

        The nominal starts at x0_ref and the a priori stays fixed: the priors are deltas about
        the initial x0_ref, and each pass gets the a priori data equation about the current
        nominal (MONTE's constrained nominals), so the prior is counted once. Each iteration:

        1. integrate the nominal with its STMs: whitened pre-fit residuals r and partials J at
           t0 (H_k Phi(t_k, t0));
        2. one pass of the a priori data equation R0 (d - d0), d0 = prior mean - (nominal -
           x0_ref), and the measurements, with srif_solve (solver="srif") or ud_solve
           (solver="ud"): correction d, covariance P;
        3. converged when max_i |d_i| / sqrt(P_ii) < tol: d is applied and the loop ends;
        4. new nominal = nominal + d (MONTE's full correction). halving=True: d, d/2, d/4, ...,
           the first that lowers the exact MAP cost (the trial nominal is integrated, and its
           r and J are those of the next pass); no decrease after max_halvings halvings: stop,
           not converged. halving=False: always d (the plain MONTE iteration); an integration
           that fails stops it, not converged.

        A last pass about the final nominal gives the covariance (MONTE: covariance and post-fit
        residuals of the converged nominal); its correction is not applied. MONTE's data editing
        is not done.

        Every nominal is recorded in self.history (reset at each call), a dict per pass: ``it``
        (pass, 1 = the initial x0_ref), ``r`` (whitened pre-fit residuals), ``chi2`` (r @ r),
        ``n_used`` (rows used: chi2 / n_used per measurement), ``cost`` (MAP cost), ``chi2_post``
        (predicted post-fit chi2, ||r - J d||^2), ``step`` (the correction d, update_idx
        entries), ``dsig`` (max |d_i| / sigma_i), ``halvings`` (of the correction taken),
        ``trial_costs`` (MAP cost of each trial nominal, the last one taken; inf: integration
        failed) and ``status``: "step" (taken), "converged" (below tol, taken), "no_decrease"
        or "diverged" (not taken, stop), "final" (the last pass after convergence) or
        "max_iter" (the last pass after max_iter corrections). Recording only reads the
        iterates: the iterations and the results do not depend on it.

        Parameters
        ----------
        x0_ref : array_like, shape (n,)
            Initial nominal (the priors are anchored to it).
        priors : list of scipy.stats.norm, length n_upd, or None, optional
            Priors of the solve-for deltas about the initial x0_ref (only their mean and sd are
            used). None: flat (SRIF only).
        update_idx : array_like of int, optional
            Indices of the solve-for parameters (default: all n).
        max_iter : int, optional
            Maximum number of corrections.
        tol : float, optional
            Converged when every correction is below tol of its sigma (MONTE: the deltas no
            longer change).
        rtol, atol : float, optional
            Integration tolerances, passed to the propagator.
        method : str, optional
            Integration method, passed to the propagator.
        verbose : bool, optional
            Print each pass (pre-fit and predicted post-fit chi2 per measurement, largest
            correction in sigmas, MAP cost) and the halvings.
        solver : {"srif", "ud"}, optional
            Square-root information filter (Householder) or Bierman U-D updates (needs a finite
            prior sd on every solve-for parameter).
        halving : bool, optional
            Halve the correction until the exact MAP cost decreases (default); False: the plain
            MONTE iteration (full corrections).
        max_halvings : int, optional
            Maximum number of halvings of one correction.

        Returns
        -------
        x0_ref1 : ndarray, shape (n,)
            Final nominal (the MAP estimate when converged).
        delta_hat1 : ndarray, shape (n,)
            Sum of the corrections, x0_ref1 - x0_ref.
        cov1 : ndarray, shape (n, n)
            Covariance of the last pass, about x0_ref1; inf outside update_idx.

        Attributes
        ----------
        converged : bool
            Set by the call: the stop rule was met.
        history : list of dict
            Set by the call (see above).

        Raises
        ------
        ValueError
            On an unknown solver or solver "ud" with a flat prior.
        RuntimeError
            If the integration of the initial nominal fails.
        """
        if solver not in ("srif", "ud"):
            raise ValueError(f"solver = {solver!r}: 'srif' or 'ud'")
        x0_ref = np.asarray(x0_ref, dtype=float).copy()
        n = x0_ref.size
        if update_idx is None:
            update_idx = np.arange(n)
        update_idx = np.asarray(update_idx, dtype=int)
        prior_mean, prior_sig = _prior_moments(priors, len(update_idx))
        finite = np.isfinite(prior_sig)
        if solver == "ud" and not np.all(finite):
            raise ValueError("solver = 'ud' needs a finite prior sigma on every solve-for parameter")
        R0 = np.diag(np.where(finite, 1.0 / prior_sig, 0.0))
        prop_kw = dict(rtol=rtol, atol=atol, method=method)
        tag = solver.upper()

        def embed(d_upd):
            d_full = np.zeros(n)
            d_full[update_idx] = d_upd
            return d_full

        def map_cost(r, delta):
            d0 = prior_mean - delta[update_idx]
            return r @ r + np.sum((d0[finite] / prior_sig[finite]) ** 2)

        def one_pass(r, J, delta):
            """Correction d and covariance P about the nominal x0_ref + delta."""
            d0 = np.where(finite, prior_mean - delta[update_idx], 0.0)
            if solver == "srif":
                return srif_solve(R0, R0 @ d0, J, r, self.epoch_rows)
            return ud_solve(prior_sig**2, d0, J, r)

        def record(it, r, J, cost, d, P, status):
            rec = dict(
                it=it,
                r=r.copy(),
                chi2=float(r @ r),
                n_used=self.n_used,
                cost=float(cost),
                chi2_post=float(np.sum((r - J @ d) ** 2)),
                step=np.array(d, dtype=float),
                dsig=float(np.max(np.abs(d) / np.sqrt(np.diag(P)))),
                halvings=0,
                trial_costs=[],
                status=status,
            )
            self.history.append(rec)
            if verbose:
                print(
                    f"[{tag} {'last' if status in ('final', 'max_iter') else f'it {it:02d}'}] pre-fit chi2/N "
                    f"{rec['chi2'] / self.n_used:.4e} | predicted post-fit {rec['chi2_post'] / self.n_used:.4e} | "
                    f"max|corr|/sigma {rec['dsig']:.2e} | MAP cost {cost:.6e}"
                )
            return rec

        self.history = []
        self.converged = False
        delta_total = np.zeros(n)
        r, J = self._linearize(x0_ref, update_idx, prop_kw)
        cost = map_cost(r, delta_total)
        status = "max_iter"
        for it in range(1, max_iter + 1):
            d_upd, cov_upd = one_pass(r, J, delta_total)
            rec = record(it, r, J, cost, d_upd, cov_upd, "step")
            if rec["dsig"] < tol:
                rec["status"] = status = "converged"
                self.converged = True
                x0_ref = x0_ref + embed(d_upd)
                delta_total = delta_total + embed(d_upd)
                r, J = self._linearize(x0_ref, update_idx, prop_kw)
                cost = map_cost(r, delta_total)
                break

            # correction: the full one, or (halving) the first of its halves that lowers the
            # exact MAP cost
            for h in range(max_halvings + 1 if halving else 1):
                d_try = embed(0.5**h * d_upd)
                try:
                    r_try, J_try = self._linearize(x0_ref + d_try, update_idx, prop_kw)
                    cost_try = map_cost(r_try, delta_total + d_try)
                except RuntimeError:
                    r_try, cost_try = None, np.inf
                rec["trial_costs"].append(float(cost_try))
                if cost_try < cost or not halving:
                    break
            else:
                rec["status"] = status = "no_decrease"
                rec["halvings"] = max_halvings
                if verbose:
                    print(f"[{tag}] no MAP-cost decrease along the correction (halved {max_halvings} times): stop")
                break
            rec["halvings"] = h
            if r_try is None:
                rec["status"] = status = "diverged"
                if verbose:
                    print(f"[{tag}] the integration of the new nominal failed: stop")
                break
            if verbose and h > 0:
                print(f"[{tag} it {it:02d}] correction halved {h} time(s): MAP cost {cost_try:.6e}")
            x0_ref, delta_total = x0_ref + d_try, delta_total + d_try
            r, J, cost = r_try, J_try, cost_try

        # last pass about the final nominal (after a stop without a correction, the nominal and
        # its pass are those of the last record)
        if status in ("converged", "max_iter"):
            d_upd, cov_upd = one_pass(r, J, delta_total)
            record(len(self.history) + 1, r, J, cost, d_upd, cov_upd, "final" if self.converged else "max_iter")
        if verbose:
            print(
                f"[{tag}] {'converged' if self.converged else f'NOT converged ({status})'} after "
                f"{sum(rec['status'] in ('step', 'converged') for rec in self.history)} correction(s): MAP cost "
                f"{cost:.6f}, chi2/N {r @ r / self.n_used:.4f}"
            )
        # Post-fit residuals are plotted by the scenario scripts (MCMCPlots.plot_mcmc_residuals),
        # batch and MCMC MAP together; the iterations (self.history) by
        # MCMCPlots.plot_batch_convergence.
        return x0_ref, delta_total, _embed_cov(cov_upd, update_idx, n)

    # ------------------------------------------------------------------ variance components

    def gn_with_vce(
        self,
        hier,
        x_prior,
        sig_prior,
        x_start=None,
        P_start=None,
        s0=None,
        vce_tol=1e-3,
        vce_max_iter=30,
        vce_verbose=True,
        **gn_kwargs,
    ):
        """
        Iterated batch with hierarchical prior scales: variance component estimation
        (Hierarchical.HierarchicalPrior.vce) with gn_with_stm as the SRIF.

        Each SRIF has the independent Gaussian prior N(x_prior, diag(sig^2)) on all parameters,
        sig = sig_prior except on the block hier.idx, where it is hier.sd(s), and starts from
        the last converged SRIF (the first from x_start).

        Parameters
        ----------
        hier : Hierarchical.HierarchicalPrior
            Hierarchical block: indices, prior mean, groups and hyperprior of ln sigma.
        x_prior : array_like, shape (n,)
            Prior mean of the state; on the block it must equal hier.mean.
        sig_prior : array_like, shape (n,)
            Prior sd of the parameters outside the block (the block entries are ignored).
        x_start : array_like, shape (n,), optional
            SRIF estimate at s0 (iteration 0; e.g. the Stage-1 fixed-prior SRIF), or, with
            P_start None, the start of the SRIF run here at s0. Default x_prior.
        P_start : array_like, shape (n, n), optional
            Covariance of x_start. None: the SRIF at s0 is run here.
        s0 : array_like, shape (G,), optional
            Log prior sds of the start. Default hier.hyper_loc.
        vce_tol : float, optional
            Stop when no ln sigma_g changes by more than vce_tol in an update.
        vce_max_iter : int, optional
            Maximum number of updates.
        vce_verbose : bool, optional
            Print each update (redundancies and sigma / exp(hyper_loc)).
        **gn_kwargs
            Passed to every gn_with_stm call (max_iter, tol, rtol, atol, method, solver,
            verbose, ...); not x0_ref or priors, which are set here.

        Returns
        -------
        Hierarchical.VCEResult
            s* (``s``), the SRIF at s* (``x`` = x_lin, the expansion point, and ``P``), the
            sensitivity ``M`` = dx / ds and ``Sigma_s``, with start_covariance() and
            centring() for the MCMC.

        Raises
        ------
        ValueError
            If x_prior on the block differs from hier.mean.
        """
        x_prior = np.asarray(x_prior, dtype=float)
        sig_prior = np.asarray(sig_prior, dtype=float)
        if not np.array_equal(x_prior[hier.idx], hier.mean):
            raise ValueError("x_prior on the block differs from the hierarchical prior mean")

        def srif(s, x_from):
            sig = sig_prior.copy()
            sig[hier.idx] = hier.sd(s)
            x_hat, _, P = self.gn_with_stm(
                x0_ref=x_from, priors=[norm(loc=m, scale=w) for m, w in zip(x_prior - x_from, sig)], **gn_kwargs
            )
            return x_hat, P

        return hier.vce(
            srif,
            x_prior.copy() if x_start is None else np.asarray(x_start, dtype=float),
            P_start,
            s0=s0,
            tol=vce_tol,
            max_iter=vce_max_iter,
            verbose=vce_verbose,
        )
