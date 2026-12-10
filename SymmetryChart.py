"""
Symmetry chart: coordinates adapted to the rotation symmetry of a uniformly spinning body.

g_delta rotates the state about the inertial spin axis p by delta:
    r0, v0      -> R(delta) r0, R(delta) v0,   R(delta) = cos(delta) I + sin(delta) [p]x + (1 - cos(delta)) p p^T
    GM, C_n0    -> unchanged
    (C_nm, S_nm) -> rotated by m delta:  C' + i S' = exp(i m delta) (C + i S)
The dynamics are equivariant, phi_t(g_delta x0) = g_delta phi_t(x0), for any degree/order field
of a body spinning uniformly about the z axis of the field's frame, with no inertially fixed
force (third body, SRP). Only the observer breaks the symmetry, so the posterior is a crescent
along the symmetry orbit, and the chart straightens it (theta = (s, ds), s = arc length along
the orbit).

- SymmetryChart: the chart (any SH layout through sh_pairs; default degree 2, C20..S22 at 7..11).
  The chart coordinates hold for any force model. SymmetryChart.trajectory evaluates a flow
  approximation (STM, STT) on the slice and rotates the result back, which needs equivariant
  dynamics. With equivariant=False it evaluates the flow at the full Cartesian deviation
  instead, for force models that break the symmetry (SRP, third body).
- IdentityChart: the same interface with delta = 0 (theta = dx, plain Cartesian sampling).
- MCMCModelChart: the MCMC sampler whose parameters are chart coordinates theta (log-prior in
  theta with the chart Jacobian, |delta| < pi).
- sh_layout(n_max, m_max): names and (i_C, i_S, m) pairs of an SH block after r0, v0, GM.

Used by case2_bennu_popper.py, Hierarchical.py (Case 3) and the extra/ scripts
(extra/scenario_ISL_SH2.py re-exports these names).
"""

import numpy as np

from MCMC import MCMCModel


def sh_layout(n_max, m_max=None, n_min=2, offset=7):
    """
    Names and rotation pairs of a spherical-harmonic block in the state vector.

    The block is [C_n0, C_n1, S_n1, ..., C_nm, S_nm] for n = n_min..n_max and
    m = 1..min(n, m_max), starting at index `offset` of the state.

    Parameters
    ----------
    n_max : int
        Highest degree.
    m_max : int, optional
        Highest order (default n_max: the full field).
    n_min : int, default 2
        Lowest degree.
    offset : int, default 7
        Index of the first coefficient in the state (7: after r0, v0, GM).

    Returns
    -------
    names : list of str
        Coefficient names in state order, e.g. ["C20", "C21", "S21", "C22", "S22"].
    pairs : tuple of (int, int, int)
        (i_C, i_S, m) per tesseral or sectoral pair: state indices of C_nm and S_nm and the
        order m (the zonals C_n0 are invariant under g_delta and are not listed).

    Examples
    --------
    sh_layout(2) is the degree-2 layout of the scenario scripts: names C20..S22 at 7..11,
    pairs ((8, 9, 1), (10, 11, 2)).
    """
    m_max = n_max if m_max is None else int(m_max)
    names, pairs, i = [], [], int(offset)
    for n in range(int(n_min), int(n_max) + 1):
        names.append(f"C{n}0")
        i += 1
        for m in range(1, min(n, m_max) + 1):
            names += [f"C{n}{m}", f"S{n}{m}"]
            pairs.append((i, i + 1, m))
            i += 2
    return names, tuple(pairs)


DEGREE2_SH_PAIRS = sh_layout(2)[1]  # ((8, 9, 1), (10, 11, 2))


class SymmetryChart:
    """
    Coordinates theta adapted to the rotation symmetry g_delta about the spin axis.

    g_delta rotates r and v by delta about the inertial pole, (C21, S21) by delta and
    (C22, S22) by 2 delta. With e_rho the unit vector from the axis to r_ref, e_phi =
    pole x e_rho and rho_ref the distance of r_ref from the axis:

        s  = theta_pos . e_phi                 (arc length along the symmetry orbit)
        delta = s / rho_ref
        ds = theta with its e_phi position component removed   (deviation on the slice)
        x  = g_delta(x_ref + ds),   dx = x - x_ref

    The slice is the half-plane through the axis and r_ref; the map is one-to-one for
    |delta| < pi and ds.e_rho > -rho_ref, with log|det dx/dtheta| = log(1 + ds.e_rho / rho_ref).
    All methods work on arrays with any leading axes (..., n), n = x_ref.size (12 by default).

    Any degree and order: g_delta rotates each pair (C_nm, S_nm) by m delta,
        C' = C cos(m delta) - S sin(m delta),   S' = C sin(m delta) + S cos(m delta),
    whatever n (the zonals C_n0 are invariant). The pairs come from sh_pairs (e.g.
    sh_layout(3)[1] for a 3x3 field after r0, v0, GM: 19 parameters). The dynamics are
    equivariant, phi_t(g_delta x0) = g_delta phi_t(x0), for a body spinning uniformly about the
    z axis of the field's frame with no inertially fixed force (third body, SRP). The rotations
    are orthogonal, so log|det dx/dtheta| is the position term above for any layout.

    Parameters
    ----------
    x_ref : array_like, shape (n,)
        Reference state (the batch solution x0_ref1): r0, v0, GM, then the SH block.
    pole : array_like, shape (3,)
        Inertial spin axis.
    sh_pairs : sequence of (i_C, i_S, m), optional
        Indices of each (C_nm, S_nm) pair in the state and its order m >= 1. Default: the
        degree-2 layout DEGREE2_SH_PAIRS = ((8, 9, 1), (10, 11, 2)). The pairs are rotated in
        arrays with at least max index + 1 columns; shorter arrays (r, v only) rotate r and v.

    Attributes
    ----------
    pole : ndarray, shape (3,)
        Unit spin axis.
    rho_ref : float
        Distance of r_ref from the spin axis.
    e_rho, e_phi : ndarray, shape (3,)
        Unit vectors from the axis to r_ref and along the symmetry orbit (pole x e_rho).
    n_sh_full : int
        Width of the arrays that carry the SH block (max pair index + 1).

    Raises
    ------
    ValueError
        If an order m is below 1, the pair indices repeat or fall before index 7, or x_ref does
        not match the layout.
    """

    def __init__(self, x_ref, pole, sh_pairs=None):
        self.x_ref = np.asarray(x_ref, dtype=float).copy()
        self.pole = np.asarray(pole, dtype=float) / np.linalg.norm(pole)
        pairs = DEGREE2_SH_PAIRS if sh_pairs is None else sh_pairs
        self.sh_pairs = tuple((int(a), int(b), int(m)) for a, b, m in pairs)
        if any(m < 1 for _, _, m in self.sh_pairs):
            raise ValueError("sh_pairs: order m must be >= 1 (zonals are invariant, leave them out)")
        idx = [i for a, b, _ in self.sh_pairs for i in (a, b)]
        if len(set(idx)) != len(idx) or any(i < 7 for i in idx):
            raise ValueError("sh_pairs: indices must be distinct and >= 7 (after r0, v0, GM)")
        self.n_sh_full = 1 + max(idx) if idx else 0  # arrays this wide carry the SH block
        if sh_pairs is not None and self.x_ref.size < self.n_sh_full:
            raise ValueError(f"x_ref has {self.x_ref.size} entries, sh_pairs needs {self.n_sh_full}")
        if sh_pairs is None and self.x_ref.size > self.n_sh_full:  # default = degree 2 only
            raise ValueError(f"x_ref has {self.x_ref.size} entries: pass sh_pairs (e.g. sh_layout(n)[1])")
        r = self.x_ref[:3]
        r_perp = r - (r @ self.pole) * self.pole
        self.rho_ref = float(np.linalg.norm(r_perp))
        self.e_rho = r_perp / self.rho_ref
        self.e_phi = np.cross(self.pole, self.e_rho)

    def _rot3(self, v, c, s):
        """
        Rodrigues rotation about the pole.

        Parameters
        ----------
        v : ndarray, shape (..., 3)
            Vectors.
        c, s : ndarray, shape (...)
            Cosine and sine of the rotation angle.

        Returns
        -------
        ndarray, shape (..., 3)
            R(angle) v.
        """
        p = self.pole
        return v * c[..., None] + np.cross(p, v) * s[..., None] + p * ((v @ p) * (1.0 - c))[..., None]

    def _carries_sh(self, X):
        """
        Whether states carry the SH block.

        Parameters
        ----------
        X : ndarray, shape (..., k)
            States.

        Returns
        -------
        bool
            True when the chart has SH pairs and k >= n_sh_full.
        """
        return bool(self.sh_pairs) and X.shape[-1] >= self.n_sh_full

    def rotate(self, X, ang):
        """
        Apply the symmetry g_ang to states.

        Parameters
        ----------
        X : array_like, shape (..., n) or (..., 6)
            States (absolute; or r, v only).
        ang : float or array_like, shape (...)
            Rotation angle about the pole [rad], broadcast against X.shape[:-1].

        Returns
        -------
        ndarray, shape of X
            r and v rotated by ang; if X carries the SH block, each (C_nm, S_nm) pair rotated by
            m ang; GM and the zonals unchanged.
        """
        X = np.asarray(X, dtype=float)
        ang = np.broadcast_to(np.asarray(ang, dtype=float), X.shape[:-1])
        c, s = np.cos(ang), np.sin(ang)
        out = X.copy()
        out[..., 0:3] = self._rot3(X[..., 0:3], c, s)
        out[..., 3:6] = self._rot3(X[..., 3:6], c, s)
        if self._carries_sh(X):
            cs_m = {1: (c, s)}
            for iC, iS, m in self.sh_pairs:
                if m not in cs_m:
                    cs_m[m] = (np.cos(float(m) * ang), np.sin(float(m) * ang))
                cm, sm = cs_m[m]
                out[..., iC] = cm * X[..., iC] - sm * X[..., iS]
                out[..., iS] = sm * X[..., iC] + cm * X[..., iS]
        return out

    def angle(self, theta):
        """
        Rotation angle of chart coordinates.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (...)
            delta = theta[..., :3] . e_phi / rho_ref [rad].
        """
        return (np.asarray(theta, dtype=float)[..., :3] @ self.e_phi) / self.rho_ref

    def slice_deviation(self, theta):
        """
        Deviation on the slice.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (..., n)
            ds: theta with its e_phi position component removed.
        """
        ds = np.array(theta, dtype=float)
        ds[..., :3] -= (ds[..., :3] @ self.e_phi)[..., None] * self.e_phi
        return ds

    def to_deviation(self, theta):
        """
        Cartesian deviation of chart coordinates.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (..., n)
            dx = g_delta(x_ref + ds) - x_ref (delta = angle(theta), ds = slice_deviation(theta)).
        """
        return self.rotate(self.x_ref + self.slice_deviation(theta), self.angle(theta)) - self.x_ref

    def trajectory(self, theta, flow, equivariant=True):
        """
        Trajectory of chart coordinates through a flow approximation about x_ref.

        Two uses of the chart are kept apart here. The chart coordinates (to_deviation,
        log_jacobian) hold for any force model. Propagating on the slice and rotating back
        holds only when the flow is equivariant, phi_t(g_delta x0) = g_delta phi_t(x0)
        (uniform spin about the field's z axis, no inertially fixed force such as SRP or a
        third body).

        Parameters
        ----------
        theta : array_like, shape (n,)
            Chart coordinates.
        flow : callable
            flow(dx) -> ndarray, shape (N, 6): r, v at N epochs for the deviation dx (n,)
            about x_ref, e.g. an STM or STT expansion about the reference trajectory.
        equivariant : bool, default True
            True: flow on the slice, then rotated back, g_delta[flow(ds)] (delta =
            angle(theta), ds = slice_deviation(theta)). Exact in delta, so the expansion only
            has to cover ds. False: flow at the full Cartesian deviation,
            flow(to_deviation(theta)). This is valid for any force model, but the expansion
            has to cover the arc of the symmetry orbit as well.

        Returns
        -------
        ndarray, shape (N, 6)
            r, v at the N epochs (inertial).
        """
        if equivariant:
            return self.rotate(flow(self.slice_deviation(theta)), self.angle(theta))
        return flow(self.to_deviation(theta))

    def from_deviation(self, dx):
        """
        Chart coordinates of a Cartesian deviation (inverse of to_deviation).

        Parameters
        ----------
        dx : array_like, shape (..., n)
            Deviations about x_ref.

        Returns
        -------
        ndarray, shape (..., n)
            theta; delta is the azimuth of r about the pole, measured from r_ref (|delta| <= pi).
        """
        x = self.x_ref + np.asarray(dx, dtype=float)
        ang = np.arctan2(x[..., :3] @ self.e_phi, x[..., :3] @ self.e_rho)
        theta = self.rotate(x, -ang) - self.x_ref
        theta[..., :3] += (ang * self.rho_ref)[..., None] * self.e_phi
        return theta

    def azimuth(self, dx):
        """
        Rotation angle of a Cartesian deviation (the angle part of from_deviation).

        Parameters
        ----------
        dx : array_like, shape (..., n)
            Deviations about x_ref.

        Returns
        -------
        ndarray, shape (...)
            Azimuth delta of x_ref + dx about the pole, from r_ref [rad].
        """
        x = self.x_ref + np.asarray(dx, dtype=float)
        return np.arctan2(x[..., :3] @ self.e_phi, x[..., :3] @ self.e_rho)

    def log_jacobian(self, theta):
        """
        Log-Jacobian of the chart map theta -> dx.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (...)
            log|det d dx / d theta| = log(1 + ds.e_rho / rho_ref); NaN beyond the spin axis
            (ds.e_rho < -rho_ref), where the map is not one-to-one.
        """
        a = self.slice_deviation(theta)[..., :3] @ self.e_rho
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log1p(a / self.rho_ref)

    def generator(self, X):
        """
        Infinitesimal generator of the symmetry.

        Parameters
        ----------
        X : array_like, shape (..., n) or (..., 6)
            States (absolute; or r, v only).

        Returns
        -------
        ndarray, shape of X
            d g_delta(X) / d delta at delta = 0: pole x r, pole x v and, if X carries the SH
            block, m (-S_nm, C_nm) per pair.
        """
        X = np.asarray(X, dtype=float)
        t = np.zeros_like(X)
        t[..., 0:3] = np.cross(self.pole, X[..., 0:3])
        t[..., 3:6] = np.cross(self.pole, X[..., 3:6])
        if self._carries_sh(X):
            for iC, iS, m in self.sh_pairs:
                if m == 1:
                    t[..., iC], t[..., iS] = -X[..., iS], X[..., iC]
                else:
                    t[..., iC], t[..., iS] = -float(m) * X[..., iS], float(m) * X[..., iC]
        return t

    def jacobian_at_ref(self):
        """
        Jacobian of the chart map at the reference.

        Returns
        -------
        ndarray, shape (n, n)
            d dx / d theta at theta = 0: I + t e_phi^T / rho_ref, t = generator(x_ref) without
            its position part (the position part of e_phi is the arc-length direction).
        """
        t = self.generator(self.x_ref)
        t[:3] = 0.0
        e = np.zeros(self.x_ref.size)
        e[:3] = self.e_phi
        return np.eye(self.x_ref.size) + np.outer(t, e) / self.rho_ref


class IdentityChart:
    """
    The SymmetryChart interface with theta = dx and delta = 0 (plain Cartesian sampling and
    plain STT evaluation, no symmetry used).

    Parameters
    ----------
    x_ref : array_like, shape (n,)
        Reference state (deviations are about it).
    """

    def __init__(self, x_ref):
        self.x_ref = np.asarray(x_ref, dtype=float).copy()

    def rotate(self, X, ang):
        """
        Identity in place of the symmetry g_ang.

        Parameters
        ----------
        X : array_like, shape (..., k)
            States.
        ang : float or array_like
            Ignored.

        Returns
        -------
        ndarray, shape of X
            A float copy of X.
        """
        return np.array(X, dtype=float)

    def angle(self, theta):
        """
        Rotation angle of chart coordinates: always 0.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates (= deviations).

        Returns
        -------
        ndarray, shape (...)
            Zeros.
        """
        return np.zeros(np.shape(theta)[:-1])

    def slice_deviation(self, theta):
        """
        Deviation on the slice: theta itself.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (..., n)
            A float copy of theta.
        """
        return np.array(theta, dtype=float)

    def to_deviation(self, theta):
        """
        Cartesian deviation of chart coordinates: dx = theta.

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (..., n)
            A float copy of theta.
        """
        return np.array(theta, dtype=float)

    def trajectory(self, theta, flow, equivariant=True):
        """
        Trajectory of chart coordinates through a flow approximation: flow(theta).

        Parameters
        ----------
        theta : array_like, shape (n,)
            Chart coordinates (= deviations).
        flow : callable
            flow(dx) -> ndarray, shape (N, 6): r, v at N epochs for the deviation dx.
        equivariant : bool, default True
            Same evaluation either way (delta = 0); kept for the SymmetryChart interface.

        Returns
        -------
        ndarray, shape (N, 6)
            r, v at the N epochs.
        """
        if equivariant:
            return self.rotate(flow(self.slice_deviation(theta)), self.angle(theta))
        return flow(self.to_deviation(theta))

    def from_deviation(self, dx):
        """
        Chart coordinates of a Cartesian deviation: theta = dx.

        Parameters
        ----------
        dx : array_like, shape (..., n)
            Deviations about x_ref.

        Returns
        -------
        ndarray, shape (..., n)
            A float copy of dx.
        """
        return np.array(dx, dtype=float)

    def log_jacobian(self, theta):
        """
        Log-Jacobian of the chart map: 0 (the map is the identity).

        Parameters
        ----------
        theta : array_like, shape (..., n)
            Chart coordinates.

        Returns
        -------
        ndarray, shape (...)
            Zeros.
        """
        return np.zeros(np.shape(theta)[:-1])

    def jacobian_at_ref(self):
        """
        Jacobian of the chart map at the reference.

        Returns
        -------
        ndarray, shape (n, n)
            The identity matrix.
        """
        return np.eye(self.x_ref.size)


class MCMCModelChart(MCMCModel):
    """
    MCMC sampler (MCMC.MCMCModel) whose parameters are chart coordinates theta.

    The priors are independent priors on the Cartesian deviation dx = chart.to_deviation(theta)
    about the chart's reference: Gaussians (scipy norm) or boxes (scipy uniform, e.g. the
    uniform SH prior of Case 2b). The log-prior in theta adds the chart log-Jacobian. Both are
    evaluated with numpy (the same value as the sum of the logpdf). theta is restricted to
    |delta| < pi: x(theta) is 2 pi periodic in delta, and without the cut the MAP search can
    land on a copy of the posterior one period away.

    Parameters
    ----------
    residuals_func : callable
        residuals_func(theta) -> normalized residuals (the log-likelihood is -|r|^2 / 2).
    initial_params : array_like, shape (n,)
        Starting theta.
    param_priors : sequence of scipy.stats frozen distributions, length n
        Priors on dx (norm or uniform).
    observed_data : array_like
        Measurements (passed to MCMCModel).
    chart : SymmetryChart or IdentityChart
        Chart of theta about the reference state.

    Attributes
    ----------
    LP_FLOOR : float
        Floor of the log-probability while optimize_initial_guess runs (see there).
    """

    def __init__(self, residuals_func, initial_params, param_priors, observed_data, chart):
        super().__init__(residuals_func, initial_params, param_priors, observed_data)
        self.chart = chart
        self._prior_mean = np.array([p.mean() for p in param_priors], dtype=float)
        self._prior_std = np.array([p.std() for p in param_priors], dtype=float)
        self._unif = np.array([p.dist.name == "uniform" for p in param_priors], dtype=bool)
        if self._unif.any():  # boxes [lo, hi] on these, Gaussians on the others
            support = np.array([p.support() for p in param_priors], dtype=float)
            self._lo, self._hi = support[self._unif, 0], support[self._unif, 1]
            g = ~self._unif
            self._prior_norm = -np.sum(np.log(self._prior_std[g] * np.sqrt(2.0 * np.pi))) - np.sum(
                np.log(self._hi - self._lo)
            )
        else:
            self._prior_norm = -np.sum(np.log(self._prior_std * np.sqrt(2.0 * np.pi)))

    def log_prior(self, theta):
        """
        Log-prior density of chart coordinates.

        Parameters
        ----------
        theta : array_like, shape (n,)
            Chart coordinates.

        Returns
        -------
        float
            Sum of the prior log-densities of dx = chart.to_deviation(theta) plus the chart
            log-Jacobian; -inf for |delta| >= pi, beyond the spin axis or outside a box.
        """
        theta = np.asarray(theta, dtype=float)
        if abs(float(self.chart.angle(theta))) >= np.pi:  # one period of g_delta (one-to-one)
            return -np.inf
        lj = float(self.chart.log_jacobian(theta))
        if not np.isfinite(lj):
            return -np.inf
        if self._unif.any():
            dx = self.chart.to_deviation(theta)
            du = dx[self._unif]
            if np.any(du < self._lo) or np.any(du > self._hi):
                return -np.inf
            g = ~self._unif
            z = (dx[g] - self._prior_mean[g]) / self._prior_std[g]
        else:
            z = (self.chart.to_deviation(theta) - self._prior_mean) / self._prior_std
        return self._prior_norm - 0.5 * float(z @ z) + lj

    def optimize_initial_guess(self, *args, **kwargs):
        """
        MCMCModel.optimize_initial_guess without the prior bounds by default, and with a finite
        floor LP_FLOOR on the log-probability while it runs (emcee still sees -inf).

        Outside the support (|delta| >= pi, outside a uniform box) the log-probability is -inf:
        Powell's Brent line search turns it into NaN parabolic steps, and its bounded line
        search (used with bounds) never compares with the current point, so on a box prior,
        whose whitened image spans thousands of posterior sigmas, it returns a point on the
        -inf plateau. Unbounded Brent on the floored objective brackets from the current point.

        Parameters
        ----------
        *args, **kwargs
            Passed to MCMCModel.optimize_initial_guess (use_bounds_from_priors defaults to
            False here).

        Returns
        -------
        The return value of MCMCModel.optimize_initial_guess.
        """
        kwargs.setdefault("use_bounds_from_priors", False)
        self._lp_floor = self.LP_FLOOR
        try:
            return super().optimize_initial_guess(*args, **kwargs)
        finally:
            self._lp_floor = None

    LP_FLOOR = -1e30
    _lp_floor = None

    def log_prob_whitened(self, theta_white):
        """
        Log-posterior in whitened coordinates (MCMCModel.log_prob_whitened), floored at
        LP_FLOOR (also for NaN) while optimize_initial_guess runs.

        Parameters
        ----------
        theta_white : array_like, shape (n,)
            Whitened chart coordinates.

        Returns
        -------
        float
            Log-posterior; LP_FLOOR where it is below the floor or NaN during the MAP search.
        """
        lp = super().log_prob_whitened(theta_white)
        if self._lp_floor is not None and not lp > self._lp_floor:  # also NaN
            return self._lp_floor
        return lp
