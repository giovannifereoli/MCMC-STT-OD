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
- IdentityChart: the same interface with delta = 0 (theta = dx, plain Cartesian sampling).
- sh_layout(n_max, m_max): names and (i_C, i_S, m) pairs of an SH block after r0, v0, GM.

Used by case2_bennu_popper.py, case3_bennu_popper_hierSH.py and the extra/ scripts
(extra/scenario_ISL_SH2.py re-exports these names).
"""

import numpy as np

def sh_layout(n_max, m_max=None, n_min=2, offset=7):
    """
    Names and rotation pairs of a spherical-harmonic block [C_n0, C_n1, S_n1, ..., C_nm, S_nm]
    for n = n_min..n_max, m = 1..min(n, m_max), starting at index `offset` of the state
    (7 = after r0, v0, GM).

    Returns (names, pairs): names = ["C20", "C21", "S21", ...]; pairs = ((i_C, i_S, m), ...),
    one per tesseral / sectoral pair (zonals are invariant under g_delta). sh_layout(2) is the
    degree-2 layout of the scenario scripts: names C20..S22 at 7..11, pairs ((8, 9, 1), (10, 11, 2)).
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
        """Rodrigues rotation of vectors v (..., 3) about the pole, cos / sin arrays (...)."""
        p = self.pole
        return v * c[..., None] + np.cross(p, v) * s[..., None] + p * ((v @ p) * (1.0 - c))[..., None]

    def _carries_sh(self, X):
        return bool(self.sh_pairs) and X.shape[-1] >= self.n_sh_full

    def rotate(self, X, ang):
        """g_ang(X): r, v (and each (C_nm, S_nm) pair by m ang if X carries the SH block) rotated by ang (broadcast)."""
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
        """delta = theta_pos . e_phi / rho_ref."""
        return (np.asarray(theta, dtype=float)[..., :3] @ self.e_phi) / self.rho_ref

    def slice_deviation(self, theta):
        """ds: theta without its e_phi position component."""
        ds = np.array(theta, dtype=float)
        ds[..., :3] -= (ds[..., :3] @ self.e_phi)[..., None] * self.e_phi
        return ds

    def to_deviation(self, theta):
        """dx = g_delta(x_ref + ds) - x_ref."""
        return self.rotate(self.x_ref + self.slice_deviation(theta), self.angle(theta)) - self.x_ref

    def from_deviation(self, dx):
        """Inverse of to_deviation (delta = azimuth of r about the pole, from r_ref)."""
        x = self.x_ref + np.asarray(dx, dtype=float)
        ang = np.arctan2(x[..., :3] @ self.e_phi, x[..., :3] @ self.e_rho)
        theta = self.rotate(x, -ang) - self.x_ref
        theta[..., :3] += (ang * self.rho_ref)[..., None] * self.e_phi
        return theta

    def azimuth(self, dx):
        """Arc angle delta of absolute deviations dx (the angle part of from_deviation)."""
        x = self.x_ref + np.asarray(dx, dtype=float)
        return np.arctan2(x[..., :3] @ self.e_phi, x[..., :3] @ self.e_rho)

    def log_jacobian(self, theta):
        """log|det d dx / d theta| = log(1 + ds.e_rho / rho_ref) (nan beyond the axis)."""
        a = self.slice_deviation(theta)[..., :3] @ self.e_rho
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log1p(a / self.rho_ref)

    def generator(self, X):
        """d g_delta(X) / d delta at delta = 0."""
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
        """d dx / d theta at theta = 0: I + (generator without position) e_phi^T / rho_ref."""
        t = self.generator(self.x_ref)
        t[:3] = 0.0
        e = np.zeros(self.x_ref.size)
        e[:3] = self.e_phi
        return np.eye(self.x_ref.size) + np.outer(t, e) / self.rho_ref


class IdentityChart:
    """theta = dx (plain sampling, plain STT): the SymmetryChart interface with delta = 0."""

    def __init__(self, x_ref):
        self.x_ref = np.asarray(x_ref, dtype=float).copy()

    def rotate(self, X, ang):
        return np.array(X, dtype=float)

    def angle(self, theta):
        return np.zeros(np.shape(theta)[:-1])

    def slice_deviation(self, theta):
        return np.array(theta, dtype=float)

    def to_deviation(self, theta):
        return np.array(theta, dtype=float)

    def from_deviation(self, dx):
        return np.array(dx, dtype=float)

    def log_jacobian(self, theta):
        return np.zeros(np.shape(theta)[:-1])

    def jacobian_at_ref(self):
        return np.eye(self.x_ref.size)
