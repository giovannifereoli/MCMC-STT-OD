"""
Automatic Domain Splitting (ADS) for STTPropagatorND.

`STTPropagatorADS` is a drop-in subclass of `STTPropagatorND`: the same
constructor arguments plus the ADS options, and the same public methods
(`propagate`, `propagate_deviation`, ...). Given a box of initial deviations,
`propagate` tiles the box with patches. Each patch has its own reference
trajectory and State Transition Tensors (STTs) of the chosen order, anchored at
t0. `propagate_deviation` then expands a deviation about the patch that contains
it, instead of about the single global reference.

Algorithm
---------
The box lives in coordinates z with dx = B z (`basis`; default B = I, z = dx)
and has half-widths `domain`. It starts as one patch whose reference is x0
itself (the global propagation, reused).

1. Score a patch. Take test points in it: the two face centres c +- h_j e_j of
   every splittable axis j, plus `ads_n_random` uniform interior points (they
   see the mixed terms, which face centres miss). At each, propagate the true
   flow and compare it with the patch's own STT prediction (every order, i.e.
   the expansion that will actually be used) over the whole t_eval. The metric
   is `ads_error_fn` (default: the largest position error over t_eval on
   `ads_error_idx`). The patch error is the largest over its test points.
2. Keep the patches in a priority queue and always split the WORST one: halve it
   along the axis with the largest face error (among the axes that may still
   split), propagate both halves (reference + STTs) and score them.
3. Stop when every patch is within `ads_tol`, or at `ads_max_patches`. Because
   the worst patch is always split first, the cap leaves the errors as even as
   the patch budget allows.

Routing: a deviation goes to the patch whose box contains it. Outside the box,
or in a hole left by a rejected patch (reference hit the body), it goes to the
nearest patch, in units of that patch's half-widths. The containing patch was
checked against the true flow, so no fallback to the global reference is needed.

Relation to Wittig et al. (2015)
--------------------------------
Wittig et al. (Celest. Mech. Dyn. Astron. 122, 239) estimate the truncation
error from the decay of the Differential-Algebra coefficients and split online
at the time the error exceeds the tolerance. Here the order is low (STT-2 or
STT-3), too few orders for a reliable coefficient fit, so the error is measured
against the true flow at the test points, and splits are made at t0 (each half
is propagated again from t0).

Changes from the first version (kept as extra/STTPropagationADS_v1.py)
---------------------------------------------------------------------
- The error is that of the patch's own STT expansion, every order, over the
  whole t_eval, at both edges and at interior points. The first version
  compared the true flow with the order-1 STM prediction at tf only, at the
  + edge only, so it over-split STT-2 patches and ignored the epochs between.
- Worst-first priority queue. The first version split depth-first and, at the
  patch cap, kept the unvisited patches unrefined.
- Containment routing. The first version routed a deviation to the global
  reference whenever it was closer to x0 than to its patch centre: a workaround
  for unrefined patches.
- The root patch reuses the global propagation; patches keep only the nominal
  state rows and contiguous copies of the STTs (memory).
- Optional `basis` (e.g. the batch principal axes in sigmas), `ads_error_fn`
  (e.g. an error in chi2) and `ads_flow` (batched true flow).

Safety / equivalence
--------------------
If `domain` is None or all zero, there is one patch, the global reference, and
`STTPropagatorADS` reproduces `STTPropagatorND` bit for bit.

Cost
----
Every split costs two full STT propagations (internal patches are discarded),
plus the true flows of the test points of the two halves.
"""

import heapq
import itertools
from types import SimpleNamespace

import numpy as np

from STTPropagationND import STTPropagatorND


class STTPropagatorADS(STTPropagatorND):
    """
    STT propagator with automatic domain splitting of the initial box.

    Parameters
    ----------
    order, f_func, A_func, B_funcs, n
        As for `STTPropagatorND`.
    domain : array_like of shape (n,), optional
        Half-widths of the box of initial deviations, in the coordinates z of
        dx = B z (in dx itself without `basis`). Axes with 0 are never split.
        None (default): no splitting, the class is `STTPropagatorND`.
    ads_tol : float, optional
        A patch is split while its error (see `ads_error_fn`) exceeds this.
    ads_max_splits : int, optional
        Maximum number of halvings of any one axis.
    ads_max_patches : int, optional
        Maximum number of patches.
    ads_error_idx : sequence of int, optional
        State components of the default error metric (default position 0, 1, 2).
    ads_axes : sequence of int, optional
        Axes (of z) allowed to split. Default: every axis with domain > 0.
    impact_radius : float, optional
        Terminal event at ||pos|| <= impact_radius for every ADS integration;
        an initial condition already inside is rejected without integrating
        (a terminal event fires only on a crossing). Needed near a body, where
        the r -> 0 singularity would otherwise stall the integrator.
    escape_radius : float, optional
        Terminal event at ||pos|| >= escape_radius, likewise.
    pos_idx : sequence of int, optional
        State indices of the position (for the events).
    max_step : float, optional
        solve_ivp max_step of the ADS integrations (so a fast pericentre
        passage cannot step over the impact event).
    verbose : bool, optional
        Print the splits and a summary.
    basis : array_like of shape (n, n), optional
        Matrix B of dx = B z. The box, its splits and the routing live in z.
        For example B = D U sqrt(L), from the batch covariance D C D with
        C = U L U^T: principal axes in batch sigmas.
    ads_error_fn : callable, optional
        ``ads_error_fn(X_true, X_pred) -> float``, both of shape (n_steps, k):
        the true flow of a test point (k columns, all non-finite if the
        integration failed or the initial condition was rejected) and the
        patch's STT prediction (first k columns). A non-finite return counts as
        infinite. Default: ``max_t ||(X_true - X_pred)[t, ads_error_idx]||``.
    ads_flow : callable, optional
        ``ads_flow(X0) -> (m, n_steps, k)``: the true flow of many initial
        states at t_eval in one call (a non-finite row: failed). Default: one
        `propagate_state_only` per test point, with the ADS events.
    ads_n_random : int, optional
        Interior test points per patch. Default: the number of splittable axes.
    ads_seed : int, optional
        Seed of the interior test points.

    Attributes
    ----------
    n_patches : int
        Number of patches after `propagate`.
    patches : list of dict
        One per patch: ``center``, ``half`` (z), ``x_center`` (dx), ``sol``
        (``t``, ``y`` of the nominal state), ``stts``, ``err`` (patch error),
        ``axis`` (axis it would be split along, -1 if none may split); the
        unsplit root also ``root=True`` (it is expanded with the caller's
        global ``sol``/``stts``, bit for bit as `STTPropagatorND`).
    n_splits : int
        Number of splits made by the last `propagate`.
    """

    def __init__(
        self,
        order,
        f_func,
        A_func,
        B_funcs=None,
        n=None,
        domain=None,
        ads_tol=1.0,
        ads_max_splits=6,
        ads_max_patches=256,
        ads_error_idx=(0, 1, 2),
        ads_axes=None,
        impact_radius=None,
        escape_radius=None,
        pos_idx=(0, 1, 2),
        max_step=None,
        verbose=True,
        basis=None,
        ads_error_fn=None,
        ads_flow=None,
        ads_n_random=None,
        ads_seed=0,
    ):
        super().__init__(order, f_func, A_func, B_funcs, n)
        self.domain = None if domain is None else np.asarray(domain, float).reshape(-1)
        self.ads_tol = float(ads_tol)
        self.ads_max_splits = int(ads_max_splits)
        self.ads_max_patches = int(ads_max_patches)
        self.ads_error_idx = list(ads_error_idx)
        self.ads_axes = None if ads_axes is None else np.asarray(ads_axes, int)
        self.impact_radius = None if impact_radius is None else float(impact_radius)
        self.escape_radius = None if escape_radius is None else float(escape_radius)
        self.pos_idx = list(pos_idx)
        self.max_step = None if max_step is None else float(max_step)
        self.verbose = bool(verbose)
        self.basis = None if basis is None else np.asarray(basis, float)
        self._basis_inv = None if basis is None else np.linalg.inv(self.basis)
        self.ads_error_fn = ads_error_fn
        self.ads_flow = ads_flow
        self.ads_n_random = ads_n_random
        self.ads_seed = ads_seed

        # filled by propagate()
        self._patches = None
        self._active = None
        self._n_run = None
        self._C = self._H = None    # patch centres / half-widths (routing arrays)
        self._rng = None
        self.n_splits = 0

    # ------------------------------------------------------------------
    # Coordinates
    # ------------------------------------------------------------------
    def _to_dx(self, z):
        """dx = B z (z itself without a basis)."""
        return z if self.basis is None else self.basis @ z

    def _to_z(self, dx):
        """z = B^-1 dx (dx itself without a basis)."""
        return dx if self.basis is None else self._basis_inv @ dx

    # ------------------------------------------------------------------
    # Integration guards (impact / escape)
    # ------------------------------------------------------------------
    def _make_events(self):
        """
        Terminal solve_ivp events for impact and escape.

        Returns
        -------
        list of callable or None
            None if neither radius is set. The events read ``||Y[pos_idx]||``,
            so they work for the state-only and the variational integrations.
        """
        if self.impact_radius is None and self.escape_radius is None:
            return None
        idx = list(self.pos_idx)
        events = []
        if self.impact_radius is not None:
            r_imp = self.impact_radius

            def impact(t, Y, r_imp=r_imp, idx=idx):
                p = Y[idx]
                return float(np.sqrt(np.dot(p, p)) - r_imp)

            impact.terminal = True
            impact.direction = -1.0
            events.append(impact)
        if self.escape_radius is not None:
            r_esc = self.escape_radius

            def escape(t, Y, r_esc=r_esc, idx=idx):
                p = Y[idx]
                return float(np.sqrt(np.dot(p, p)) - r_esc)

            escape.terminal = True
            escape.direction = 1.0
            events.append(escape)
        return events

    def _ic_in_domain(self, x):
        """
        Whether an initial state lies between the impact and escape radii.

        Parameters
        ----------
        x : array_like of shape (n,)
            Initial state.

        Returns
        -------
        bool
            False if the position is already inside the impact radius or
            beyond the escape radius (a terminal event would never fire).
        """
        if self.impact_radius is None and self.escape_radius is None:
            return True
        p = np.asarray(x, float).reshape(-1)[self.pos_idx]
        r = float(np.sqrt(np.dot(p, p)))
        if self.impact_radius is not None and r <= self.impact_radius:
            return False
        if self.escape_radius is not None and r >= self.escape_radius:
            return False
        return True

    def _augment_opts(self, opts):
        """
        solve_ivp options of the ADS integrations.

        Parameters
        ----------
        opts : dict
            The caller's solve_ivp options.

        Returns
        -------
        dict
            A copy with the terminal events and `max_step` added.
        """
        o = dict(opts)
        events = self._make_events()
        if events is not None:
            o["events"] = events
        if self.max_step is not None:
            o.setdefault("max_step", self.max_step)
        return o

    @staticmethod
    def _reached_end(sol, t_eval):
        """
        Whether an integration covered the whole t_eval.

        Parameters
        ----------
        sol : OdeResult
            solve_ivp solution.
        t_eval : array_like
            Requested output times.

        Returns
        -------
        bool
            False if a terminal event (impact / escape) or a failure cut it short.
        """
        n_want = np.asarray(t_eval, float).reshape(-1).size
        return getattr(sol, "status", 0) == 0 and sol.t.size >= n_want

    # ------------------------------------------------------------------
    # ADS construction
    # ------------------------------------------------------------------
    def _splits_along(self, axis, half):
        """
        Number of halvings of `axis` so far.

        Parameters
        ----------
        axis : int
            Axis of z.
        half : ndarray of shape (n,)
            The patch half-widths.

        Returns
        -------
        int
            log2(domain / half) along `axis` (0 for an axis that never splits).
        """
        d = self.domain[axis]
        if half[axis] <= 0 or d <= 0:
            return 0
        return int(round(np.log2(d / half[axis])))

    def _default_error(self, X_true, X_pred):
        """
        Default error metric: the largest error on `ads_error_idx` over t_eval.

        Parameters
        ----------
        X_true, X_pred : ndarray of shape (n_steps, k)
            True flow and STT prediction of one test point.

        Returns
        -------
        float
            ``max_t ||(X_true - X_pred)[t, ads_error_idx]||`` (NaN if the true
            flow failed, scored as infinite).
        """
        d = (X_true - X_pred)[:, self.ads_error_idx]
        return float(np.max(np.linalg.norm(d, axis=1)))

    def _true_flows(self, X0, t_eval, opts):
        """
        True flow of the test points.

        Parameters
        ----------
        X0 : ndarray of shape (m, n)
            Initial states.
        t_eval : ndarray
            Output times.
        opts : dict
            solve_ivp options (with the ADS events), for the one-by-one path.

        Returns
        -------
        ndarray of shape (m, n_steps, k)
            States at t_eval; NaN rows for rejected initial states and failed
            integrations. k = n, or the column count of `ads_flow`.
        """
        m, n_steps = X0.shape[0], np.asarray(t_eval).size
        ok = np.array([self._ic_in_domain(x) for x in X0])
        if self.ads_flow is not None:
            if not ok.any():
                return np.full((m, n_steps, self._n_run), np.nan)
            T_ok = np.asarray(self.ads_flow(X0[ok]), float)
            T = np.full((m,) + T_ok.shape[1:], np.nan)
            T[ok] = T_ok
            return T
        T = np.full((m, n_steps, self._n_run), np.nan)
        for i in np.flatnonzero(ok):
            sol = self.propagate_state_only(X0[i], t_eval, show_progress=False, **opts)
            if self._reached_end(sol, t_eval):
                T[i] = sol.y[: self._n_run].T
        return T

    def _score(self, x0, center, half, sol_c, stts_c, t_eval, opts):
        """
        Error of a patch and the axis to split it along.

        Parameters
        ----------
        x0 : ndarray of shape (n,)
            Global reference state.
        center, half : ndarray of shape (n,)
            Patch centre and half-widths in z.
        sol_c, stts_c
            The patch reference (``sol_c.y`` holds its nominal state) and STTs.
        t_eval : ndarray
            Output times.
        opts : dict
            solve_ivp options with the ADS events.

        Returns
        -------
        err : float
            Largest error over the test points (face centres of the axes that
            may split, plus interior points), inf where the true flow failed.
        axis : int
            The axis, among those still allowed to split, with the largest face
            error (ties: the widest); -1 if none may split.
        """
        n = self._n_run
        act = [int(j) for j in self._active if half[j] > 0]
        offs, face_axis = [], []
        for j in act:
            for s in (1.0, -1.0):
                dz = np.zeros(n)
                dz[j] = s * half[j]
                offs.append(dz)
                face_axis.append(j)
        n_rand = len(act) if self.ads_n_random is None else int(self.ads_n_random)
        if act and n_rand > 0:
            for u in self._rng.uniform(-1.0, 1.0, size=(n_rand, len(act))):
                dz = np.zeros(n)
                dz[act] = u * half[act]
                offs.append(dz)
                face_axis.append(-1)
        if not offs:
            return 0.0, -1

        D = np.array([self._to_dx(dz) for dz in offs])      # offsets from the patch centre (dx)
        T = self._true_flows(x0 + self._to_dx(center) + D, t_eval, opts)
        k = T.shape[-1]
        err_fn = self.ads_error_fn if self.ads_error_fn is not None else self._default_error
        errs = np.empty(len(offs))
        for i, d in enumerate(D):
            _, Xp = STTPropagatorND.propagate_deviation(self, sol_c, stts_c, d)
            e = float(err_fn(T[i], Xp[:, :k]))
            errs[i] = e if np.isfinite(e) else np.inf

        face = np.zeros(n)
        for e, j in zip(errs, face_axis):
            if j >= 0:
                face[j] = max(face[j], e)
        cand = [j for j in act if self._splits_along(j, half) < self.ads_max_splits]
        axis = max(cand, key=lambda j: (face[j], half[j])) if cand else -1
        return float(errs.max()), axis

    @staticmethod
    def _light(sol, stts, n):
        """
        Patch copy of a propagation: nominal state rows and contiguous STTs.

        Parameters
        ----------
        sol : OdeResult
            Variational solve_ivp solution.
        stts : dict
            STTs (views into ``sol.y``).
        n : int
            State dimension.

        Returns
        -------
        sol_light : SimpleNamespace
            ``t``, ``y`` (n, n_steps) and ``status``.
        stts_light : dict
            Contiguous copies of the STTs.
        """
        sol_light = SimpleNamespace(t=sol.t, y=np.array(sol.y[:n]), status=getattr(sol, "status", 0))
        return sol_light, {k: np.ascontiguousarray(v) for k, v in stts.items()}

    def _build_patches(self, x0, t_eval, sol0, stts0, opts):
        """
        Split the box worst-first (see the module docstring).

        Parameters
        ----------
        x0 : ndarray of shape (n,)
            Global reference state.
        t_eval : ndarray
            Output times.
        sol0, stts0
            The global propagation (reused as the root patch).
        opts : dict
            The caller's solve_ivp options.
        """
        n = self._n_run
        act = np.flatnonzero(self.domain > 0) if self.ads_axes is None else self.ads_axes
        self._active = np.asarray([j for j in act if self.domain[j] > 0], int)
        opts = self._augment_opts(opts)
        self._rng = np.random.default_rng(self.ads_seed)
        t_eval = np.asarray(t_eval, float).reshape(-1)
        tie = itertools.count()

        def make(center, half, sol, stts):
            err, axis = self._score(x0, center, half, sol, stts, t_eval, opts)
            return dict(center=center, half=half, x_center=self._to_dx(center), sol=sol,
                        stts=stts, err=err, axis=axis)

        root = make(np.zeros(n), self.domain.copy(), sol0, stts0)
        root["root"] = True
        heap = [(-root["err"], next(tie), root)]
        leaves = []
        self.n_splits = 0
        while heap:
            _, _, p = heapq.heappop(heap)
            if p["err"] <= self.ads_tol or len(leaves) + len(heap) + 2 > self.ads_max_patches:
                leaves.append(p)                                  # worst-first: the rest are done too
                leaves.extend(q for _, _, q in heap)
                break
            if p["axis"] < 0:                                     # no axis may split any more
                leaves.append(p)
                continue
            j = p["axis"]
            h = p["half"].copy()
            h[j] *= 0.5
            for s in (-1.0, 1.0):
                c = p["center"].copy()
                c[j] += s * h[j]
                xc = x0 + self._to_dx(c)
                if not self._ic_in_domain(xc):
                    if self.verbose:
                        print(f"[ADS] reject half (centre inside the impact / beyond the escape radius), axis {j}")
                    continue
                sol_c, stts_c = super().propagate(xc, t_eval, show_progress=False, **opts)
                if not self._reached_end(sol_c, t_eval):
                    if self.verbose:
                        print(f"[ADS] reject half (reference stopped at t = {sol_c.t[-1]:.1f}), axis {j}")
                    continue
                sol_c, stts_c = self._light(sol_c, stts_c, n)
                q = make(c, h, sol_c, stts_c)
                heapq.heappush(heap, (-q["err"], next(tie), q))
            self.n_splits += 1
            if self.verbose:
                worst = -heap[0][0] if heap else 0.0
                print(f"[ADS] split {self.n_splits}: axis {j} (err {p['err']:.3e} > tol {self.ads_tol:.3e}); "
                      f"patches {len(leaves) + len(heap)}, worst now {worst:.3e}")

        if not leaves:                                            # every half rejected
            leaves = [root]
        self._patches = leaves
        if self.verbose:
            errs = np.array([q["err"] for q in leaves])
            print(f"[ADS] {len(leaves)} patches after {self.n_splits} splits; patch error "
                  f"max {errs.max():.3e}, median {np.median(errs):.3e}, "
                  f"{int(np.sum(errs > self.ads_tol))} above tol {self.ads_tol:.3e}")

    def _find_patch(self, dx):
        """
        Patch of a deviation.

        Parameters
        ----------
        dx : ndarray of shape (n,)
            Initial deviation from x0.

        Returns
        -------
        dict
            The patch whose box contains dx (the first, on a shared face);
            outside every box, the nearest one in units of its half-widths.
        """
        if len(self._patches) == 1:
            return self._patches[0]
        act = self._active
        z = self._to_z(dx)
        if self._C is None or self._C.shape[0] != len(self._patches):
            self._C = np.array([p["center"] for p in self._patches])
            self._H = np.array([p["half"] for p in self._patches])
        C, H = self._C[:, act], self._H[:, act]
        dist = np.abs(z[act] - C)
        inside = np.all(dist <= H + 1e-9 * (1.0 + H), axis=1)
        if inside.any():
            return self._patches[int(np.argmax(inside))]
        return self._patches[int(np.argmin(np.max(dist / H, axis=1)))]

    # ------------------------------------------------------------------
    # Public API (same signatures as STTPropagatorND)
    # ------------------------------------------------------------------
    @property
    def n_patches(self):
        """int: Number of patches (0 before `propagate`)."""
        return 0 if self._patches is None else len(self._patches)

    @property
    def patches(self):
        """list of dict: The patches (see the class docstring)."""
        return self._patches

    def in_domain(self, dx):
        """
        Whether a deviation lies inside the ADS box.

        Parameters
        ----------
        dx : array_like of shape (n,)
            Initial deviation from x0.

        Returns
        -------
        bool
            True if ``|z_j| <= domain_j`` on every splittable axis (always True
            without splitting).
        """
        if self._active is None or not self._active.size:
            return True
        z = self._to_z(np.asarray(dx, float).reshape(-1))
        return bool(np.all(np.abs(z[self._active]) <= self.domain[self._active]))

    def propagate(self, x0, t_eval, show_progress=True, compute_stt=True, **options):
        """
        Propagate the global reference and, with a domain, build the patches.

        Parameters
        ----------
        x0 : array_like of shape (n,)
            Global reference state.
        t_eval : array_like
            Output times.
        show_progress : bool, optional
            Progress bar of the global propagation.
        compute_stt : bool, optional
            As for `STTPropagatorND.propagate`; no patches without STTs.
        **options
            solve_ivp options.

        Returns
        -------
        sol, stts
            The global reference, as `STTPropagatorND.propagate` returns it.
        """
        sol, stts = super().propagate(
            x0, t_eval, show_progress=show_progress, compute_stt=compute_stt, **options
        )
        self._n_run = self._infer_n(x0)
        self._C = self._H = None
        self.n_splits = 0
        zero = np.zeros(self._n_run)
        if self.domain is not None and compute_stt and np.any(self.domain > 0):
            if self.domain.size != self._n_run:
                raise ValueError(
                    f"domain length {self.domain.size} != state dimension {self._n_run}"
                )
            self._build_patches(np.asarray(x0, float).reshape(-1), t_eval, sol, stts, dict(options))
        else:
            self._active = np.array([], dtype=int)
            self._patches = [dict(center=zero, half=zero.copy(), x_center=zero, sol=sol, stts=stts,
                                  err=0.0, axis=-1, root=True)]
        return sol, stts

    def propagate_deviation(self, sol, stts, delta_x0):
        """
        STT expansion of a deviation about the patch that contains it.

        Parameters
        ----------
        sol, stts
            The global reference from `propagate`. Only the row count of
            ``stts[1]`` is used (the patch STTs are cut to it, e.g. r, v of a
            12-state) and ``sol.y`` for the returned delta.
        delta_x0 : array_like of shape (n,)
            Initial deviation from x0.

        Returns
        -------
        delta : ndarray of shape (n_steps, rows)
            x_est minus the global nominal trajectory.
        x_est : ndarray of shape (n_steps, rows)
            The patch's STT estimate of the perturbed trajectory.
        """
        delta_x0 = np.asarray(delta_x0, float).reshape(-1)
        if not self._patches:
            return super().propagate_deviation(sol, stts, delta_x0)

        patch = self._find_patch(delta_x0)
        if patch.get("root", False):                              # the global reference itself
            return super().propagate_deviation(sol, stts, delta_x0)
        dloc = delta_x0 - patch["x_center"]
        pst = patch["stts"]
        rows = stts[1].shape[1]
        if pst[1].shape[1] != rows:
            key = ("stts_rows", rows)
            if key not in patch:
                patch[key] = {k: np.ascontiguousarray(np.asarray(v)[:, :rows]) for k, v in pst.items()}
            pst = patch[key]
        _, x_est = super().propagate_deviation(patch["sol"], pst, dloc)

        x_nom_global = sol.y[:rows, :].T
        return x_est - x_nom_global, x_est

    def patch_of(self, delta_x0):
        """
        Box of the patch a deviation is routed to.

        Parameters
        ----------
        delta_x0 : array_like of shape (n,)
            Initial deviation from x0.

        Returns
        -------
        center, half : ndarray of shape (n,)
            The patch centre and half-widths in z.
        """
        p = self._find_patch(np.asarray(delta_x0, float).reshape(-1))
        return p["center"], p["half"]


# ======================================================================
# Self-test / demo: 3D two-body
#   (1) unsplit STTPropagatorADS reproduces STTPropagatorND exactly
#   (2) with a large uncertainty box, ADS patches beat the single expansion
# ======================================================================
if __name__ == "__main__":
    from scipy.integrate import solve_ivp

    MU = 1.0

    def f_func(x, y, z, vx, vy, vz, t):
        r3 = (x * x + y * y + z * z) ** 1.5
        return [vx, vy, vz, -MU * x / r3, -MU * y / r3, -MU * z / r3]

    def A_func(x, y, z, vx, vy, vz, t):
        r = np.sqrt(x * x + y * y + z * z)
        rvec = np.array([x, y, z])
        G = 3.0 * np.outer(rvec, rvec) / r ** 5 - np.eye(3) / r ** 3   # d(acc)/d(pos)
        A = np.zeros((6, 6))
        A[:3, 3:] = np.eye(3)
        A[3:, :3] = G
        return A

    # second-order tensor B2[i,j,k] = d^2 f_i / dx_j dx_k, for order-2 STTs
    def B2_func(x, y, z, vx, vy, vz, t):
        r2 = x * x + y * y + z * z
        r = np.sqrt(r2)
        rv = np.array([x, y, z])
        B = np.zeros((6, 6, 6))
        for a in range(3):          # acceleration component (rows 3..5)
            for i in range(3):      # d/dpos_i
                for j in range(3):  # d/dpos_j
                    di = 1.0 if a == i else 0.0
                    dj = 1.0 if a == j else 0.0
                    dij = 1.0 if i == j else 0.0
                    val = (
                        -3.0 * (di * rv[j] + dj * rv[i] + dij * rv[a]) / r ** 5
                        + 15.0 * rv[a] * rv[i] * rv[j] / r ** 7
                    )
                    B[3 + a, i, j] = val
        return B

    def truth_state(ic, t_eval):
        def rhs(t, s):
            r3 = (s[0] ** 2 + s[1] ** 2 + s[2] ** 2) ** 1.5
            return [s[3], s[4], s[5], -s[0] / r3, -s[1] / r3, -s[2] / r3]
        return solve_ivp(rhs, (t_eval[0], t_eval[-1]), ic, method="DOP853",
                         rtol=1e-12, atol=1e-12, t_eval=t_eval).y.T

    ecc = 0.3
    vp = np.sqrt((1 + ecc) / (1 - ecc))
    x0 = np.array([1 - ecc, 0.0, 0.0, 0.0, vp, 0.0])
    n_rev = 2
    t_eval = np.linspace(0.0, n_rev * 2 * np.pi, 120)
    opts = dict(rtol=1e-11, atol=1e-12, method="LSODA")
    ORDER = 2
    Bf = {2: B2_func}

    print("=" * 66)
    print("(1) unsplit ADS == base STTPropagatorND (full STTs)")
    print("=" * 66)
    base = STTPropagatorND(order=ORDER, f_func=f_func, A_func=A_func, B_funcs=Bf, n=6)
    ads_off = STTPropagatorADS(order=ORDER, f_func=f_func, A_func=A_func, B_funcs=Bf,
                               n=6, domain=None, verbose=False)
    sol_b, stts_b = base.propagate(x0, t_eval, show_progress=False, **opts)
    sol_a, stts_a = ads_off.propagate(x0, t_eval, show_progress=False, **opts)
    dx = np.array([1e-3, 0, 0, 0, 0, 0])
    db, _ = base.propagate_deviation(sol_b, stts_b, dx)
    da, _ = ads_off.propagate_deviation(sol_a, stts_a, dx)
    print(f"  max |delta_base - delta_ads| = {np.abs(db - da).max():.3e} "
          "(should be 0)")

    print()
    print("=" * 66)
    print("(2) large uncertainty box: ADS patches beat the single expansion")
    print("=" * 66)
    # position half-width 0.03 (3 % of a): nonlinear over 2 revolutions
    domain = np.array([0.03, 0.03, 0.03, 0.0, 0.0, 0.0])
    TOL = 5e-2
    ads = STTPropagatorADS(order=ORDER, f_func=f_func, A_func=A_func, B_funcs=Bf,
                           n=6, domain=domain, ads_tol=TOL, ads_max_splits=6,
                           ads_error_idx=(0, 1, 2), verbose=True)
    sol_g, stts_g = ads.propagate(x0, t_eval, show_progress=False, **opts)

    rng = np.random.default_rng(1)
    samples = rng.uniform(-1, 1, size=(300, 3)) * domain[:3]
    err_single, err_ads = [], []
    for s in samples:
        dx0 = np.array([s[0], s[1], s[2], 0, 0, 0])
        xt = truth_state(x0 + dx0, t_eval)[:, :3]
        _, xe_single = base.propagate_deviation(sol_b, stts_b, dx0)   # global STTs
        _, xe_ads = ads.propagate_deviation(sol_g, stts_g, dx0)       # ADS-routed
        err_single.append(np.linalg.norm(xe_single[:, :3] - xt, axis=1).max())
        err_ads.append(np.linalg.norm(xe_ads[:, :3] - xt, axis=1).max())
    err_single, err_ads = np.array(err_single), np.array(err_ads)
    print(f"  largest position error over t_eval, {len(samples)} random samples of the box "
          f"(order-{ORDER} STTs, tol {TOL:.0e}):")
    print(f"    single global expansion : max {err_single.max():.3e}, "
          f"median {np.median(err_single):.3e}")
    print(f"    ADS patch expansions    : max {err_ads.max():.3e}, "
          f"median {np.median(err_ads):.3e}, {np.mean(err_ads > TOL) * 100:.1f} % above tol")
