"""
STT anchor bank placed by the sampler.

A single STT expansion about a reference is accurate only near it. When the
posterior reaches farther than that, the expansion makes the far part look
worse than it is, the sampler does not go there, and the posterior comes out
truncated. `STTAnchorBank` keeps several expansions ("anchors") and evaluates an
offset with the nearest one. `refine` places the anchors where the sampler goes,
in rounds, in the spirit of local-approximation MCMC (Conrad, Marzouk, Pillai
and Smith 2016, J. Am. Stat. Assoc. 111, 1591): the surrogate is refined only
where the posterior is, and checked against the exact model there.

The bank knows nothing of the problem: a propagator with the `STTPropagatorND`
interface, a reference state, output times, and (for `refine`) three callables
from the user: a sampler round, the exact misfit and the bank's misfit, where
misfit = -2 log-likelihood (the data chi2 for Gaussian errors).

One round of `refine`:

1. Sample the posterior with the current bank, plus frontier points: a
   tempered posterior (likelihood^beta, beta < 1), which reaches past the edge
   of the posterior. `nested_round` builds such a round from a dynesty run of
   an `MCMCModel`; any other sampler works if it returns the same.
2. Evaluate the checked points with the exact model and with the bank. A point
   is off when the misfits differ by more than `tol` and either is within
   `gate` of the best exact misfit seen (a point both call bad is irrelevant).
3. If too many points are off, add anchors at the worst ones (one per region:
   a point that would route to an anchor just added is not used again) and go
   back to 1.

Why frontier points: the bank's error grows steeply away from an anchor, so the
posterior under the bank stops at a wall where the bank is still accurate, and
its samples alone show no error. Tempered points land beyond the wall, where the
exact misfit is low and the bank's is high; an anchor there moves the wall out.
The rounds stop when posterior and frontier points agree with the exact model:
the edge of the posterior is then real, not the bank's.

No symmetry, coordinates or posterior shape are assumed. The cost is one STT
propagation per anchor and one exact evaluation per checked point.
"""

import numpy as np


class STTAnchorBank:
    """
    STT expansions about several anchors, an offset evaluated with the nearest.

    Parameters
    ----------
    propagator : object
        STT propagator with the `STTPropagatorND` interface: ``order`` and
        ``propagate(x0, t_eval, show_progress, **options) -> (sol, stts)``,
        ``sol.y`` (state rows first) and ``stts[k]`` of shape
        (n_steps, n, n, ...) (e.g. `STTPropagatorND`, `STTPropagatorHeyoka`).
    x_ref : array_like of shape (n,)
        Reference state; anchors and deviations are offsets dx from it.
    t_eval : array_like
        Output times of every expansion.
    ivp_options : dict, optional
        Integrator options of the anchor propagations.
    rows : int, optional
        Number of leading state rows kept (e.g. the dynamical states when the
        state also carries constant parameters). Default: all.
    scale : array_like of shape (n,), optional
        Per-parameter scale of the routing distance ||(dx - dx_a) / scale||.
        Default: ones. `refine` sets it to the standard deviations of all the
        points it has checked (the explored region: it only grows, so the
        anchors' regions stay put from round to round).

    Attributes
    ----------
    anchors : ndarray of shape (n_anchors, n)
        Anchor offsets dx_a.
    history : list of dict
        One entry per `refine` round (see `refine`).
    """

    def __init__(self, propagator, x_ref, t_eval, ivp_options=None, rows=None, scale=None):
        self.prop = propagator
        self.x_ref = np.asarray(x_ref, float).reshape(-1)
        self.t_eval = np.asarray(t_eval, float).reshape(-1)
        self.ivp = dict(ivp_options or {})
        self.n = self.x_ref.size
        self.rows = self.n if rows is None else int(rows)
        self.scale = np.ones(self.n) if scale is None else np.asarray(scale, float).reshape(-1)
        self._A = np.zeros((0, self.n))
        self._exp = []          # (nominal (n_steps, rows), stts {k: (n_steps, rows, n, ...)})
        self.history = []

    # ------------------------------------------------------------------
    # Anchors
    # ------------------------------------------------------------------
    @property
    def anchors(self):
        """ndarray of shape (n_anchors, n): anchor offsets dx_a."""
        return self._A.copy()

    @property
    def n_anchors(self):
        """int: Number of anchors."""
        return self._A.shape[0]

    def add_expansion(self, dx_anchor, sol, stts):
        """
        Add an anchor from an existing propagation.

        Parameters
        ----------
        dx_anchor : array_like of shape (n,)
            Anchor offset from x_ref.
        sol : OdeResult
            Its propagation (``sol.y[:rows]`` is the nominal trajectory).
        stts : dict
            Its STTs, ``stts[k]`` of shape (n_steps, >= rows, n, ...).

        Returns
        -------
        int
            Index of the new anchor.
        """
        nom = np.ascontiguousarray(np.asarray(sol.y)[: self.rows].T)
        stt = {k: np.ascontiguousarray(np.asarray(v)[:, : self.rows]) for k, v in stts.items()}
        self._A = np.vstack([self._A, np.asarray(dx_anchor, float).reshape(1, -1)])
        self._exp.append((nom, stt))
        return self.n_anchors - 1

    def add(self, dx_anchor):
        """
        Propagate the STTs about x_ref + dx_anchor and add it as an anchor.

        Parameters
        ----------
        dx_anchor : array_like of shape (n,)
            Anchor offset from x_ref.

        Returns
        -------
        int or None
            Index of the new anchor; None if the propagation raised or stopped
            before the last output time.
        """
        dx_anchor = np.asarray(dx_anchor, float).reshape(-1)
        try:
            sol, stts = self.prop.propagate(self.x_ref + dx_anchor, self.t_eval,
                                            show_progress=False, **self.ivp)
        except Exception:
            return None
        if getattr(sol, "status", 0) != 0 or sol.t.size != self.t_eval.size:
            return None
        return self.add_expansion(dx_anchor, sol, stts)

    def nearest(self, dx):
        """
        Anchor an offset is evaluated with.

        Parameters
        ----------
        dx : array_like of shape (n,)
            Offset from x_ref.

        Returns
        -------
        int
            Index of the anchor nearest in ||(dx - dx_a) / scale||.
        """
        if self.n_anchors == 1:
            return 0
        d = (self._A - np.asarray(dx, float).reshape(1, -1)) / self.scale
        return int(np.argmin(np.einsum("ij,ij->i", d, d)))

    def trajectory(self, dx):
        """
        STT estimate of the trajectory of x_ref + dx.

        Parameters
        ----------
        dx : array_like of shape (n,)
            Offset from x_ref.

        Returns
        -------
        ndarray of shape (n_steps, rows)
            Expansion about the nearest anchor, every order of the propagator.
        """
        dx = np.asarray(dx, float).reshape(-1)
        i = self.nearest(dx)
        nom, stt = self._exp[i]
        d = dx - self._A[i]
        out = nom + np.einsum("tij,j->ti", stt[1], d)
        fact = 1.0
        for k in range(2, self.prop.order + 1):
            fact *= k
            T = stt[k]
            for _ in range(k):
                T = T @ d                       # contract the last index
            out = out + T / fact
        return out

    # ------------------------------------------------------------------
    # Refinement by the sampler
    # ------------------------------------------------------------------
    def select(self, DX, err, tol, k_max):
        """
        New anchors among checked samples: the worst, one per region.

        Parameters
        ----------
        DX : ndarray of shape (m, n)
            Checked samples (offsets from x_ref).
        err : ndarray of shape (m,)
            Bank minus exact misfit (0 for points not to use; non-finite: the
            exact evaluation failed, never an anchor).
        tol : float
            Samples with ``|err| <= tol`` are not used.
        k_max : int
            Maximum number of anchors returned.

        Returns
        -------
        list of ndarray of shape (n,)
            Offsets of the new anchors. After each pick, the samples nearer to
            it than to any earlier anchor are covered and not picked again.
        """
        DX = np.asarray(DX, float)
        S = DX / self.scale
        A = self._A / self.scale
        dmin = np.min(np.sum((S[:, None, :] - A[None]) ** 2, axis=-1), axis=1)
        aerr = np.where(np.isfinite(err), np.abs(err), -1.0)
        covered = np.zeros(DX.shape[0], bool)
        picked = []
        for i in np.argsort(-aerr):
            if len(picked) >= k_max or aerr[i] <= tol:
                break
            if covered[i]:
                continue
            picked.append(DX[i].copy())
            d_new = np.sum((S - S[i]) ** 2, axis=1)
            covered |= d_new < dmin
            dmin = np.minimum(dmin, d_new)
        return picked

    def refine(self, sample, misfit_exact, misfit_bank, tol=2.0, gate=100.0, k_max=6, n_check=1000,
               frac_stop=0.01, max_rounds=15, max_anchors=100, seed=0, on_round=None,
               verbose=True):
        """
        Place anchors where the sampler goes, in rounds (see the module docstring).

        Parameters
        ----------
        sample : callable
            ``sample() -> DX`` or ``(DX, DX_frontier)``: posterior samples
            (offsets from x_ref) drawn with the current bank, and optionally
            frontier points (e.g. tempered posterior samples; see
            `nested_round`), all checked.
        misfit_exact : callable
            ``misfit_exact(DX) -> (k,)``: -2 log-likelihood of offsets with the
            exact model (vectorized; NaN where the evaluation failed).
        misfit_bank : callable
            ``misfit_bank(DX) -> (k,)``: the same with the bank.
        tol : float, optional
            A checked point is off when ``|misfit_bank - misfit_exact| > tol``
            and it is relevant (see `gate`).
        gate : float, optional
            A point is relevant when the exact or the bank misfit is below the
            best exact misfit seen plus `gate` (a failed exact evaluation is
            relevant if the bank's misfit is).
        k_max : int, optional
            Maximum anchors added per round.
        n_check : int, optional
            Samples checked exactly per round.
        frac_stop : float, optional
            Stop when at most this fraction of the checked points is off.
        max_rounds : int, optional
            Maximum number of rounds.
        max_anchors : int, optional
            Stop when the bank holds this many anchors.
        seed : int, optional
            Seed of the checked-sample choice.
        on_round : callable, optional
            ``on_round(round, DX)`` after each round's sampling (diagnostics).
        verbose : bool, optional
            Print one line per round.

        Returns
        -------
        list of dict
            `history`: per round ``round``, ``n_anchors`` (used in the round),
            ``frac_off`` (all checked points), ``frac_off_frontier``,
            ``median_abs_err`` and ``ess`` (importance ESS of exact / bank) on
            the checked posterior samples, ``n_added``.
        """
        rng = np.random.default_rng(seed)
        floor = np.inf                                   # best exact misfit seen
        pool = [0, np.zeros(self.n), np.zeros(self.n)]   # count, sum, sum of squares of checked points
        for r in range(max_rounds):
            out = sample()
            DX, DF = (out if isinstance(out, tuple) else (out, None))
            DX = np.asarray(DX, float)
            if on_round is not None:
                on_round(r, DX)
            idx = rng.choice(DX.shape[0], size=min(n_check, DX.shape[0]), replace=False)
            D = DX[idx]
            n_post = D.shape[0]
            if DF is not None and len(DF):
                D = np.vstack([D, np.asarray(DF, float)])
            c_ex = np.asarray(misfit_exact(D), float)
            c_su = np.asarray(misfit_bank(D), float)
            if np.isfinite(c_ex).any():
                floor = min(floor, float(np.nanmin(c_ex)))
            pool[0] += D.shape[0]
            pool[1] += D.sum(axis=0)
            pool[2] += (D ** 2).sum(axis=0)
            err = c_su - c_ex
            relevant = np.fmin(c_ex, c_su) < floor + gate   # fmin: a NaN exact misfit defers to the bank
            off = relevant & ~(np.abs(err) <= tol)          # NaN error counts as off
            e_p = err[:n_post]
            lw = np.where(np.isfinite(e_p), 0.5 * e_p, -np.inf)
            w = np.exp(lw - np.max(lw[np.isfinite(lw)])) if np.isfinite(lw).any() else np.zeros_like(lw)
            ess = float(w.sum() ** 2 / np.sum(w ** 2)) if w.sum() > 0 else 0.0
            n_front = D.shape[0] - n_post
            rec = dict(round=r, n_anchors=self.n_anchors, frac_off=float(off.mean()),
                       frac_off_frontier=float(off[n_post:].mean()) if n_front else 0.0,
                       median_abs_err=float(np.nanmedian(np.abs(e_p))), ess=ess, n_added=0)
            self.history.append(rec)
            done = rec["frac_off"] <= frac_stop or self.n_anchors >= max_anchors
            if not done:
                var = pool[2] / pool[0] - (pool[1] / pool[0]) ** 2
                self.scale = np.sqrt(np.maximum(var, 1e-300))
                new = self.select(D, np.where(off, err, 0.0), tol, min(k_max, max_anchors - self.n_anchors))
                rec["n_added"] = sum(self.add(d) is not None for d in new)
                done = rec["n_added"] == 0
            if verbose:
                print(f"[Anchors] round {r}: {rec['n_anchors']} anchors; off by > {tol:g} in misfit: "
                      f"{off[:n_post].mean() * 100:.1f} % of {n_post} posterior samples, "
                      f"{rec['frac_off_frontier'] * 100:.1f} % of {n_front} frontier points; posterior median "
                      f"|err| {rec['median_abs_err']:.3g}, ESS {ess:.0f}; added {rec['n_added']}", flush=True)
            if done:
                break
        return self.history


def tempered_resample(samples, logl, weights, beta, n, seed=0):
    """
    Draw from a tempered posterior (likelihood^beta) out of nested-sampling output.

    Parameters
    ----------
    samples : ndarray of shape (m, n_dim)
        Nested-sampling points (dead and final live points).
    logl : ndarray of shape (m,)
        Their log-likelihoods.
    weights : ndarray of shape (m,)
        Their posterior importance weights (beta = 1).
    beta : float
        Inverse temperature, 0 < beta <= 1.
    n : int
        Number of points drawn.
    seed : int, optional
        Seed of the draw.

    Returns
    -------
    ndarray of shape (n, n_dim)
        Points drawn with weights proportional to ``weights * L^(beta - 1)``
        (with replacement).
    """
    logl = np.asarray(logl, float)
    with np.errstate(divide="ignore"):
        lw = np.log(np.asarray(weights, float)) + (beta - 1.0) * logl
    lw[~np.isfinite(lw)] = -np.inf
    w = np.exp(lw - lw.max())
    w /= w.sum()
    idx = np.random.default_rng(seed).choice(w.size, size=n, replace=True, p=w)
    return np.asarray(samples, float)[idx]


def nested_round(model, nlive=250, dlogz=0.5, beta=0.1, n_frontier=1000, to_offset=None, seed=0,
                 on_frontier=None, **run_kwargs):
    """
    Sampler round for `STTAnchorBank.refine`: a dynesty run of an `MCMCModel`.

    Parameters
    ----------
    model : MCMCModel
        Model whose likelihood uses the bank (``run_nested`` and its outputs
        ``samples``, ``nested_samples``, ``nested_logl``, ``nested_weights``).
    nlive, dlogz : optional
        Live points and stopping tolerance of each round's run.
    beta : float, optional
        Inverse temperature of the frontier points (0 < beta < 1).
    n_frontier : int, optional
        Frontier points per round.
    to_offset : callable, optional
        Map of the model's parameters to the bank's offsets dx (vectorized
        over rows). Default: identity.
    seed : int, optional
        Seed of the runs and of the frontier draws (+ the round number).
    on_frontier : callable, optional
        ``on_frontier(DX_frontier)`` (diagnostics).
    **run_kwargs
        Further `MCMCModel.run_nested` arguments.

    Returns
    -------
    callable
        ``sample() -> (DX, DX_frontier)``: equal-weight posterior samples and
        frontier points, as offsets.
    """
    to_offset = (lambda X: X) if to_offset is None else to_offset
    run_kwargs.setdefault("print_every", 10**9)      # quiet rounds
    count = [0]

    def sample():
        model.run_nested(nlive=nlive, dlogz=dlogz, seed=seed, **run_kwargs)
        count[0] += 1
        front = tempered_resample(model.nested_samples, model.nested_logl, model.nested_weights,
                                  beta, n_frontier, seed=seed + count[0])
        DX, DF = to_offset(np.asarray(model.samples, float)), to_offset(front)
        if on_frontier is not None:
            on_frontier(DF)
        return DX, DF

    return sample
