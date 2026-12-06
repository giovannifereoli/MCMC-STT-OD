"""
Case 1 comparison with both STM banks (not a paper figure): the paper bank of Case 1b, along the
batch's least-determined position direction, and the bank of case1_bennu_particle.py 1b
--bank-dir full, along the principal axis of the normalized full batch covariance (top
eigenvector of the correlation matrix of cov1). Exact dynamics, STT-2 and the single STM as in
the paper comparison, against its exact reference (case1_comparison.compare).

Usage (from the repository root)
--------------------------------
    python extra/case1_comparison_bankfull.py
    python extra/case1_comparison_bankfull.py --exact NPZ --runs DIR_1A DIR_1B DIR_1B_FULL DIR_STM \
        --out OUT_DIR

Defaults: the paper runs in results/ (exact reference of case1_comparison_261126112203, 1a
261126112204, 1b and stm 261126101730) and extra/results/
case1b_bennu_particle_stmbank_261205133207_bankfull; outputs in
extra/results/case1_comparison_261126112203_bankfull/.

Outputs
-------
- fig_case1_comparison_bankfull.pdf, summary_bankfull.txt: the figure and table of
  case1_comparison.py with a fifth posterior (the full-covariance bank, orange);
- exact_check_bankfull.txt: the exact check of each bank posterior on N_CHECK of its own samples.
  The bank is rebuilt from batch.npz (anchors s, line g, v) with Degree2Gravity +
  STTPropagatorND at order 1 (DOP853, rtol 1e-11, atol 1e-14; anchor positions checked against
  the saved ones). Importance weights w = exp(-(chi2_exact - chi2_bank) / 2) (same priors): ESS,
  the reweighted P(truth lobe) and drN0 quantiles, and |chi2_exact - chi2_bank| per lobe.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

# The script lives in extra/: the project modules and data are in the parent folder
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import case1_comparison as cc  # noqa: E402
import MCMCPlots  # noqa: E402
from STTPropagationND import STTPropagatorND  # noqa: E402
from extra.scenario_ISL_SH2 import Degree2Gravity  # noqa: E402
from case1_bennu_particle import StmBankResiduals  # noqa: E402

N_CHECK = 20000  # samples of each bank posterior in the exact check
IVP = dict(method="DOP853", rtol=1e-11, atol=1e-14)  # Stage 2 of the case runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--exact",
        default=str(ROOT / "results/case1_comparison_261126112203/exact_reference.npz"),
    )
    ap.add_argument(
        "--runs",
        nargs=4,
        metavar=("DIR_1A", "DIR_1B", "DIR_1B_FULL", "DIR_STM"),
        default=[
            str(ROOT / "results/case1a_bennu_particle_stt2_261126112204"),
            str(ROOT / "results/case1b_bennu_particle_stmbank_261126101730"),
            str(ROOT / "extra/results/case1b_bennu_particle_stmbank_261205133207_bankfull"),
            str(ROOT / "results/case1_bennu_particle_stm_261126101730"),
        ],
    )
    ap.add_argument(
        "--out", default=str(ROOT / "extra/results/case1_comparison_261126112203_bankfull")
    )
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cc.ORDER = ["stm", "bank", "bankfull", "stt2", "exact"]
    cc.COLOR["bankfull"] = "#E69F00"  # orange (Okabe-Ito)
    cc.LS["bankfull"] = "-"
    runs = dict(zip(("stt2", "bank", "bankfull", "stm"), map(Path, args.runs)))
    B = {k: np.load(d / "batch.npz") for k, d in runs.items()}
    for k, d in runs.items():
        print(f"[Compare] {k:8s}: {d.name}")
        for key in ("y_obs", "x0_ref1", "x0_true", "prior_sigma", "delta_shift"):
            if not np.allclose(B[k][key], B["stt2"][key], rtol=1e-12, atol=0.0):
                sys.exit(f"{d.name} and {runs['stt2'].name} differ in {key}")
    b = B["stt2"]
    ex = dict(np.load(args.exact))
    if not np.allclose(ex["x0_ref1"], b["x0_ref1"], rtol=1e-12, atol=0.0):
        sys.exit("the exact reference was sampled about a different ref1")
    post = {k: cc.load_run(d) for k, d in runs.items()}
    post["exact"] = cc.load_exact(ex)
    labels = {
        "exact": "Exact dynamics",
        "stt2": "STT-2 (Case 1a)",
        "bank": "Bank, position line",
        "bankfull": "Bank, full-cov. line",
        "stm": "Single STM",
    }
    table = cc.compare(post, b["x0_true"], b["x0_ref1"], labels, out, suffix="_bankfull")
    print("\n" + table)

    # Exact check of the bank posteriors
    x1, tau = b["x0_ref1"], b["tau"]
    R_ref, alpha, delta, omega, w0 = (list(map(float, b["dyn_const"])) + [0.0])[:5]
    grav = Degree2Gravity(R_ref, alpha, delta, omega, w0=w0, max_order=1)
    prop = STTPropagatorND(order=1, f_func=grav.f_func, A_func=grav.A_func, B_funcs={}, n=12)
    logp = cc.ExactLogPosterior(b)
    e_n = MCMCPlots.rtn_matrix(x1)[2]  # N of the orbit through ref1, as compare()

    def drn(X):
        return 1e3 * (X[:, :3] - x1[:3]) @ e_n

    h_ex = drn(post["exact"][0])
    tru = float(drn(b["x0_true"][None])[0])
    # Lobe split as compare(): minimum of the smoothed exact drN0 marginal between truth and batch
    hb = np.linspace(*cc._extent([drn(post[m][0]) for m in post]), 241)
    hc = 0.5 * (hb[1:] + hb[:-1])
    dens = gaussian_filter(np.histogram(h_ex, bins=hb, density=True)[0], 2.0)
    between = (hc > min(tru, 0.0)) & (hc < max(tru, 0.0))
    split = float(hc[between][np.argmin(dens[between])])

    rng = np.random.default_rng(1)
    lines = [
        f"Exact check of the bank posteriors ({N_CHECK} samples each; w = exp(-(chi2_exact - "
        f"chi2_bank)/2); lobe split drN0 = {split:.1f} m)",
        f"{'bank':<24s}{'ESS':>8s}{'ESS/n':>8s}{'P(truth) bank':>15s}{'P(truth) rew.':>15s}"
        f"{'|dchi2| 50/95 % batch lobe':>28s}{'truth lobe':>22s}{'drN0 2.5/50/97.5 rew.':>26s}",
    ]
    for k in ("bank", "bankfull"):
        bb = B[k]
        s, g, sl, v = bb["bank_s"], bb["bank_g"], float(bb["bank_sl"]), bb["bank_v"]
        dk = s[:, None] * v[None, :]
        r, phi = [], []
        for d in dk:
            sol, stts = prop.propagate(x0=x1 + d, t_eval=tau, show_progress=False, **IVP)
            r.append(sol.y[:3].T)
            phi.append(stts[1][:, :3, :])
        r = np.array(r)
        dr = 1e3 * np.abs(r - bb["bank_r"]).max()
        print(f"[Check] {k}: rebuilt anchors vs saved, max |dr| {dr:.1e} m")
        if dr > 1e-2:
            raise RuntimeError(f"{k}: the rebuilt bank does not reproduce the run ({dr} m)")
        bk = StmBankResiduals(
            s, g, sl, dk, r, np.array(phi), bb["y_obs"], bb["sc_pos"], tuple(bb["sigma"]),
            bb["obs_weights"],
        )
        X = post[k][0]
        X = X[rng.choice(X.shape[0], min(N_CHECK, X.shape[0]), replace=False)]
        D = X - x1
        c2b = np.array([np.sum(bk(d) ** 2) for d in D])
        c2e = np.concatenate(
            [np.sum(logp.residuals(D[a : a + 256]) ** 2, axis=1) for a in range(0, D.shape[0], 256)]
        )
        dchi = c2e - c2b
        fin = np.isfinite(dchi)  # NaN: the exact trajectory hits Bennu
        lw = np.where(fin, -0.5 * dchi, -np.inf)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        ess = 1.0 / np.sum(w * w)
        h = drn(X)
        tl = h > split if tru > split else h < split
        o = np.argsort(h)
        cw = np.cumsum(w[o])
        q = [h[o][min(np.searchsorted(cw, p), h.size - 1)] for p in (0.025, 0.5, 0.975)]
        db, dt = np.abs(dchi[fin & ~tl]), np.abs(dchi[fin & tl])
        lines.append(
            f"{labels[k]:<24s}{ess:>8.0f}{ess / h.size:>8.3f}{tl.mean():>15.3f}{w[tl].sum():>15.3f}"
            f"{np.percentile(db, 50):>13.2f}{np.percentile(db, 95):>15.1f}"
            f"{np.percentile(dt, 50):>11.1f}{np.percentile(dt, 95):>11.1f}"
            f"{'  '.join(f'{x:+.1f}' for x in q):>26s}"
        )
    pe = np.percentile(h_ex, [2.5, 50, 97.5])
    lines.append(
        f"{'Exact dynamics':<24s}{'':>8s}{'':>8s}{np.mean(h_ex > split):>15.3f}{'':>15s}"
        f"{'':>28s}{'':>22s}{'  '.join(f'{x:+.1f}' for x in pe):>26s}"
    )
    txt = "\n".join(lines)
    print("\n" + txt)
    MCMCPlots.write_output(out / "exact_check_bankfull.txt", (txt + "\n").encode(), tag="Check")


if __name__ == "__main__":
    main()
