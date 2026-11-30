# Bayesian Orbit Determination via Markov Chain Monte Carlo with High-Order Flow Expansions

**Giovanni Fereoli<sup>1,2</sup> · Jay W. McMahon<sup>1,2</sup>**  
<sup>1</sup>Ann and H.J. Smead Department of Aerospace Engineering Sciences, University of Colorado Boulder  
<sup>2</sup>Colorado Center for Astrodynamics Research (CCAR), University of Colorado Boulder  

---

## Overview

This project introduces a **Bayesian orbit determination framework** for highly nonlinear and weakly observable small-body environments, accelerated using **high-order State Transition Tensors (STTs)**.

The methodology enables efficient posterior sampling by replacing repeated nonlinear propagation with a locally valid algebraic deviation map about a reference trajectory. The framework integrates:

- **Markov Chain Monte Carlo (MCMC)** posterior sampling  
- **STT-based fast likelihood evaluation**  
- **Batch least-squares warm starts** (square-root information filter)  
- **State-space whitening for correlated parameters**  
- **Standard convergence diagnostics**

The framework is demonstrated on **radio-only and angles-only orbit determination case studies** in the vicinity of asteroid 101955 Bennu: a particle ejected from the surface (Case 1) and a radio probe on a low orbit (Cases 2 and 3).


---

## Paper cases

Each paper case has one script at the repository root and one results folder in `results/`. The folder name starts with the case label, and the timestamp is the run time (`YYMMDDHHMMSS`).

| Case | Script | Results | Setup |
| --- | --- | --- | --- |
| 1a | `case1_bennu_particle.py 1a` | `results/case1a_bennu_particle_stt2_261126112204/` | Particle launched from near Bennu's equator (lat 3°), OSIRIS-REx optical angles (RA/Dec, 22 images over 1.5 h) taken from below the south pole, along the spin axis. Over 2000 noise and reference seed pairs, the cost along the launch height has two minima in 7.1 % of the realizations, and the batch (SRIF, full rank) stops in the wrong one in 5.1 %, 40 % of those with two minima (see [Seed Monte Carlo](#seed-monte-carlo-case-1)). The realization shown is one example: the batch converges to a shallow local minimum 26 m from the truth (cost 2.5 above the best fit). Second-order STT likelihood: the posterior has two lobes, one at the batch and one at the truth |
| 1b | `case1_bennu_particle.py 1b` | `results/case1b_bennu_particle_stmbank_261126101730/` | Case 1a with first-order STMs only: a bank of 21 STMs along the batch's least-determined position direction. It also shows both lobes |
| 1 (comparison) | `case1_comparison.py` | `results/case1_comparison_261126112203/` | The Case 1 posterior under four likelihoods: exact dynamics (sampled by this script), STT-2 (1a), STM bank (1b) and a single STM about the batch (`results/case1_bennu_particle_stm_261126101730/`, from `case1_bennu_particle.py stm`). Only the exact, STT-2 and bank likelihoods find the truth lobe |
| 1 (seed MC) | `case1_seed_mc.py` | `results/case1_seed_mc_261127000315/` | The Case 1b batch over 2000 other noise and reference seed pairs: how often the cost along the launch height has two minima, and how often the batch stops in the wrong one (see [Seed Monte Carlo](#seed-monte-carlo-case-1)) |
| 2a | `case2_bennu_popper.py` (`CASE = "2a"`) | `results/case2a_bennu_popper_261126094521/` | Radio probe released by a spring onto a low polar orbit about Bennu, one-way Doppler from OSIRIS-REx (24 h), Gaussian priors on the degree-2 coefficients. The C22–S22 posterior is non-Gaussian (a crescent). Adds the GMM + STM propagation to 48 h |
| 2b | `case2_bennu_popper.py` (`CASE = "2b"`) | `results/case2b_bennu_popper_uniform_261126094521/` | Case 2a with uniform (box) priors on C20, C21, S21, C22, S22, without the GMM propagation |
| 3 | `case3_bennu_popper_hierSH.py` | `results/case3_bennu_popper_hierSH_261129151236/` | Case 2a data with a degree-2 prior whose covariance is too small. The a priori is unbiased (the truth plus a draw at σ<sub>true</sub> = 3e-4), but the fixed prior sd σ<sub>fix</sub> = 3e-5 is 10 times too small. One prior scale σ<sub>SH</sub> for the five degree-2 coefficients is sampled with the other parameters, under a log-normal hyperprior centred on σ<sub>fix</sub>. The SRIF with the fixed prior leaves the truth outside (up to 16 σ off, 44 m in position). The MCMC raises σ<sub>SH</sub> to 7.3 σ<sub>fix</sub> and contains the truth within 2 σ (see [Hierarchical SH prior](#hierarchical-sh-prior-case-3)) |
| 3 (coverage) | `case3_coverage.py` | `results/case3_coverage_261129180224/` | The Case 3 setup over 2000 realizations of the noise, the state a priori and the degree-2 a priori, in the linear-Gaussian model: how often the fixed-prior SRIF and the hierarchical posterior contain the truth, and how often the χ² test flags the fixed prior (see [Coverage of Case 3](#coverage-of-case-3)). The self-check, with σ<sub>SH</sub> drawn from the hyperprior, is in `results/case3_coverage_261129180311_selfcheck/` |
| Extra | `extra_ryugu_probe.py` | `results/extra_ryugu_probe_261122091827/` | Ryugu-shaped body (polyhedron, scaled to 289P/Blanpain size, Sun + SRP), ejected particle observed by a nearby spacecraft (angles), GMM + STM propagation |
| STT benchmark | `stt_benchmark.py` | `results/stt_benchmark_261119213307/` | STT orders 1–3 against the full nonlinear likelihood on the samples of an MCMC chain (two-body, angles) |

Run the scripts from the repository root:

```bash
python case1_bennu_particle.py 1a            # Case 1a (STT-2 likelihood)
python case1_bennu_particle.py 1b            # Case 1b (bank of STMs)
python case1_bennu_particle.py stm           # single STM, for the comparison
python case1_comparison.py                   # samples the exact reference (4 seeds in parallel, up to 10^6 steps each, ~9 h), compares
python case1_comparison.py --exact results/case1_comparison_<stamp>/exact_reference.npz
python case1_seed_mc.py                      # seed Monte Carlo of the Case 1 batch (2000 realizations, ~25 min on 8 processes)
python case2_bennu_popper.py                 # Case 2a or 2b, set CASE in the settings
python case3_bennu_popper_hierSH.py          # Case 3 (--quick: 3000-step test, folder + _quick)
python case3_coverage.py                     # coverage of Case 3 (2000 realizations, ~1 min; --hyperprior-truth: self-check)
```

`case1_comparison.py` takes the newest 1a, 1b and stm folders, or the ones given with `--runs DIR_1A DIR_1B DIR_STM`. With `--exact` it reuses an exact reference and writes the figure and the table next to it. `case1_bennu_particle.py <case> --post <folder>` redoes only the post-processing of a finished run (the clean RTN corner and the summary).

To redraw the figures from a saved chain without sampling again, set `LOAD_CHAIN` in the script to that folder's `chain.npz`. For Case 2, also set `CASE` to the case of that run. For the STT benchmark, `LOAD_BENCHMARK` does the same for `benchmark.npz`.

All the paper cases share the integration and MCMC settings: DOP853 with `rtol = 1e-11`, `atol = 1e-14` for every propagation; 128 walkers started from N(batch, batch covariance) (spread 1 in the batch-whitened coordinates, seeded with `SEED_WALKERS = 7`); at least 100000 steps, then on in blocks of 50000 until the run spans 50 integrated autocorrelation times τ (at most 10<sup>6</sup> steps); burn-in 2 τ<sub>max</sub> and thinning 0.5 τ<sub>min</sub>. Walkers whose median log-posterior is more than 100 below the ensemble median (stranded) are left out of τ and of the statistics.

Bennu's rotation is the IAU model of the SPICE kernel `bennu_v17.tpc` (frame `IAU_BENNU`: pole RA 85.45864°, Dec −60.36468°, period 4.296004 h, prime meridian W(t) from the kernel). The body-fixed launch sites and the degree-2 field are in that frame.

The MCMC runs on all the CPUs. To share the machine between runs, set the environment variable `MCMC_PROCS` to the number of processes of each run (the chain does not depend on it). Run unattended jobs with `MPLBACKEND=Agg`, or `plt.show()` blocks. Each `run.log` has `[Timing]` lines (batch, STT/STM propagation, MCMC sampling with ms per step and per evaluation, total), and `chain.npz` stores `run_wall_s` and `n_procs`.

`case2_bennu_popper.py` imports its degree-2 dynamics and helpers from `extra/scenario_ISL_SH2.py`. The SPICE kernels in `data/kernels/` are not tracked.

### Seed Monte Carlo (Case 1)

Over 2000 noise and reference seed pairs, the cost along the launch height has two minima in 7.1 % of the realizations, and the batch stops in the wrong minimum in 5.1 %: 40 % of the realizations with two minima. The Case 1 realization (noise seed 395, reference seed 239) is one example, chosen among them so that the batch stops in the minimum farther from the truth.

`case1_seed_mc.py` repeats the Case 1b batch over 2000 fresh seed pairs (noise 100000–101999, reference 200000–201999). The geometry, priors and batch settings are those of the 1b run (SRIF, full rank, step halving, `max_iter` 30). For each realization it does three things:

- **Batch.** `BatchLSQ.gn_with_stm` runs as is. Only its propagator changes: the exact degree-2 dynamics with a central-difference STM. This reproduces the saved 1b batch exactly (`--validate`) in 0.1 s.
- **Continuation.** The same Gauss–Newton runs 300 more iterations from the batch result. This separates a converged batch from one that stopped at 30 iterations.
- **Profile.** It profiles the cost J = −2 ln p along the launch height h<sub>0</sub> (−60 to 80 m, step 1 m), minimizing over the other 11 coordinates, then refines each local minimum.

The run took 23.2 min on 8 processes, a median of 5.3 s per realization on one core. The table gives 95 % binomial intervals. A second minimum counts when its barrier is at least 0.5 in J.

| Result | Rate |
| --- | --- |
| Profile with two or more minima | 7.1 % ± 1.1 (13.5 % counting barriers < 0.5) |
| Batch converged at the best fit | 87.8 % ± 1.4 |
| Batch converged at another minimum | 5.1 % ± 1.0 (farther from the truth than the best fit, as in Case 1: 1.8 % ± 0.6) |
| Batch stopped short at 30 iterations, still descending | 4.6 % ± 0.9 |
| Reference trajectory falls back to Bennu (batch fails) | 2.5 % ± 0.7 |
| Batch at the wrong minimum, given two minima | 40.1 % ± 8.1 |
| As in Case 1: farther minimum, 2–3 above the best fit, ≥ 20 m away | 0.2 % ± 0.2 (5 of 2000) |

The Case 1 realization is rare on both counts:

- **Its reference.** It sits +80.4 m along the pole (3.0 σ). None of the 2000 Monte Carlo references is that far.
- **Its outcome.** The rate of batches stopping at the farther minimum grows with the reference offset, from 0 % below −50 m to 6.4 % above +50 m.

`summary.txt` has the full table, including the rates by reference offset. To redo the summary and the figure from a finished run, without running the batches again, use:

```bash
python case1_seed_mc.py --load results/case1_seed_mc_<stamp>/mc.npy
```

### Valley coordinates (`--valley`)

The Case 1 posteriors, and those of the former Case 3 on the particle data (Case 3 (particle), now in `extra/`, see [Other runs](#other-runs)), have two lobes along a bent valley in launch height. The stretch move mixes slowly between them: τ grows with the run, and the runs above stop at 10<sup>6</sup> steps with n/τ = 11–14.

The `--valley` option samples the same posterior in valley-straightening coordinates. It is available in `case1_bennu_particle.py`, `case1_comparison.py` and `extra/case3_bennu_particle_hierSH.py`, and is off by default. The coordinates come from a triangular transport map of the batch-whitened coordinates z:

z = h e + Q (y\*(h) + C(h) w)

- h is the coordinate along the batch's least-determined position direction (the top eigenvector of the position block of the batch covariance).
- y\*(h) is the profile path: the best other coordinates at fixed h, from Levenberg–Marquardt on the likelihood and prior residuals, with step 0.1, until the profile falls 25 below its best.
- C(h) is the Cholesky factor of the Gauss–Newton conditional covariance there.

The log-posterior gets the Jacobian term log |dz/dv| = Σ log diag C(h). The walkers move in v = (h, w), with the stretch move and the shared settings above. The chain is mapped back to z before τ, burn-in, thinning and saving, so the outputs have the same form as without the option. In the library, `MCMCModel.setup_valley_map` builds the map, using `MCMC.ValleyMap` and `MCMC.build_valley_map`. `chain.npz` stores the map.

```bash
python case1_bennu_particle.py 1a --valley
python case1_bennu_particle.py 1b --valley
python case1_comparison.py --valley --exact-only       # exact reference in valley coordinates
python case1_comparison.py --valley --exact results/case1_comparison_<stamp>_valley/exact_reference.npz --runs DIR_1A_VALLEY DIR_1B_VALLEY DIR_STM
python extra/case3_bennu_particle_hierSH.py --valley
```

Results (the single STM posterior is Gaussian and keeps its plain run). The Case 1 valley runs stopped at the 100000-step minimum; Case 3 (particle) mixes more slowly (τ 1800–4700 in every coordinate) and needed 250000 steps; the map straightens only the launch-height valley, and the three log σ<sub>g</sub> coordinates enter it through the Gaussian conditional C(h) only. The MCMC time is the wall time with other runs sharing the machine.

| Case | Results | τ<sub>max</sub> [steps] | n/τ | MCMC time (stretch run, 10<sup>6</sup> steps) |
| --- | --- | --- | --- | --- |
| 1a | `results/case1a_bennu_particle_stt2_261126201332_valley/` | 299 | 335 | 0.43 h on 3 processes (7.13 h) |
| 1b | `results/case1b_bennu_particle_stmbank_261126193440_valley/` | 255 | 392 | 0.55 h on 3 processes (4.66 h on 5) |
| 1 (comparison) | `results/case1_comparison_261126200658_valley/` | 329–341 (exact, 4 seeds) | 294 | 0.89 h per seed on one process (8.69 h) |
| 3 (particle) | `extra/results/case3_bennu_particle_hierSH_261126204031_valley/` | 4747 | 53 | 0.56 h on 5 processes, 250000 steps (3.73 h on 5) |

The two samplers agree on the posterior shape: the corner plots of the 1b runs match. The valley runs give the converged lobe shares:

| Likelihood | P(truth lobe), stretch, 10<sup>6</sup> steps | P(truth lobe), valley |
| --- | --- | --- |
| Exact dynamics | 0.694 (seeds 0.669–0.714) | 0.741 (seeds 0.739–0.743) |
| STT-2 (1a) | 0.517 | 0.592 |
| Bank of 21 STMs (1b) | 0.718 | 0.747 |
| Single STM | 0.001 | 0.001 |

For Case 3 (particle) the per-group SH scales σ<sub>g</sub> agree between the two samplers to within 2 % (zonal 4.32e-4 vs 4.38e-4, tesseral 1.99e-16 vs 2.01e-16, sectoral 1.50e-5 vs 1.49e-5; posterior medians).

### Hierarchical SH prior (Case 3)

Case 3 shows what happens when the prior covariance is too small. With such a prior, the SRIF posterior leaves the truth outside. The hierarchical MCMC widens the prior until the truth is inside.

It uses the Case 2a data. The a priori of the five degree-2 coefficients is unbiased: the truth (`bennu_10_10`) plus a draw from N(0, σ<sub>true</sub>² I), with σ<sub>true</sub> = 3e-4. The analyst fixes the prior sd at σ<sub>fix</sub> = 3e-5, 10 times too small (`SH_SIGMA_FACTOR`). The a priori must carry this error: if it equalled the truth, a tight prior would cost nothing.

The draw uses seed 33 (`SH_APRIORI_SEED`); its RMS deviation from the truth is 8.1 σ<sub>fix</sub>. Seed 33 is the first seed of a linear-Gaussian scan of 200 seeds that meets two conditions. First, every parameter of the hierarchical posterior is within 2 σ of the truth, which holds for 12 % of the seeds. Second, the fixed-prior SRIF passes the χ² test at 1 %. Seed 4 meets the first condition but has χ²/dof 2, so its SRIF would flag the problem itself. Seed 1, the first version, left GM 2.9 σ off (see [Other runs](#other-runs)). A wider or flat hyperprior does not fix that offset: it comes from that draw and the data. [Coverage of Case 3](#coverage-of-case-3) gives the rates over 2000 realizations instead of one draw.

- **SRIF.** The SRIF uses the fixed prior, N(a priori, σ<sub>fix</sub>² I).
- **Hierarchical MCMC.** The MCMC replaces σ<sub>fix</sub> by one unknown scale σ<sub>SH</sub>, shared by the five coefficients. Its hyperprior is ln σ<sub>SH</sub> ~ N(ln σ<sub>fix</sub>, 1.5²), so the analyst's value is the prior guess. It samples σ<sub>SH</sub> with the state and the field.
- **Run.** The run stopped at 650000 steps with n/τ = 51.5 (τ<sub>max</sub> 12631 steps, acceptance 0.10; 0.98 h on 12 processes).

**Prior scale.** The MCMC raises the scale to σ<sub>SH</sub> = 7.3 σ<sub>fix</sub> (16–84 %: 4.9–11.2), against the true 10 and the realized 8.1. P(σ<sub>SH</sub> > σ<sub>fix</sub>) > 0.999. The data see only the five realized deviations of the a priori, so the corner plots mark σ<sub>SH</sub> at their RMS, RMS(C<sub>ap</sub> − C<sub>true</sub>) = 8.1 σ<sub>fix</sub> (legend "RMS A Priori Error", hollow star, dotted line). `fig_hyperposterior` shows both that value and the true 10. The corner plots show σ<sub>SH</sub> as log<sub>10</sub>(σ<sub>SH</sub>/σ<sub>fix</sub>), so 0 is the fixed scale (0.86 for the MCMC median). The SRIF holds σ<sub>SH</sub> at σ<sub>fix</sub>, so it is drawn there: a vermillion line on the σ<sub>SH</sub> diagonal, and on the coefficient × σ<sub>SH</sub> panels its ellipses collapse to a segment at 0 with ticks at ±1, 2, 3 σ (legend "SRIF at the Fixed Scale σ<sub>fix</sub>"; `plot_corner(batch_fixed=...)`, off by default).

| | Truth | A priori | SRIF, fixed prior | Hierarchical MCMC |
| --- | --- | --- | --- | --- |
| C20 | −4.3069e-2 | −4.2949e-2 | −4.2953e-2 ± 3.0e-5 (−3.9 σ) | −4.3048e-2 ± 2.1e-4 (−0.1 σ) |
| C21 | 0 | −1.69e-4 | −1.69e-4 ± 2.5e-5 (+6.7 σ) | −3.8e-5 ± 7.5e-5 (+0.5 σ) |
| S21 | 0 | 1.77e-4 | 1.17e-4 ± 2.7e-5 (−4.4 σ) | −9.3e-5 ± 5.8e-5 (+1.6 σ) |
| C22 | 1.978e-3 | 1.991e-3 | 1.970e-3 ± 2.7e-5 (+0.3 σ) | 1.764e-3 ± 1.5e-4 (+1.5 σ) |
| S22 | −7.07e-4 | −1.178e-3 | −1.170e-3 ± 2.9e-5 (+15.9 σ) | −1.071e-3 ± 2.0e-4 (+1.8 σ) |
| J22 | 2.101e-3 | 2.313e-3 | 2.292e-3 ± 2.6e-5 (−7.2 σ) | 2.058e-3 ± 1.0e-4 (+0.4 σ) |
| λ22 | −9.83° | −15.30° | −15.35° ± 0.38° (+14.7 σ) | −15.57° ± 3.20° (+1.8 σ) |
| \|r0 − r0<sub>true</sub>\| | | | 43.5 m (15–18 σ per Cartesian component) | 38.3 m (median; 1.1–1.7 σ per RTN component) |
| Data χ²/dof | | | 1.22 (exact) | 0.93 at the MAP (STM surrogate; exact 2.21, see below) |

The table gives (truth − estimate) / σ in brackets.

**SRIF.** The SRIF with the fixed prior stays at the a priori. Its sigmas are 2–9 times smaller than the MCMC ones. The truth lies 4–16 σ outside it in C20, C21, S21, S22, J22 and λ22, and 15–18 σ outside it in position. Only C22, whose a priori happens to lie 0.4 σ<sub>fix</sub> from the truth, contains the truth. Its fit gives no warning:
- the residual RMS is 1.04 σ;
- the data χ²/dof is 1.22 (p ≈ 0.08);
- the SH prior χ² is 4.6 for five coefficients.

**MCMC.** The MCMC contains the truth within 2.0 σ in every 1D marginal (the state in RTN) and inside the 3 σ contour of every 2D panel. The largest offsets are vR +2.0 σ, S22 and λ22 +1.8 σ, and S21 +1.6 σ.

**Implementation.** The STMs of the MCMC likelihood are expanded about the MAP with σ<sub>SH</sub> held at its linear-Gaussian prediction (7.4 σ<sub>fix</sub>), and the walkers start there.

**Data χ² at the MAP.** The exact χ²/dof of 2.21 at the MAP is not a bug. It is the error of the STM surrogate.
- The exact χ² is computed correctly: at the expansion point it gives χ²/dof 0.933, the same as the surrogate.
- The MAP is 0.6 σ from the expansion point. Along the segment between them, the surrogate χ² stays at 83–85, while the exact χ² grows as t⁴ to 197 at the MAP (χ²/dof 2.21). The orbit state causes the gap: moving only the state gives 618 (surrogate) against 1123 (exact); moving only the field gives 587 against 576.
- The surrogate posterior is too wide where the exact likelihood bends. Over 1000 posterior samples, the exact χ²/dof has a median of 5.1 (surrogate: 1.04), and the importance check gives ESS 19/1000. Cases 2a and 2b have the same problem (median \|Δχ²\| 341 and 528 over their samples; ESS 93 and 2 of 1000).
- Second-order STTs remove this error. The MCMC with STT-2 (`STT_ORDER = 2`, `results/case3_bennu_popper_hierSH_261129175410_stt2/`) has an exact χ²/dof of 0.95 at its MAP. Over 1000 of its samples, the STT-2 χ² differs from the exact one by a median of 0.09 (90 %: 2.5), and the importance check gives ESS 94/1000.
- The STM error barely moves the marginals. With STT-2, σ<sub>SH</sub> = 7.7 σ<sub>fix</sub> (16–84 %: 5.1–11.7), and the truth is within 2.1 σ in every 1D marginal (vR +2.1 σ, S21 and λ22 +1.7 σ) and inside the 3 σ contour of every 2D panel. The STM error lies along a thin, stiff direction of the state, which the marginals hardly see. See [Second-order STT runs](#second-order-stt-runs-cases-2-and-3).

### Coverage of Case 3

`case3_coverage.py` repeats Case 3 over 2000 realizations (seeds 300000–301999). Each realization draws new noise, a new state a priori and a new degree-2 a priori, with σ<sub>true</sub> = 10 σ<sub>fix</sub> as in Case 3. The script uses the linear-Gaussian model of the Case 3 script, with the data information of the Case 3 Stage-1 solution (`cov1` in `chain.npz`). In each realization it computes the fixed-prior SRIF and the hierarchical posterior (σ<sub>SH</sub> on a grid, the other parameters Gaussian given σ<sub>SH</sub>), and checks whether their central intervals contain the truth. On the Case 3 realization, the model reproduces the Case 3 numbers: σ<sub>SH</sub> = 4.97 / 7.36 / 11.3 σ<sub>fix</sub> (16 / 50 / 84 %) and the fixed-prior C20. The run takes about a minute.

| | SRIF, fixed prior | Hierarchical posterior |
| --- | --- | --- |
| Truth inside the 95 % interval (mean of the 12 parameters, and range) | 17.9 % (13.9–32.9 %) | 90.1 % (87.7–93.2 %) |
| Truth inside the 68 % interval | 9.6 % (7.5–18.9 %) | 60.0 % (56.8–64.7 %) |
| Truth inside the 95 % region in 12-D | 0.0 % | 89.6 % |
| σ<sub>true</sub> inside the 95 % interval of σ<sub>SH</sub> | | 89.5 % |
| Rejected by the χ² test at 5 % (at 1 %) | 72.2 % (59.0 %) | 7.8 % (2.1 %), at the posterior mean |
| Median data χ²/dof | 1.48 | 1.02 |
| Median RMS degree-2 error / σ<sub>true</sub> (a priori: 0.94) | 0.81 | 0.51 |
| Median position error | 20.9 m | 19.8 m |

The rates are known to ±1–2 % (95 % binomial intervals in `summary.txt`).

- **Fixed prior.** Its intervals miss the truth in most realizations. The χ² test at 5 % rejects it in 72 % of them. In the other 28 % the fit passes the test, and the truth is still at least 2.8 σ outside in some parameter (median 10 σ). Case 3 is one of these: its χ²/dof (1.22; 1.25 in the linear model) is below that of 74 % of the realizations.
- **Hierarchical posterior.** It contains the truth in 90 % of the realizations at the 95 % level and 60 % at the 68 % level, a little below nominal. The hyperprior is centred on σ<sub>fix</sub>, 1.5 hyperprior sd below the true scale, so the hyperposterior leans toward σ<sub>fix</sub> (its median is 0.81 of the true σ<sub>SH</sub>). With σ<sub>SH</sub> drawn from the hyperprior (`--hyperprior-truth`), the coverage is nominal: 94.8 % and 66.6 % (12-D: 94.7 %). This checks the computation.
- **Seed choice.** In 67 % of the realizations, every hierarchical marginal is within 2 σ of the truth. The seed scan above, with the Case 3 noise and state a priori held fixed, found 12 %.
- **Limits.** The model is linear, as the STMs are. In the Case 3 realization itself, the truth is 0.5 σ from the Stage-1 solution in orbital energy. The linear model follows the tangent plane, so it puts the truth 400 σ off along the stiffest direction of the Stage-1 covariance (mostly position). This is the curvature of the orbit's constant-energy surface, the same nonlinearity that breaks the STM surrogate above, and it lies outside this study. For the Case 3 realization, the 1D marginals of the model are meaningful (largest hierarchical offset 1.76 σ; 54 % of the realizations have a smaller one), but its 12-D region is not.

### Second-order STT runs (Cases 2 and 3)

The paper runs of Cases 2a, 2b and 3 use STMs (`STT_ORDER = 1`). The `_stt2` folders hold the same runs with second-order STTs (`STT_ORDER = 2`), with the same data, seeds and settings. They check the STM surrogate against the exact dynamics.

| Case | Folder | Exact check, STM → STT-2: ESS of 1000; median \|Δχ²\| | Largest 1D truth offset, STM → STT-2 | Worst 2D truth offset (Mahalanobis), STM → STT-2 | STT-2 run: n/τ, acceptance, MCMC time |
| --- | --- | --- | --- | --- | --- |
| 2a | `results/case2a_bennu_popper_261129182054_stt2/` | 93 → 414; 341 → 0.51 | S21 +1.95 σ → +1.95 σ | 2.37 → 2.32 | 23.8, 0.068, 3.6 h on 4 processes |
| 2b | `results/case2b_bennu_popper_uniform_261129182054_stt2/` | 2 → 441; 528 → 0.33 | S21 +1.96 σ → +1.94 σ | 2.27 → 2.25 | 22.4, 0.066, 3.6 h on 4 processes |
| 3 | `results/case3_bennu_popper_hierSH_261129175410_stt2/` | 19 → 94; 354 → 0.09 | vR +1.99 σ → +2.12 σ | 2.63 → 2.67 | 40.0, 0.064, 3.2 h on 10 processes |

The offsets are (truth − median) / sd, with the state in RTN.

- **Posteriors.** The STT-2 posteriors are close to the STM ones, and every conclusion holds. The position sd grows by 6–30 % (Case 2a: R 11.7 → 14.5 m, N 78 → 86 m). The C22–S22 crescent stays: its curvature, C22 along S22, goes from 4.1 to 4.9 in Case 2a and from 4.9 to 5.8 in Case 2b. GM keeps its skew (+1.1 in both cases, against +1.4 and +1.5 with STMs), and its tail gets lighter, not heavier (excess kurtosis 1.1 and 0.8, against 2.3 and 3.3). In Case 3, σ<sub>SH</sub> = 7.7 σ<sub>fix</sub> (16–84 %: 5.1–11.7), against 7.3 (4.9–11.2) with STMs.
- **GMM prediction (2a).** At +48 h, the GMM + STM prediction from the STT-2 samples is 6–7 % wider per axis than the exact propagation of those samples. From the STM samples it is within 1 %.
- **Mixing.** The stretch move mixes the STT-2 posteriors much worse. The acceptance falls to 0.06–0.07, against 0.23 (Cases 2a, 2b) and 0.10 (Case 3) with STMs. τ grows 20 times in Cases 2a and 2b, and 2 times in Case 3. All three runs stopped at the 10⁶-step cap, with n/τ of 22–40, below the target of 50 (R̂ ≤ 1.10). Reaching n/τ = 50 takes about 2.2×10⁶ steps in Cases 2a and 2b (about 8 h each on 4 processes) and at least 1.3×10⁶ in Case 3, or a better move.

### What is in each results folder

Every MCMC folder has `chain.npz` (the MCMC chain), and every folder has one figure per `fig_*.pdf` file. Most also have `run.log`, the screen output of the run.

| File | Content | Cases |
| --- | --- | --- |
| `fig_scene_orbit.pdf` | The probe's orbit about Bennu and the spacecraft | 2a, 2b |
| `fig_scene_body_fixed.pdf` | The particle's trajectory in the body-fixed frame, on the shape model | 1a, 1b, stm, 3 (particle), Extra |
| `fig_observation_geometry.pdf` | Measurement geometry over the arc | all but 3 and the benchmark |
| `fig_postfit_residuals.pdf` | Post-fit residuals of the batch and of the MCMC | all but the benchmark |
| `fig_mcmc_traces.pdf`, `fig_mcmc_autocorrelation.pdf` | Walker traces and autocorrelation | all |
| `fig_corner.pdf`, `fig_corner_prior.pdf` | Corner plot of the estimated parameters, without and with the prior | all |
| `fig_corner_rtn.pdf` | Corner plot with the position and velocity deviations in the RTN frame | all but 1a, 1b, stm |
| `fig_corner_rtn_<tag>.pdf` | The RTN corner plot without the stranded walkers (`tag` = `stt2`, `stmbank`, `stm`) | 1a, 1b, stm |
| `fig_corner_sh2.pdf`, `fig_corner_sh2_prior.pdf` | Corner plot of the degree-2 coefficients (the C22–S22 crescent); in Case 3 with log<sub>10</sub>(σ<sub>SH</sub>/σ<sub>fix</sub>), against the fixed-prior SRIF (at σ<sub>SH</sub> = σ<sub>fix</sub>): `fig_corner_sh2` draws in pink the fixed prior N(C<sub>ap</sub>, σ<sub>fix</sub>²) and the hyperprior (not on the coefficient × σ<sub>SH</sub> panels), `_prior` the hierarchical prior of the MCMC | 2a, 2b, 3 |
| `fig_corner_derived.pdf`, `fig_corner_derived_prior.pdf` | Corner plot of derived quantities | 2a, 2b, 3 |
| `fig_hyperposterior.pdf` | Posterior of the SH prior scale σ<sub>SH</sub> / σ<sub>fix</sub> against the hyperprior, with the fixed, the true and the realized deviation scale | 3 |
| `fig_gmm_stm_propagation.pdf`, `fig_gmm_stm_propagation_rtn.pdf`, `fig_gmm_prediction_history.pdf` | GMM split of the posterior and its STM propagation past the arc | 2a, Extra |
| `batch.npz` | Batch solution, data and dynamics constants, read by `case1_comparison.py` | 1a, 1b, stm |
| `fig_case1_comparison.pdf`, `summary.txt`, `exact_reference.npz` | The four Case 1 posteriors in launch height, out-of-plane speed and GM; the table of lobe shares and truth credible levels; the exact-dynamics chains | 1 (comparison) |
| `fig_case1_seed_mc.pdf`, `summary.txt`, `mc.npy` | Where the batch stops relative to the best fit, by outcome, against the reference offset; the cost gap of the second minimum; the table of rates; one record per realization (seeds, costs, profile, minima) | 1 (seed MC) |
| `fig_case3_coverage.pdf`, `summary.txt`, `coverage.npz` | Coverage of the central 95 % and 68 % intervals per parameter, jointly (12-D) and for σ<sub>SH</sub>; coverage against the nominal level; the data χ²/dof of the fixed-prior SRIF over the realizations, with the 5 % test; the table of rates; one record per realization | 3 (coverage) |
| `fig_stt_benchmark.pdf`, `benchmark.npz` | STT accuracy and cost against the full likelihood | STT benchmark |

### Other runs

The other folders in `results/` are runs that are not in the paper:

- `case2a_*_stt2/`, `case2b_*_stt2/`, `case3_*_stt2/`: Cases 2a, 2b and 3 with second-order STTs (see [Second-order STT runs](#second-order-stt-runs-cases-2-and-3)).
- `extra_ryugu_probe_*_priorx100/`: the extra case with position and velocity prior sigmas 100 times larger (`PRIOR_SCALE = 100`).
- `get_interior_*/`: interior density and inertia fits (`get_interior_*.py`).

The runs of the scripts in `extra/` are in `extra/results/`. Run those scripts from the repository root too (e.g. `python extra/case3_bennu_particle_hierSH.py`). Former versions of Case 3 are there:

- `extra/case3_bennu_particle_hierSH.py` (Case 3 (particle)), results `extra/results/case3_bennu_particle_hierSH_261126152614/` and `..._261126204031_valley/`: Case 1a with a hierarchical prior on the degree-2 field, one prior scale per order. The particle arc barely sees the degree-2 field, so every scale returns its hyperprior.
- `extra/results/case3_bennu_popper_hierSH_261129121118/`: the current Case 3 with the a priori drawn from seed 1 (RMS deviation 8.3 σ<sub>fix</sub>; set `SH_APRIORI_SEED = 1` to rerun). The fixed-prior SRIF is up to 15 σ off. The MCMC raises σ<sub>SH</sub> to 6.9 σ<sub>fix</sub> but leaves GM 2.9 σ off (3.1 in the linear-Gaussian model). A wider or flat hyperprior, or the true σ<sub>SH</sub>, still gives 2.8 σ, so the offset comes from that draw and the data.
- `extra/results/case3_bennu_popper_hierSH_261129121118_learned_prior_figs/`: the first figures of that seed-1 run, drawn against an SRIF with the prior scale learned from the data (the linear-Gaussian prediction, 6.3 σ<sub>fix</sub>). That SRIF agrees with the MCMC.
- `extra/case3_bennu_popper_hierSH_radar.py`, results `extra/results/case3_bennu_popper_hierSH_radar_261127103730/` (the Case 3 of 2026-11-27): Case 2a data with a biased a priori, the constant-density field of the radar shape model (C20 −34.5 %, J22 +28 %, λ22 −0.06° against −9.83°), a 1 % prior, and one prior scale per order (zonal, tesseral, sectoral; hyperprior width 0.75). The scales come out 22, 1.0 and 15 times the 1 % scale (realized deviations 53, 100 and 37); the fixed 1 % SRIF is 38, 26 and 46 σ off in C20, J22 and λ22, the hierarchical posterior 0.7, 0.9 and 2.5 σ. The fixed-prior SRIF does not match that posterior, since it keeps the 1 % scale.

### Library

- `MCMC.py`: `MCMCModel`; `ValleyMap` and `build_valley_map` (valley-straightening coordinates, `--valley`)
- `STTPropagationND.py`: STT propagation
- `BatchLSQ.py`: batch least squares as a square-root information filter (SRIF, Householder; `solver="ud"`: Bierman U-D), Gauss-Newton iterations on the exact MAP cost (no damping, no scaling), full rank, with step halving (all the paper cases)
- `GMM.py`: GMM split and propagation
- `MCMCPlots.py`: journal figures

---

## Citation

If you use this code or reproduce results from the paper, please cite:

```bibtex
@article{Fereoli2026_MCMCSTTOD,
  title   = {Bayesian Orbit Determination via Markov Chain Monte Carlo with High-Order Flow Expansions},
  author  = {Fereoli, Giovanni and McMahon, Jay W.},
  journal = {Acta Astronautica},
  year    = {2026},
  note    = {In Preparation}
}
```

---

## License

Released under the **MIT License**.
See the [LICENSE](LICENSE) file for details.
