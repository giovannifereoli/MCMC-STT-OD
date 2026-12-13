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
| 2a | `case2_bennu_popper.py` (`CASE = "2a"`) | `results/case2a_bennu_popper_261130233018/` | Radio probe released by a spring onto a low polar orbit about Bennu, one-way Doppler from OSIRIS-REx (24 h), Gaussian priors on GM and the degree-2 coefficients at what was known at Detailed Survey (see [Case 2 priors](#case-2-priors)). The C22–S22 posterior is non-Gaussian (a crescent). Adds the GMM + STM propagation to 48 h |
| 2b | `case2_bennu_popper.py` (`CASE = "2b"`) | `results/case2b_bennu_popper_uniform_261130233018/` | Case 2a with uniform (box) priors on C20, C21, S21, C22, S22 (a priori ± 3 σ), without the GMM propagation |
| 3 | `case3_bennu_popper_hierSH.py` | `results/case3_bennu_popper_hierSH_261212150042/` | Case 2a data with a degree-2 prior whose covariance is too small. The a priori is unbiased (the truth plus a draw at σ<sub>true</sub> = 3e-4), but the fixed prior sd σ<sub>fix</sub> = 3e-5 is 10 times too small. One prior scale σ<sub>SH</sub> for the five degree-2 coefficients is sampled with the other parameters, under a log-normal hyperprior centred on σ<sub>fix</sub>. The SRIF with the fixed prior leaves the truth outside (up to 18 σ off, 43 m in position). The MCMC raises σ<sub>SH</sub> to 6.9 σ<sub>fix</sub> and contains the truth within 2.4 σ (see [Hierarchical SH prior](#hierarchical-sh-prior-case-3)) |
| 3 (coverage) | `case3_coverage.py` | `results/case3_coverage_261202231248/` | The Case 3 setup over 2000 realizations of the noise, the state a priori and the degree-2 a priori, in a linear-Gaussian model: how often the fixed-prior SRIF and the hierarchical posterior contain the truth, and how often the χ² test flags the fixed prior (see [Coverage of Case 3](#coverage-of-case-3)). The self-check, with σ<sub>SH</sub> drawn from the hyperprior, is in `results/case3_coverage_261202231342_selfcheck/` |
| 2a, 2b, 3 (STT-2 checks) | the same scripts with `STT_ORDER = 2` | `results/case2a_bennu_popper_261202095140_stt2/`, `results/case2b_bennu_popper_uniform_261202095140_stt2/`, `results/case3_bennu_popper_hierSH_261212182831_stt2/` | The paper runs with second-order STTs in place of the STMs, to check the STM surrogate against the exact dynamics (see [Second-order STT runs](#second-order-stt-runs-cases-2-and-3)) |
| STT benchmark | `stt_benchmark.py` | `results/stt_benchmark_261130225736/` | STT orders 1–4 against the full nonlinear likelihood on 200 samples of an MCMC chain run on the STT-2 surrogate (two-body, angles) |

Run the scripts from the repository root:

```bash
python case1_bennu_particle.py 1a            # Case 1a (STT-2 likelihood)
python case1_bennu_particle.py 1b            # Case 1b (bank of STMs)
python case1_bennu_particle.py stm           # single STM, for the comparison
python case1_comparison.py                   # samples the exact reference (4 seeds in parallel, up to 10^6 steps each, ~9 h), compares
python case1_comparison.py --exact results/case1_comparison_<stamp>/exact_reference.npz
python case1_comparison.py --exact results/case1_comparison_<stamp>/exact_reference.npz --speed-only   # speed figure only (~1 min)
python case1_seed_mc.py                      # seed Monte Carlo of the Case 1 batch (2000 realizations, ~25 min on 8 processes)
python case2_bennu_popper.py                 # Case 2a or 2b, set CASE in the settings
python case3_bennu_popper_hierSH.py          # Case 3 (--quick: 3000-step test, folder + _quick)
python case3_coverage.py                     # coverage of Case 3 (2000 realizations, ~1 min; --hyperprior-truth: self-check)
python stt_benchmark.py                      # STT benchmark (~9 min on 12 processes)
```

`case1_comparison.py` takes the newest 1a, 1b and stm folders, or the ones given with `--runs DIR_1A DIR_1B DIR_STM`. With `--exact` it reuses an exact reference and writes the figure and the table next to it. Every comparison also writes the speed benchmark of the single STM, STT-2, STT-3 and exact likelihoods, timed in one process on the same 256 exact-posterior samples, with Stage 2 redone by one propagator for every surrogate; `--speed-only` writes only that. `case1_bennu_particle.py <case> --post <folder>` redoes only the post-processing of a finished run (the clean RTN corner and the summary).

To redraw the figures from a saved chain without sampling again, set `LOAD_CHAIN` in the script to that folder's `chain.npz`. For Case 2, also set `CASE` to the case of that run. For the STT benchmark, `LOAD_BENCHMARK` does the same for `benchmark.npz`.

All the paper cases share the integration and MCMC settings: DOP853 with `rtol = 1e-11`, `atol = 1e-14` for every propagation; 128 walkers started from N(batch, batch covariance) (spread 1 in the batch-whitened coordinates, seeded with `SEED_WALKERS = 7`); at least 100000 steps, then on in blocks of 50000 until the run spans 50 integrated autocorrelation times τ (at most 10<sup>6</sup> steps); burn-in 2 τ<sub>max</sub> and thinning 0.5 τ<sub>min</sub>. Walkers whose median log-posterior is more than 100 below the ensemble median (stranded) are left out of τ and of the statistics. The STT benchmark uses the same settings, except for the walker start: it has no batch, so its walkers start about the optimum with spread 1e-2 in prior-whitened coordinates.

**Stage-1 batch.** Every paper case starts from a batch SRIF (`BatchLSQ.gn_with_stm`) that follows the MONTE filter iteration (MONTE docs, Algorithms › Monte Filter, "Iteration" and "SRI Filter Algorithms"). The nominal starts at the a priori, and the a priori stays fixed over the iterations (MONTE's constrained nominals), so the prior is counted once. Each iteration integrates the nominal with its STMs, runs one SRIF pass over the a priori and the measurements, and applies the correction. It stops when every correction is below 10<sup>−3</sup> of its sigma. A last pass about the final nominal gives the covariance. MONTE's data editing is left out, because the data are simulated with Gaussian noise.

The batch departs from MONTE in two ways, because the plain MONTE iteration (full corrections on the full arc) does not converge in these cases:

- **Step halving, in every case.** If a correction does not lower the exact MAP cost, it is halved until it does. The direction is always the SRIF one.
- **Growing arcs, in Cases 2 and 3.** The batch runs on arcs of 2, 4, 8, 16 and 24 h. Each arc starts from the solution of the previous one, with the prior kept on the a priori (at most 40 iterations per arc).

The reason is the very large a priori. In Cases 2 and 3 the r<sub>0</sub>, v<sub>0</sub> prior is 100 m and 2 cm/s per axis on a 0.4 km, 9 cm/s orbit, and the a priori state is about 130 m and 5 cm/s from the truth. From there the full corrections leave the region where the linearization holds and the iteration diverges, to MAP costs of 10<sup>9</sup>–10<sup>12</sup>. Starting from the planned release state (18 m, 1.6 cm/s off) does not help. The wide prior also leaves λ<sub>22</sub> loose, so the best fit lies on the curved C<sub>22</sub>–S<sub>22</sub> crescent, about 2σ from the truth. Even started at the truth, the first full correction leaves that valley (Case 2a: MAP cost 104 → 9·10<sup>5</sup>). Halving alone on the full arc stalls (Case 2a: MAP cost about 5·10<sup>7</sup>). Full corrections on growing arcs fail at 21 h, even in 15 min increments.

Case 1 (22 images over 1.5 h, reference about 80 m off with a 250 m prior) converges on its full arc, so it has no growing arcs (at most 30 iterations). The plain MONTE iteration converges there too, in 9 iterations, but to the best-fit minimum (h<sub>0</sub> = −6.2 m, cost 34.30). With halving, the batch lands in the shallow one (+25.7 m, cost 36.80) that the Case 1 example is built on.

Each run draws two figures of Stage 1: `fig_batch_prefit.pdf` (the pre-fit residuals of the a priori) and `fig_batch_convergence.pdf` (the iterations, with the plain MONTE iteration in the last panel). For that panel it reruns the plain MONTE iteration (`STAGE1_MONTE_CHECK`: from the a priori and from the truth in Cases 2 and 3, which takes a few seconds; from the a priori in Case 1, about 6 min). The batch of before 2026-12-12 stopped on the raw step norm and had no last pass. The current batch reaches the same solutions within 2·10<sup>−4</sup> batch sigma (Cases 1, 2a, 2b and the Case 3 fixed-prior SRIF), the same x<sub>lin</sub> and s\* in Case 3, and the same MAP costs. The two figures in the paper results folders were drawn on 2026-12-12 from Stage-1-only reruns with the current batch; the chains were not rerun.

This is an automatic procedure, set up so that every batch of these simulated cases and of the Monte Carlo studies runs without intervention. Operational OD is more hands-on: analysts converge a batch by trial and error, editing data, adjusting the data weights and choosing the arcs until the fit converges.

Bennu's rotation is the IAU model of the SPICE kernel `bennu_v17.tpc` (frame `IAU_BENNU`: pole RA 85.45864°, Dec −60.36468°, period 4.296004 h, prime meridian W(t) from the kernel). The body-fixed launch sites and the degree-2 field are in that frame.

The MCMC runs on all the CPUs. To share the machine between runs, set the environment variable `MCMC_PROCS` to the number of processes of each run (the chain does not depend on it). Run unattended jobs with `MPLBACKEND=Agg`, or `plt.show()` blocks. Each `run.log` has `[Timing]` lines (batch, STT/STM propagation, MCMC sampling with ms per step and per evaluation, total), and `chain.npz` stores `run_wall_s` and `n_procs`.

`case2_bennu_popper.py` imports its degree-2 dynamics and helpers from `extra/scenario_ISL_SH2.py` and the symmetry chart and its MCMC model (`MCMCModelChart`) from `SymmetryChart.py`. The SPICE kernels in `data/kernels/` are not tracked.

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
| 1a | `extra/results/case1a_bennu_particle_stt2_261126201332_valley/` | 299 | 335 | 0.43 h on 3 processes (7.13 h) |
| 1b | `extra/results/case1b_bennu_particle_stmbank_261126193440_valley/` | 255 | 392 | 0.55 h on 3 processes (4.66 h on 5) |
| 1 (comparison) | `extra/results/case1_comparison_261126200658_valley/` | 329–341 (exact, 4 seeds) | 294 | 0.89 h per seed on one process (8.69 h) |
| 3 (particle) | `extra/results/case3_bennu_particle_hierSH_261126204031_valley/` | 4747 | 53 | 0.56 h on 5 processes, 250000 steps (3.73 h on 5) |

The two samplers agree on the posterior shape: the corner plots of the 1b runs match. The valley runs give the converged lobe shares:

| Likelihood | P(truth lobe), stretch, 10<sup>6</sup> steps | P(truth lobe), valley |
| --- | --- | --- |
| Exact dynamics | 0.694 (seeds 0.669–0.714) | 0.741 (seeds 0.739–0.743) |
| STT-2 (1a) | 0.517 | 0.592 |
| Bank of 21 STMs (1b) | 0.718 | 0.747 |
| Single STM | 0.001 | 0.001 |

For Case 3 (particle) the per-group SH scales σ<sub>g</sub> agree between the two samplers to within 2 % (zonal 4.32e-4 vs 4.38e-4, tesseral 1.99e-16 vs 2.01e-16, sectoral 1.50e-5 vs 1.49e-5; posterior medians).

### Case 2 priors

The Case 2 priors are what OSIRIS-REx knew at Detailed Survey, when the arc is flown (`PRIOR_SET = "mission"` in `case2_bennu_popper.py`):

| Parameter | A priori | σ | Basis |
| --- | --- | --- | --- |
| r0, v0 | truth − draw (seed 42) | 100 m, 2 cm/s per axis | release state of the popper |
| GM | 4.892 m³/s² | 0.006 m³/s² (0.12 %) | radio science of Approach, Preliminary Survey and Orbit A ([Scheeres et al. 2019, Nat. Astron. 3, 352](https://pmc.ncbi.nlm.nih.gov/articles/PMC7323631)); the truth 4.8904 is 0.26 σ below |
| C20, C22, S22 | constant-density field of `data/shape_models/Bennu2019.obj` (C20 2.6 % off, J22 11 %, λ22 3.6°) | 2.5e-3, 1e-3, 1e-3 | random density variations of 10 % on 50 m scales inside the shape give 2.6e-3 (C20) and 8e-4 (C22, S22) |
| C21, S21 | 0 | 1e-4 | Bennu spins about its axis of maximum inertia, so C21 = S21 = 0 in `IAU_BENNU` up to the tilt of that axis (1e-4 = 0.12°) |

Case 2b replaces the five degree-2 Gaussians by boxes of ± 3 σ about the same a priori. The priors of the runs before 2026-11-30 (a priori = truth − draw; GM 5 %, C20 50 %, 3e-3 on the others) are `PRIOR_SET = "loose"` (folder suffix `_loose`). Their results are in `extra/results/` (see [Other runs](#other-runs)).

With these priors the C22–S22 crescent stays (curvature 4.3 in 2a and 5.0 in 2b, against 4.1 and 4.9 with the loose priors). The GM marginal becomes nearly Gaussian (skew +0.3, against +1.4), since the data narrow GM only to 0.86 of its prior sd.

### Hierarchical SH prior (Case 3)

Case 3 shows what happens when the prior covariance is too small. With such a prior, the SRIF posterior leaves the truth outside. The hierarchical MCMC widens the prior until the truth is inside.

It uses the Case 2a data. The a priori of the five degree-2 coefficients is unbiased: the truth (`bennu_10_10`) plus a draw from N(0, σ<sub>true</sub>² I), with σ<sub>true</sub> = 3e-4. The analyst fixes the prior sd at σ<sub>fix</sub> = 3e-5, 10 times too small (`SH_SIGMA_FACTOR`). The a priori must carry this error: if it equalled the truth, a tight prior would cost nothing.

The draw uses seed 33 (`SH_APRIORI_SEED`); its RMS deviation from the truth is 8.1 σ<sub>fix</sub>. The seed has one requirement: the fixed-prior SRIF must pass the χ² test at 5 %, so that the conventional fit gives no warning. Seed 33 does (χ²/dof 1.21, p ≈ 0.09). The hierarchical posterior plays no part in the choice. It comes out up to 2.4 σ from the truth (2.5 σ in the linear-Gaussian model of [Coverage of Case 3](#coverage-of-case-3), more than in 88 % of its realizations; that study gives the rates over 2000 realizations instead of one draw).

Seed 33 was picked with the loose Case 2 priors of the runs before 2026-11-30. The rule then also asked for every hierarchical marginal to be within 2 σ of the truth (seed 1, the first version, left GM 2.9 σ off; see [Other runs](#other-runs)). With the [Case 2 priors](#case-2-priors) that condition fails. A linear-Gaussian rescan of seeds 1–60 found one seed that meets both conditions, seed 45. Its a-priori error is unusually small, 5.2 σ<sub>fix</sub> against a median of 9.8, and its fixed-prior SRIF is only 1.5 m from the truth in position. Choosing it would understate the failure of the fixed prior, so the condition on the hierarchical posterior was dropped and seed 33 kept.

- **SRIF.** The SRIF uses the fixed prior, N(a priori, σ<sub>fix</sub>² I).
- **Hierarchical MCMC.** The MCMC replaces σ<sub>fix</sub> by one unknown scale σ<sub>SH</sub>, shared by the five coefficients. Its hyperprior is ln σ<sub>SH</sub> ~ N(ln σ<sub>fix</sub>, 1.5²), so the analyst's value is the prior guess. It samples σ<sub>SH</sub> with the state and the field.
- **Run.** The run (2026-12-12) stopped at 150000 steps with n/τ = 54.3 (τ<sub>max</sub> 2763 steps, acceptance 0.25; 0.23 h on 10 processes). All five coefficients are sampled centred (`CENTRED`, see Implementation below). It ran with the batch of before 2026-12-12 (see [Stage-1 batch](#paper-cases)); `fig_batch_prefit.pdf` and `fig_batch_convergence.pdf` are those of the Stage-1-only rerun of the former run, whose Stage 1 is the same, and `fig_mcmc_autocorrelation.pdf` was redrawn from the chain with the current `MCMCPlots.py`.

**Prior scale.** The MCMC raises the scale to σ<sub>SH</sub> = 6.9 σ<sub>fix</sub> (16–84 %: 4.7–10.6), against the true 10 and the realized 8.1. The variance component estimate of Stage 2 (see Implementation below) is 6.6 σ<sub>fix</sub>, with sd 0.40 in ln σ<sub>SH</sub> (MCMC: 0.42). P(σ<sub>SH</sub> > σ<sub>fix</sub>) > 0.999. The data see only the five realized deviations of the a priori, so the corner plots mark σ<sub>SH</sub> at their RMS, RMS(C<sub>ap</sub> − C<sub>true</sub>) = 8.1 σ<sub>fix</sub> (legend "RMS A Priori Error", hollow star, dotted line). `fig_hyperposterior` shows both that value and the true 10. The corner plots show σ<sub>SH</sub> as log<sub>10</sub>(σ<sub>SH</sub>/σ<sub>fix</sub>), so 0 is the fixed scale (0.84 for the MCMC median). The SRIF holds σ<sub>SH</sub> at σ<sub>fix</sub>, so it is drawn there: a vermillion line on the σ<sub>SH</sub> diagonal, and on the coefficient × σ<sub>SH</sub> panels its ellipses collapse to a segment at 0 with ticks at ±1, 2, 3 σ (legend "SRIF at the Fixed Scale σ<sub>fix</sub>"; `plot_corner(batch_fixed=...)`, off by default).

| | Truth | A priori | SRIF, fixed prior | Hierarchical MCMC |
| --- | --- | --- | --- | --- |
| C20 | −4.3069e-2 | −4.2949e-2 | −4.2950e-2 ± 3.0e-5 (−4.0 σ) | −4.3051e-2 ± 2.1e-4 (−0.1 σ) |
| C21 | 0 | −1.69e-4 | −1.65e-4 ± 2.5e-5 (+6.6 σ) | −5.4e-5 ± 6.2e-5 (+0.9 σ) |
| S21 | 0 | 1.77e-4 | 1.15e-4 ± 2.6e-5 (−4.4 σ) | −9.1e-5 ± 5.7e-5 (+1.6 σ) |
| C22 | 1.978e-3 | 1.991e-3 | 1.951e-3 ± 2.6e-5 (+1.1 σ) | 1.780e-3 ± 1.4e-4 (+1.4 σ) |
| S22 | −7.07e-4 | −1.178e-3 | −1.155e-3 ± 2.8e-5 (+15.8 σ) | −1.091e-3 ± 1.8e-4 (+2.1 σ) |
| J22 | 2.101e-3 | 2.313e-3 | 2.267e-3 ± 2.4e-5 (−6.9 σ) | 2.083e-3 ± 7.0e-5 (+0.2 σ) |
| λ22 | −9.83° | −15.30° | −15.31° ± 0.38° (+14.5 σ) | −15.72° ± 3.04° (+1.9 σ) |
| GM [m³/s²] | 4.8904 | 4.892 | 4.9036 ± 0.0031 (−4.2 σ) | 4.8905 ± 0.0048 (0.0 σ) |
| \|r0 − r0<sub>true</sub>\| | | | 42.5 m (15–18 σ per Cartesian component) | 39.9 m (median; 1.8–1.9 σ per RTN component) |
| Data χ²/dof | | | 1.21 (exact) | 0.99 at the MAP (exact) |

The table gives (truth − estimate) / σ in brackets.

**SRIF.** The SRIF with the fixed prior stays at the a priori. Its sigmas are 1.5–8 times smaller than the MCMC ones. The truth lies 4–16 σ outside it in GM, C20, C21, S21, S22, J22 and λ22, and 15–18 σ outside it in position. Only the velocity (up to 1.7 σ) and C22 (1.1 σ; its a priori happens to lie 0.4 σ<sub>fix</sub> from the truth) contain the truth. Its fit gives no warning:
- the residual RMS is 1.03 σ;
- the data χ²/dof is 1.21 (p ≈ 0.09);
- the SH prior χ² is 6.6 for five coefficients.

**MCMC.** The MCMC contains the truth within 2.4 σ in every 1D marginal (the state in RTN). The largest offsets are vR +2.3 σ, S22 +2.1 σ, λ22 +1.9 σ, N −1.9 σ and R −1.9 σ. In 2D, the worst panel is vR–S21, with the truth at Mahalanobis distance 2.77 (Gaussian approximation of the samples). In 12-D, the truth lies on the 80 % contour of that approximation (Mahalanobis distance 4.0).

**Implementation.** The hierarchical layer is the library module `Hierarchical.py` (see [Library](#library)); Case 3 is its test case. Stage 2 picks the expansion point of the STMs from SRIFs only, by variance component estimation (Koch & Kusche 2002, the usual way to set the prior weight of SH coefficients in gravity-field determination). The fixed-prior SRIF is iteration 0. Each next SRIF (prior sd σ<sub>SH</sub> on the five coefficients, otherwise as Stage 1, warm started from the last one) uses σ<sub>SH</sub>² = \|Ĉ − C<sub>ap</sub>\|² / (r + (ln σ<sub>SH</sub> − ln σ<sub>fix</sub>) / 1.5²), from the estimate Ĉ and covariance P of the last SRIF. Here r = 5 − tr(P<sub>CC</sub>) / σ<sub>SH</sub>² is the redundancy, the number of coefficients the data determine, and the second term is the hyperprior. The iteration stops when ln σ<sub>SH</sub> changes by less than 1e-3 (`STAGE2_VCE_TOL`): σ<sub>SH</sub>/σ<sub>fix</sub> goes 1 → 2.7 → 5.2 → 6.3 → 6.5 → 6.57, in 6 SRIFs and 9 s. The fixed point is a stationary point of the linear-Gaussian evidence of σ<sub>SH</sub>, so no evidence, determinant or search is needed. The STMs are expanded about x<sub>lin</sub>, the last SRIF, which is the exact MAP of x0 given σ<sub>SH</sub>*. The walkers start there. Their covariance in x0 and ln σ<sub>SH</sub> comes in closed form from the same SRIF: the sensitivity dx̂/d ln σ<sub>SH</sub> = 2 P[:, C] (Ĉ − C<sub>ap</sub>) / σ<sub>SH</sub>², and the inverse curvature of the linear-Gaussian evidence. At x<sub>lin</sub> the surrogate and the exact χ²/dof agree (0.943).

**Sampling coordinates.** All five coefficients are sampled centred, q = C − C<sub>lin</sub> (`CENTRED`, one rule for every coefficient). Three settings were run on 2026-12-12 from the same Stage 2. They give the same posterior (means within 0.04 sd, sds within 5 %, σ<sub>SH</sub> 4.67 / 6.90 / 10.6, 4.67 / 6.89 / 10.6 and 4.66 / 6.86 / 10.4 σ<sub>fix</sub> at 16 / 50 / 84 %, in the order of the table) and differ only in mixing:

| Coordinates | τ<sub>max</sub> [steps] | Steps to n/τ = 50 | Acceptance | MCMC time | Run |
| --- | --- | --- | --- | --- | --- |
| All centred | 2763 | 150000 | 0.25 | 0.23 h | `results/case3_bennu_popper_hierSH_261212150042/` |
| Mixed (`"auto"`) | 8422 | 450000 | 0.12 | 0.77 h | `extra/results/case3_bennu_popper_hierSH_261202215420/` |
| All non-centred | 15731 | 800000 | 0.08 | 1.71 h (machine shared) | `extra/results/case3_bennu_popper_hierSH_261212130342/` |

The mixed setting is the textbook rule (`VCEResult.centring`, Papaspiliopoulos et al. 2007), chosen from the same SRIF: centred where the data dominate (C21, S21 and C22, posterior sds 0.30, 0.28 and 0.60 σ<sub>SH</sub>*), non-centred, w = (C − C<sub>ap</sub>) / σ<sub>SH</sub>, where the prior does (C20 and S22, 0.88 and 0.81), which removes Neal's funnel between C and σ<sub>SH</sub> there. That rule is derived for samplers that update one parameter at a time. The ensemble moves of emcee see the whole posterior: the data tie the coefficients to the orbit state linearly in q, but through C = C<sub>ap</sub> + σ<sub>SH</sub> w in w, which bends those ties wherever σ<sub>SH</sub> moves. The funnel of the centred C20 and S22 stays mild, because the data fix σ<sub>SH</sub> to a sd of 0.42 in ln σ<sub>SH</sub>. Non-centring the well-determined C21 slows it most (τ 1703 → 10979 steps), and σ<sub>SH</sub> with it (7838 → 15700).

Two former versions of Stage 2 give the same expansion point:
- **Until 2026-12-01.** σ<sub>SH</sub>* came from a linear-Gaussian model of the fixed-prior SRIF (now `Hierarchical.LinearGaussianHyper`, used by `case3_coverage.py`). x<sub>lin</sub> then came from a Gauss-Newton run from that model's conditional mean, which lies off the curved valley of the orbit (exact χ² 2236, linear 84.5). That run is `extra/results/case3_bennu_popper_hierSH_261201080301/`.
- **On 2026-12-02.** σ<sub>SH</sub>* was the mode of the SRIF Laplace evidence: half the exact MAP cost, minus half the log-determinant of the SRIF covariance, plus the log of the SH prior sds and the hyperprior term. Brent's method found it at 6.72 σ<sub>fix</sub>, and two more SRIFs at ±0.1 in ln σ<sub>SH</sub> gave the curvature and the sensitivity (16 SRIFs, 95 s). That script is `extra/case3_bennu_popper_hierSH_evidence.py`, and its run is `extra/results/case3_bennu_popper_hierSH_261202081451/`. The variance component estimate is 0.06 sd(ln σ<sub>SH</sub>) from that mode, and the two x<sub>lin</sub> agree to 0.023 sd.

The three runs (with the mixed coordinates; the variance component one is `extra/results/case3_bennu_popper_hierSH_261202215420/`) give the same posterior for σ<sub>SH</sub> and the field:
- σ<sub>SH</sub> 4.64 / 6.79 / 10.3, 4.62 / 6.78 / 10.3 and 4.67 / 6.89 / 10.6 σ<sub>fix</sub> (16 / 50 / 84 %);
- SH means within 0.03 sd and sds within 5 %.

The STM posterior of the state is more sensitive to the expansion point. Against the evidence run, the truth offsets of the variance component run move by up to 0.34 σ (R −2.47 → −2.13 σ). The worst 2D Mahalanobis distance goes from 3.16 to 2.85, and the 12-D one from 4.47 to 4.20. These moves are smaller than the STM error itself, and all of them go toward the second-order STT check of the same coordinates (R −1.30 σ, 2.92 and 3.97). The exact-check ESS is 139/1000, against 41.

**STM surrogate.** At the MAP the exact χ²/dof is 0.99. Away from the expansion point, the STM error grows. Over 1000 posterior samples, the exact χ² differs from the surrogate one by a median of 50 (90 %: 1.6e3), and the importance check gives ESS 24/1000. That ESS is noisy, because a few samples carry most of the weight: over ten disjoint sets of 1000 samples of this chain it ranges from 17 to 166 (425 for all 10000), and from 14 to 223 for the mixed-coordinate chain (225; its own check gave 139). Cases 2a and 2b have the same problem (median \|Δχ²\| 75 and 100; ESS 51 and 2 of 1000). Second-order STTs remove most of this error (Case 3: median \|Δχ²\| 0.03, ESS 118/1000, set by a few tail samples; see [Second-order STT runs](#second-order-stt-runs-cases-2-and-3)) and move the marginals little. The truth gets closer in R, S22 and 12-D; the largest offset (vR) and the worst 2D panel change by less than 0.1 σ (see [Second-order STT runs](#second-order-stt-runs-cases-2-and-3)).

**Plain pipeline (`--valley`).** `python case3_bennu_popper_hierSH.py --valley` runs Case 3 like Case 2 with `USE_VALLEY_MAP`, in two stages. Stage 1 is the fixed-prior SRIF. Stage 2 is the MCMC with the exact likelihood, in valley coordinates. There is no variance component estimation, no expansion point and no STM.
- **Start.** The coordinates are centred on the SRIF at σ<sub>SH</sub> = σ<sub>fix</sub> and whitened by its covariance and the hyperprior sd. The least-squares fits of the valley profile find the hierarchical mode on their own. From the SRIF start the profile reached the same minimum as from the former linear-Gaussian start: cost 129.353, position 4 cm from the x<sub>lin</sub> of that version, σ<sub>SH</sub> = 6.6 σ<sub>fix</sub>.
- **Profile step and range.** Along the valley the SRIF is about 6.4 times overconfident (2.7 m against 17.5 m). So the profile step and range, in SRIF sd, are 1.3 and 150, against 0.2 and 60 in Case 2.
- **Status.** A full run (2026-12-01) did not converge: τ grew to about n/21, at 1.5 s per step, and the run was stopped. Case 3 keeps the symmetry chart and the STM surrogate.

### Coverage of Case 3

`case3_coverage.py` repeats Case 3 over 2000 realizations (seeds 300000–301999). Each realization draws new noise, a new state a priori and a new degree-2 a priori, with σ<sub>true</sub> = 10 σ<sub>fix</sub> as in Case 3. The script uses a linear-Gaussian model (`Hierarchical.LinearGaussianHyper`), with the data information of the Case 3 fixed-prior SRIF (`extra_cov_fix` in `chain.npz`). The run reads the chain of the current Case 3 run (`results/case3_bennu_popper_hierSH_261202215420/`). In each realization it computes the fixed-prior SRIF and the hierarchical posterior (σ<sub>SH</sub> on a grid, the other parameters Gaussian given σ<sub>SH</sub>), and checks whether their central intervals contain the truth. On the Case 3 realization, the model reproduces the Case 3 numbers: σ<sub>SH</sub> = 4.55 / 6.69 / 10.3 σ<sub>fix</sub> (16 / 50 / 84 %) and the fixed-prior C20. The run takes about a minute.

| | SRIF, fixed prior | Hierarchical posterior |
| --- | --- | --- |
| Truth inside the 95 % interval (mean of the 12 parameters, and range) | 18.3 % (15.7–24.4 %) | 90.4 % (88.2–94.0 %) |
| Truth inside the 68 % interval | 9.5 % (8.4–13.1 %) | 60.5 % (57.4–65.0 %) |
| Truth inside the 95 % region in 12-D | 0.0 % | 89.3 % |
| σ<sub>true</sub> inside the 95 % interval of σ<sub>SH</sub> | | 90.8 % |
| Rejected by the χ² test at 5 % (at 1 %) | 69.8 % (55.0 %) | 8.0 % (2.1 %), at the posterior mean |
| Median data χ²/dof | 1.43 | 1.02 |
| Median RMS degree-2 error / σ<sub>true</sub> (a priori: 0.94) | 0.79 | 0.49 |
| Median position error | 17.3 m | 15.5 m |

The rates are known to ±1–2 % (95 % binomial intervals in `summary.txt`).

- **Fixed prior.** Its intervals miss the truth in most realizations. The χ² test at 5 % rejects it in 70 % of them. In the other 30 % the fit passes the test, and the truth is still at least 2.7 σ outside in some parameter (median 10 σ). Case 3 is one of these: its χ²/dof (1.21) is below that of 75 % of the realizations.
- **Hierarchical posterior.** It contains the truth in 90 % of the realizations at the 95 % level and 60 % at the 68 % level, a little below nominal. The hyperprior is centred on σ<sub>fix</sub>, 1.5 hyperprior sd below the true scale, so the hyperposterior leans toward σ<sub>fix</sub> (its median is 0.82 of the true σ<sub>SH</sub>). With σ<sub>SH</sub> drawn from the hyperprior (`--hyperprior-truth`), the coverage is nominal: 94.4 % and 67.0 % (12-D: 93.8 %). This checks the computation.
- **The Case 3 realization.** In 68.5 % of the realizations, every hierarchical marginal is within 2 σ of the truth. The Case 3 realization has a largest offset of 2.5 σ in this model, more than in 88 % of the realizations. Its seed was chosen on the χ² test only (see the seed note above).
- **Limits.** The model is linear about the fixed-prior SRIF, 43 m from the truth. There the curvature of the orbit's constant-energy valley puts the truth 1300 σ off along the stiffest direction of the SRIF covariance (position against velocity), and the 12-D region of the model excludes it. This is the nonlinearity that the Case 3 script removes by expanding about x<sub>lin</sub> (see Implementation above), and it lies outside this study. For the Case 3 realization, the 1D marginals of the model are meaningful: they match the MCMC to 0.3 σ (largest hierarchical offset 2.5 σ; 88 % of the realizations have a smaller one). Its 12-D region is not.

### Second-order STT runs (Cases 2 and 3)

The paper runs of Cases 2a, 2b and 3 use STMs (`STT_ORDER = 1`). The `_stt2` folders hold the same runs with second-order STTs (`STT_ORDER = 2`), with the same data, seeds and settings. They check the STM surrogate against the exact dynamics. They were run on 2026-12-02 with the mission priors. The Case 3 check was rerun on 2026-12-12 with the current sampling coordinates (all centred), about the current expansion point (x<sub>lin</sub> from the variance component estimation). The STM numbers below are those of the paper runs. The checks of 2026-11-29, with the loose Case 2 priors and the former Case 3 expansion point, are in `extra/results/` (see [Other runs](#other-runs)).

| Case | Folder | Exact check, STM → STT-2: ESS of 1000; median \|Δχ²\| | Largest 1D truth offset, STM → STT-2 | Worst 2D truth offset (Mahalanobis), STM → STT-2 | STT-2 run: n/τ, acceptance, MCMC time |
| --- | --- | --- | --- | --- | --- |
| 2a | `results/case2a_bennu_popper_261202095140_stt2/` | 51 → 630; 75 → 0.32 | S21 +1.84 σ → +1.82 σ | 2.10 → 2.09 | 37.9, 0.089, 3.9 h on 4 processes |
| 2b | `results/case2b_bennu_popper_uniform_261202095140_stt2/` | 2 → 408; 100 → 1.9 | S21 +2.10 σ → +2.05 σ | 2.43 → 2.33 | 26.7, 0.081, 3.9 h on 4 processes |
| 3 | `results/case3_bennu_popper_hierSH_261212182831_stt2/` | 24 → 118; 50 → 0.03 | vR +2.35 σ → +2.43 σ | 2.77 → 2.83 | 51.1, 0.137, 1.7 h on 10 processes |

The offsets are (truth − median) / sd, with the state in RTN (Case 3: about the fixed-prior SRIF, as in the [Case 3 table](#hierarchical-sh-prior-case-3)).

The ESS of the Case 3 check is set by a few samples in the tails. Over ten disjoint sets of 1000 samples of the STT-2 chain it ranges from 8 to 855 (median about 790; 353 for all 10000), and the exact χ² of the few samples that pull it down is up to 12.4 below the STT-2 one. In the bulk the STT-2 surrogate is as accurate as in the former check (median \|Δχ²\| 0.04 for 10000 samples of both chains). That check, with the mixed coordinates and stopped at the step cap, gave ESS 559–844 per set of 1000 (7316 for 10000), with Δχ² down to −6.3.

- **Posteriors.** The STT-2 posteriors are close to the STM ones, and every conclusion holds. The position sd grows, most in R (Case 2a: R 6.4 → 10.9 m, N 57 → 67 m; Case 2b: R 10.2 → 17.6 m, N 68 → 83 m). The C22–S22 crescent stays: its curvature, C22 along S22, is 4.3 in both runs of Case 2a and goes from 5.0 to 5.5 in Case 2b. GM is a little more skewed (+0.49 and +0.39, against +0.27 and +0.24 with STMs), with excess kurtosis near zero (+0.14 and −0.03). In Case 3, σ<sub>SH</sub> = 7.5 σ<sub>fix</sub> (16–84 %: 5.0–11.6), against 6.9 (4.7–10.6) with STMs. The truth moves closer in R (−1.9 → −1.4 σ) and S22 (+2.1 → +1.8 σ). vR stays the largest offset (+2.4 σ), and the worst 2D panel stays vR–S21 (2.77 → 2.83). In 12-D the truth lies on the 73 % contour (Mahalanobis distance 3.8, against 4.0 and 80 %). The former check with the mixed coordinates gives the same offsets to 0.11 σ, and the one before it, about the x<sub>lin</sub> of the evidence search, agrees with that one to 0.04 σ (see [Other runs](#other-runs)). The STT-2 posterior hardly depends on the expansion point; the STM one moves by up to 0.34 σ (see Implementation in [Hierarchical SH prior](#hierarchical-sh-prior-case-3)).
- **GMM prediction (2a).** At +48 h, the GMM + STM prediction (K = 64) from the STT-2 samples matches the exact propagation of those samples to 2 % per axis (1σ 38.9 / 60.4 / 34.6 m against 38.1 / 60.6 / 34.2 m). From the STM samples it is within 2.5 % (33.2 / 56.3 / 30.6 m against 32.4 / 55.7 / 30.3 m; K = 64 replot, `replot_gmm_k64.log`). The STT-2 samples give a prediction 9–18 % wider. The SRIF + STM prediction (27.7 / 54.3 / 28.5 m) is centred 17–23 m from the exact propagation of the STT-2 samples, against 6–12 m for the STM samples.
- **Mixing.** The stretch move mixes the STT-2 posteriors worse. In Cases 2a and 2b the acceptance falls to 0.09 and 0.08, against 0.29 and 0.26 with STMs, and τ grows 25 and 21 times (to 2.6×10⁴ and 3.7×10⁴ steps). Both runs stopped at the 10⁶-step cap, with n/τ of 38 and 27, below the target of 50 (R̂ ≤ 1.09). If τ stops growing, reaching n/τ = 50 takes 1.3 and 1.9×10⁶ steps, about 5 and 7 h on 4 processes. A better move would also do it. In Case 3 (all centred) the acceptance falls from 0.25 to 0.14 and τ grows 5.3 times (to 1.5×10⁴), and the run reached n/τ = 50 at 750000 steps. The former check with the mixed coordinates stopped at the cap (τ 3.0×10⁴, n/τ 32.8, acceptance 0.07).

### What is in each results folder

Every MCMC folder has `chain.npz` (the MCMC chain), and every folder has one figure per `fig_*.pdf` file. Most also have `run.log`, the screen output of the run.

| File | Content | Cases |
| --- | --- | --- |
| `fig_scene_orbit.pdf` | The probe's orbit about Bennu and the spacecraft | 2a, 2b |
| `fig_scene_body_fixed.pdf` | The particle's trajectory in the body-fixed frame, on the shape model | 1a, 1b, stm, 3 (particle), Extra |
| `fig_observation_geometry.pdf` | Measurement geometry over the arc | all but 3 and the benchmark |
| `fig_postfit_residuals.pdf` | Post-fit residuals of the batch and of the MCMC | all but the benchmark |
| `fig_batch_prefit.pdf` | Pre-fit residuals of the a priori on the full arc, the start of the Stage-1 batch (Case 3: the fixed-prior SRIF) | 1a, 1b, stm, 2a, 2b, 3 |
| `fig_batch_convergence.pdf` | Stage-1 batch iterations, growing arcs one after the other (Case 3: the fixed-prior SRIF): (a) pre-fit residual RMS, (b) halvings of each correction, (c) largest correction in its own sigma against the 1e-3 stop, (d) residual RMS of the plain MONTE iteration (full corrections, full arc, no halving) from the a priori and the truth (Case 1: from the a priori) | 1a, 1b, stm, 2a, 2b, 3 |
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
| `fig_case1_speed.pdf`, `speed.txt` | Log-likelihood cost of the single STM, STT-2, STT-3 and exact dynamics (one and 64 samples per call, each mode joined across the likelihoods, log axis, mean ± standard deviation over 20 interleaved timing passes, speedup over the exact dynamics, hours of a 10<sup>6</sup>-step run on one core); the table adds the Stage 2 precompute and the recorded run times | 1 (comparison) |
| `fig_case1_seed_mc.pdf`, `summary.txt`, `mc.npy` | Where the batch stops relative to the best fit, by outcome, against the reference offset; the cost gap of the second minimum; the table of rates; one record per realization (seeds, costs, profile, minima) | 1 (seed MC) |
| `fig_case3_coverage.pdf`, `summary.txt`, `coverage.npz` | Coverage of the central 95 % and 68 % intervals per parameter, jointly (12-D) and for σ<sub>SH</sub>; coverage against the nominal level; the data χ²/dof of the fixed-prior SRIF over the realizations, with the 5 % test; the table of rates; one record per realization | 3 (coverage) |
| `fig_stt_benchmark.pdf`, `benchmark.npz` | STT accuracy and cost against the full likelihood | STT benchmark |

### Other runs

`results/` holds only the runs of the paper cases, their second-order STT checks and the STT benchmark (the tables above). Every other run is in `extra/results/`:

- `extra_ryugu_probe_261122091827/` (`extra_ryugu_probe.py`): Ryugu-shaped body (polyhedron, scaled to 289P/Blanpain size, Sun + SRP), ejected particle observed by a nearby spacecraft (angles), GMM + STM propagation. `..._priorx100/`: the same with position and velocity prior sigmas 100 times larger (`PRIOR_SCALE = 100`).
- `get_interior_*/`: interior density and inertia fits (`get_interior_*.py`).
- `case1a_bennu_particle_stt2_261126201332_valley/`, `case1b_bennu_particle_stmbank_261126193440_valley/`, `case1_comparison_261126200658_valley/`: the Case 1 runs in valley coordinates (see [Valley coordinates](#valley-coordinates---valley)).
- `case1a_bennu_particle_stt3_261201180933/` (`case1_bennu_particle.py 1a --stt-order 3`) and `case1_comparison_261126112203_stt3/` (`case1_comparison.py --stt3`, against the exact reference of the paper comparison): Case 1a with third-order STTs. P(truth lobe) 0.744 against 0.694 for the exact dynamics (STT-2: 0.517); total variation distance of the drN0 marginal from the exact one 0.058 (STT-2: 0.218).
- `case1b_bennu_particle_stmbank_261205133207_bankfull/` (`case1_bennu_particle.py 1b --bank-dir full`) and `case1_comparison_261126112203_bankfull/` (`extra/case1_comparison_bankfull.py`, against the exact reference of the paper comparison): Case 1b with the bank line along the principal axis of the normalized full batch covariance (top eigenvector of the correlation matrix of the batch covariance), 11.7° from the paper's position line in batch-whitened coordinates. Same settings as the paper run (10<sup>6</sup> steps, n/τ 11.6). It is worse than the paper bank: P(truth lobe) 0.748 against 0.718 (exact 0.694), TV(drN0) 0.214 against 0.170, and an exact-check ESS of 239 against 983 out of 20000 samples. The fit near the batch improves (95 % of |χ²<sub>exact</sub> − χ²<sub>bank</sub>| in the batch lobe 5.7 against 17.6), but the truth lobe gets worse. The paper keeps the position line. In both banks the truth lobe lies 6–8.6 batch sigmas along the line, beyond the last anchor at s = +5, so the end STM extrapolates there.
- `case2a_bennu_popper_261201182132_valley/`, `case2b_bennu_popper_uniform_261201182132_valley/`: Cases 2a and 2b with `USE_VALLEY_MAP` (no chart, exact likelihood, valley coordinates). Both converged (R̂ < 1.10; n/τ 45.0 and 51.4 after 150000 and 130000 steps, acceptance 0.14), in 7.7 h and 6.8 h on one process.

`extra/results/stt_benchmark_261119213307/` is the former STT benchmark, with LSODA (`rtol = 1e-10`, `atol = 1e-12`; truth `1e-12`, `1e-14`) and a shorter chain (64 walkers, 7000 steps). The current run gives errors of the same size (median |Δ ln L| 0.58, 1.8e-2, 2.4e-4 and 3.9e-5 at orders 1–4, against 0.48, 1.5e-2, 1.9e-4 and 3.3e-5) and speedups of 86×, 45×, 10× and 1.2× (against 68×, 47×, 5.4× and 0.8×). The full likelihood costs 1.4–1.7 ms with both integrators. The STT evaluation does not integrate, so its change at orders 3–4 is run-to-run timing.

The runs with the loose Case 2 priors of the runs before 2026-11-30 (`PRIOR_SET = "loose"`, see [Case 2 priors](#case-2-priors)) are in `extra/results/`:

- `case2a_bennu_popper_261126094521/`, `case2b_bennu_popper_uniform_261126094521/`: Cases 2a and 2b.
- `case3_bennu_popper_hierSH_261129151236/`: Case 3 (seed 33). Its STMs were expanded about the linear-Gaussian mean at the predicted scale, which lies off the curved valley of the orbit. Its exact χ²/dof at the MAP was 2.21, against 0.93 for the surrogate (ESS 19/1000). σ<sub>SH</sub> = 7.3 σ<sub>fix</sub> (16–84 %: 4.9–11.2), and the truth was within 2.0 σ in every 1D marginal.
- `case2a_bennu_popper_261129182054_stt2/`, `case2b_bennu_popper_uniform_261129182054_stt2/`, `case3_bennu_popper_hierSH_261129175410_stt2/`: the second-order STT checks of those runs (see [Second-order STT runs](#second-order-stt-runs-cases-2-and-3)). ESS 414, 441 and 94 of 1000, against 93, 2 and 19 with STMs; the largest 1D truth offset moved by 0.13 σ at most.
- `case3_coverage_261129180224/` and `case3_coverage_261129180311_selfcheck/`: the coverage study with the data information of that Case 3 run. The fixed-prior SRIF covered the truth in 17.9 % of the realizations at 95 %, against 90.1 % for the hierarchical posterior, and the χ² test rejected it in 72 %.

The runs of the scripts in `extra/` are in `extra/results/`. Run those scripts from the repository root too (e.g. `python extra/case3_bennu_particle_hierSH.py`). Former versions of Case 3 are there:

- `extra/results/case3_bennu_popper_hierSH_261202215420/`: the Case 3 paper run until 2026-12-12, the same script with the mixed coordinates (`CENTRED = "auto"`: C21, S21, C22 centred). Same posterior as the current run; τ<sub>max</sub> 8422, 450000 steps, exact-check ESS 139/1000; vR +2.48 σ, worst 2D 2.85, 12-D 4.20 (87 %). Made with the test flag `--stage2-vce` of the former script; its folder was renamed from `..._vce`, so its run.log still prints that path and labels σ<sub>SH</sub>* "SRIF evidence". The coverage runs in `results/` read its chain (they use only the fixed-prior SRIF, the same in every Case 3 run).
- `extra/results/case3_bennu_popper_hierSH_261202231231_stt2/`: the Case 3 STT-2 check until 2026-12-12, with the mixed coordinates. It stopped at the 10⁶-step cap (n/τ 32.8, acceptance 0.073, 2.1 h on 10 processes); ESS 625/1000 (7316 for 10000 samples); vR +2.54 σ, worst 2D 2.92, 12-D 3.97 (80 %).
- `extra/results/case3_bennu_popper_hierSH_261212130342/`: all five coefficients non-centred (`CENTRED = np.zeros(5, dtype=bool)`), 2026-12-12. Same posterior; τ<sub>max</sub> 15731, 800000 steps, exact-check ESS 137/1000; vR +2.43 σ, worst 2D 2.84, 12-D 4.12 (85 %).
- `extra/case3_bennu_popper_hierSH_evidence.py`, results `extra/results/case3_bennu_popper_hierSH_261202081451/`: Case 3 of 2026-12-02, whose Stage 2 searched the SRIF evidence (see Implementation in [Hierarchical SH prior](#hierarchical-sh-prior-case-3)). σ<sub>SH</sub> = 6.8 σ<sub>fix</sub>, n/τ 51.6 after 350000 steps, ESS 41/1000, exact χ²/dof 1.00 at the MAP; largest 1D truth offset vR +2.58 σ, worst 2D R–C22 3.16, 12-D 4.47 (93 % contour). Its STT-2 check is `extra/results/case3_bennu_popper_hierSH_261202095140_stt2/` (ESS 842/1000, n/τ 29.2): R −1.33 σ, vR +2.51 σ, S22 +1.80 σ, worst 2D 2.92 (vR–S21), 12-D 3.94 (78 % contour), all within 0.04 σ of the current check. The coverage runs `extra/results/case3_coverage_261202184236/` and `..._261202184322_selfcheck/` read its chain. The study uses only the fixed-prior SRIF, which is the same in every Case 3 run, so their results are bitwise those of the current coverage runs.
- `extra/results/case3_bennu_popper_hierSH_261201080301/`: the current Case 3 before 2026-12-02, whose Stage 2 came from the linear-Gaussian model and a Gauss-Newton run (see Implementation in [Hierarchical SH prior](#hierarchical-sh-prior-case-3)). It gives the same posterior as the current run: σ<sub>SH</sub> = 6.8 σ<sub>fix</sub>, n/τ 53.0, ESS 34/1000, exact χ²/dof 0.98 at the MAP. The former coverage runs, `extra/results/case3_coverage_261201090059/` and `..._261201090152_selfcheck/`, read its chain; their fixed-prior SRIF agrees with the current one to 5e-10 σ, and their rates are those of the current runs.
- `extra/case3_bennu_particle_hierSH.py` (Case 3 (particle)), results `extra/results/case3_bennu_particle_hierSH_261126152614/` and `..._261126204031_valley/`: Case 1a with a hierarchical prior on the degree-2 field, one prior scale per order. The particle arc barely sees the degree-2 field, so every scale returns its hyperprior.
- `extra/results/case3_bennu_popper_hierSH_261129121118/`: the current Case 3, with the loose priors and the a priori drawn from seed 1 (RMS deviation 8.3 σ<sub>fix</sub>; set `SH_APRIORI_SEED = 1` to rerun). The fixed-prior SRIF is up to 15 σ off. The MCMC raises σ<sub>SH</sub> to 6.9 σ<sub>fix</sub> but leaves GM 2.9 σ off (3.1 in the linear-Gaussian model). A wider or flat hyperprior, or the true σ<sub>SH</sub>, still gives 2.8 σ, so the offset comes from that draw and the data.
- `extra/results/case3_bennu_popper_hierSH_261129121118_learned_prior_figs/`: the first figures of that seed-1 run, drawn against an SRIF with the prior scale learned from the data (the linear-Gaussian prediction, 6.3 σ<sub>fix</sub>). That SRIF agrees with the MCMC.
- `extra/case3_bennu_popper_hierSH_radar.py`, results `extra/results/case3_bennu_popper_hierSH_radar_261127103730/` (the Case 3 of 2026-11-27): Case 2a data with a biased a priori, the constant-density field of the radar shape model (C20 −34.5 %, J22 +28 %, λ22 −0.06° against −9.83°), a 1 % prior, and one prior scale per order (zonal, tesseral, sectoral; hyperprior width 0.75). The scales come out 22, 1.0 and 15 times the 1 % scale (realized deviations 53, 100 and 37); the fixed 1 % SRIF is 38, 26 and 46 σ off in C20, J22 and λ22, the hierarchical posterior 0.7, 0.9 and 2.5 σ. The fixed-prior SRIF does not match that posterior, since it keeps the 1 % scale.

### Library

- `MCMC.py`: `MCMCModel` (emcee `run`; nested sampling of the same posterior with `run_nested` (dynesty) or `run_nautilus` (nautilus, vectorized likelihood), both with the log-evidence; not used by the paper cases); `ValleyMap` and `build_valley_map` (valley-straightening coordinates, `--valley`)
- `STTPropagationND.py`: STT propagation
- `STTPropagationADS.py`: `STTPropagatorADS`, STT propagation with automatic domain splitting of a box of initial deviations (each patch's own STT prediction checked against the true flow over all epochs, worst patch split first; `domain=None` is bitwise `STTPropagatorND`). The 2026-07 version is `extra/STTPropagationADS_v1.py`. Not used by the paper cases: a box cannot hold the Case 2a crescent
- `STTAnchorBank.py`: generic bank of STT expansions about anchor points (nearest-anchor routing) and `refine`, which lets a sampler place new anchors where the bank misfits the exact model. Not used by the paper cases: patch errors of ~1 nat are as large as the whole Case 2a valley profile
- `BatchLSQ.py`: batch least squares as a square-root information filter (SRIF, Householder; `solver="ud"`: Bierman U-D), iterated as the MONTE filter (nominal = a priori, a priori fixed, full rank, no damping, no scaling, Cartesian corrections, stop at max |correction|/σ < `tol`, last pass for the covariance) with step halving (`halving=False`: the plain MONTE iteration) in every paper case, including the SRIFs of the Case 3 Stage 2 (`gn_with_vce`: the same batch with hierarchical prior scales, see `Hierarchical.py`). Each call leaves its iterations in `history` and `converged`. The batch of before 2026-12-12, with `make_chart` (steps in `SymmetryChart` coordinates) and `rank_cutoff`, is `extra/BatchLSQ_legacy.py`, used only by `extra/case3_bennu_popper_hierSH_radar.py`
- `GMM.py`: GMM split and propagation
- `Hierarchical.py`: hierarchical prior scales as a layer of the pipeline, for a block of parameters whose prior covariance cannot be trusted (Case 3: the degree-2 SH coefficients). `HierarchicalPrior` holds the block, its prior mean, its groups and the hyperprior of ln σ per group, and does the variance component estimation (VCE, Koch & Kusche 2002). `BatchLSQ.gn_with_vce` runs it with the SRIF: the SRIF is rerun with the re-estimated prior sd until it stops changing. Its `VCEResult` holds three things for the MCMC. The first is the expansion point x<sub>lin</sub>, the SRIF at σ*. The second is the walker start covariance of (x, ln σ) in closed form (`start_covariance`). The third is the textbook choice of centred or non-centred sampling coordinates per parameter (`centring`): centred where the posterior sd is below σ*/√2 (Case 3 samples all centred instead, which mixes fastest there; see [Hierarchical SH prior](#hierarchical-sh-prior-case-3)). `HierCoordinates` maps the sampled coordinates to the deviations and gives the log-prior, also in least-squares form (`prior_residuals`). `MCMCModelHier` is the chart MCMC model (`SymmetryChart.MCMCModelChart`) with that prior. `LinearGaussianHyper` gives the hyperposterior of σ and the conditionals of x given σ in closed form when the measurement model is linear about an SRIF; the pipeline does not need it, `case3_coverage.py` uses it.
- `SymmetryChart.py`: `SymmetryChart`, coordinates adapted to the spin-axis rotation g_δ (arc length along the symmetry orbit + deviation on the slice; any degree and order through `sh_pairs`, default degree 2; `trajectory` evaluates an STM/STT surrogate on the slice and rotates it back, which needs equivariant dynamics, or with `equivariant=False` at the full Cartesian deviation, for force models that break the symmetry such as SRP; switch `USE_FLOW_EQUIVARIANCE` in Cases 2 and 3, default True), `IdentityChart` (plain Cartesian, same interface), `sh_layout` (names and (C, S, m) pairs of an SH block), and `MCMCModelChart`, the MCMC model sampled in chart coordinates (Gaussian or box priors on the Cartesian deviation plus the chart log-Jacobian, one period of the spin angle, MAP search on a floored log-probability); used by Cases 2 and 3 (`HierCoordinates` takes any SH block size), the three classes re-exported by `extra/scenario_ISL_SH2.py`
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
