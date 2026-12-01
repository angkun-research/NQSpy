# Parameter scaling and HPC search plan

The plot-ready [NQS threshold table](benchmark_data/nqs_thresholds.csv) collects the current witnesses, including the [100-seed campaign](#100-seed-campaign) and the L = 17 and L = 19 infidelity runs. The earlier protocol and starting ceilings are retained below for provenance.

The completed campaign used 100 seeds per shape and up to 100,000 exponential Adam updates per seed. It stopped a cohort at the first verified crossing on either fidelity error or relative energy error. L = 7–15 trained with summed squared amplitude error. L = 17 and L = 19 trained with squared-overlap infidelity. [Verified passes and completed misses](benchmark_data/nqs_search_outcomes.csv)

## Critical NQS parameter counts

Each cell is the lowest observed stored parameter count $P$ under the search described below. A state passes at tolerance $\epsilon$ when its full-sector fidelity error or its absolute relative energy error is strictly below $\epsilon$. A campaign result takes precedence where available. A dagger (†) marks a historical result and a dash marks a size and threshold pair without a recorded passing witness.

| L | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 37† | 37† | 37† | 37† | 37† | 37† | 37† |
| 7 | 41 | 41 | 76 | 105 | 156 | 457† | 457† |
| 9 | 45 | 45 | 161 | 302 | 1,405† | 1,405† | 2,014† |
| 11 | 49 | 49 | 372 | 820 | 4,033† | 6,273† | 9,881† |
| 13 | 53 | 61 | 550 | 1,702 | — | — | — |
| 15 | 57 | 81 | 985 | 4,561 | — | — | — |
| 17 | 61 | 85 | 1,601 | — | — | — | — |
| 19 | 65 | 136 | 2,449 | — | — | — | — |

The CSVs identify each witness by architecture, seed and update and record both errors. [Campaign and L = 5 counts](benchmark_data/nqs_thresholds.csv) · [Historical counts](benchmark_data/nqs_historical_thresholds.csv)

## Original observable and training protocol

For each size and tolerance, find the smallest tested stored parameter count at which at least one of ten seeds crosses the tolerance on either full-sector fidelity error or relative energy error. Train on the normalized ED amplitudes of the open one-hole chain, with equal numbers of up and down spins, hopping parameters (1, 0.5) and exchange parameters (1, 0.9). Optimize summed squared amplitude error. After each Adam update, normalize the network prediction and record both errors. Fidelity error is one minus the absolute overlap. Relative energy error is the absolute energy difference divided by the magnitude of the ED ground energy. A joint crossing requires both errors at the same update. Zero-norm predictions have undefined normalized metrics.

Use seeds 1234–1243, `LdepConvPlusFC` with `ifFC=False`, kernel size k and convolution width h. Count all stored trainable scalars, including unused input channels: P = 1 + h(4k + h + L + 3). The squeezed spin chain has L−1 sites. Search 2 ≤ k ≤ L−1 and integer h ≥ 1.

**Original HPC protocol.** Use Adam with PyTorch ExponentialLR, starting at 0.01 on update 1 and ending at 0.0001 on update 100,000. Multiply by (0.0001/0.01)^(1/99,999) after each update. Retain both metrics for every epoch. The original stopping rule requires a verified crossing of 1e−8 on either metric. The headline curves use thresholds 1e−2, 1e−3, 1e−4 and 1e−5.

## Historical starting ceilings

Each row gives a witnessed upper bound on the parameter count needed at that threshold. These are the smallest counts found in the available local histories and recorded pilot checkpoints. The table includes completed seeds from the interrupted refinement. Recheck each ceiling under the fixed HPC protocol. Most historical witnesses used constant Adam at 0.001. Protocol E denotes the adopted ExponentialLR. Protocol S denotes the L=11 optimizer probe with 10,000 updates at 0.01 followed by 10,000 at 0.001. Errors are rounded after testing the strict inequality. The witness seed and update identify the state.

| L | Threshold | P | (k, h) | Seed | Update | Fidelity error | Relative energy error | Protocol |
|---:|---:|---:|:---|---:|---:|---:|---:|:---|
| 5 | 1e-02 | 37 | (2, 2) | 1238 | 741 | 0.009998092 | 0.01737921 | Constant |
| 5 | 1e-03 | 37 | (2, 2) | 1243 | 1,382 | 0.0009997634 | 0.001673521 | Constant |
| 5 | 1e-04 | 37 | (2, 2) | 1243 | 2,376 | 9.996398e-05 | 0.0002139601 | Constant |
| 5 | 1e-05 | 37 | (2, 2) | 1238 | 6,045 | 9.99895e-06 | 2.401815e-05 | Constant |
| 7 | 1e-02 | 41 | (2, 2) | 1242 | 1,131 | 0.009991544 | 0.01534874 | Constant |
| 7 | 1e-03 | 41 | (2, 2) | 1242 | 2,642 | 0.0009998317 | 0.001439485 | Constant |
| 7 | 1e-04 | 88 | (4, 3) | 1241 | 7,217 | 9.999841e-05 | 0.0001353591 | Constant |
| 7 | 1e-05 | 217 | (5, 6) | 1237 | 8,087 | 9.977183e-06 | 1.856502e-05 | Constant |
| 9 | 1e-02 | 45 | (2, 2) | 1241 | 796 | 0.01005366 | 0.009959319 | Constant |
| 9 | 1e-03 | 45 | (2, 2) | 1241 | 1,440 | 0.001760777 | 0.0009987977 | Constant |
| 9 | 1e-04 | 625 | (7, 12) | 1241 | 6,551 | 9.986229e-05 | 0.0001368784 | Constant |
| 9 | 1e-05 | 625 | (7, 12) | 1241 | 19,578 | 9.983621e-06 | 1.665176e-05 | Constant |
| 11 | 1e-02 | 49 | (2, 2) | 1237 | 6,281 | 0.009998816 | 0.01487125 | Constant |
| 11 | 1e-03 | 57 | (3, 2) | 1240 | 5,518 | 0.001990188 | 0.0009999671 | Constant |
| 11 | 1e-04 | 628 | (8, 11) | 1243 | 17,591 | 9.999615e-05 | 0.0001215753 | Constant |
| 11 | 1e-05 | 1492 | (9, 21) | 1235 | 70,014 | 9.996763e-06 | 1.468957e-05 | Constant |
| 13 | 1e-02 | 53 | (2, 2) | 1243 | 1,134 | 0.01324856 | 0.009933248 | Constant |
| 13 | 1e-03 | 154 | (8, 3) | 1240 | 744 | 0.001345099 | 0.0009990961 | Constant |
| 13 | 1e-04 | 1502 | (11, 19) | 1243 | 18,862 | 9.997927e-05 | 0.0001041482 | Constant |
| 13 | 1e-05 | 4018 | (12, 39) | 1235 | 41,996 | 9.984226e-06 | 1.351743e-05 | Constant |
| 15 | 1e-02 | 57 | (2, 2) | 1235 | 7,049 | 0.02033068 | 0.009983175 | Constant |
| 15 | 1e-03 | 401 | (6, 8) | 1241 | 2,881 | 0.001547652 | 0.0009997914 | Constant |
| 15 | 1e-04 | 1996 | (14, 21) | 1242 | 30,091 | 9.998246e-05 | 0.0001050458 | Constant |
| 15 | 1e-05 | 9868 | (14, 69) | 1238 | 59,658 | 9.995159e-06 | 1.292157e-05 | E |

### Additional precision anchors

The archived search reached 1e−8 at L=5, 7, 9 and 11. L=13 and 15 have no recorded crossing at 1e−6 through 1e−8 in this audit.

| L | Threshold | P | (k, h) | Seed | Update | Fidelity error | Relative energy error | Protocol |
|---:|---:|---:|:---|---:|---:|---:|---:|:---|
| 5 | 1e-06 | 37 | (2, 2) | 1236 | 6,719 | 9.494895e-07 | 2.37164e-06 | Constant |
| 5 | 1e-07 | 37 | (2, 2) | 1236 | 6,941 | 9.81796e-08 | 2.45927e-07 | Constant |
| 5 | 1e-08 | 37 | (2, 2) | 1236 | 7,144 | 9.992409e-09 | 2.432633e-08 | Constant |
| 7 | 1e-06 | 217 | (5, 6) | 1237 | 44,469 | 9.99862e-07 | 1.996609e-06 | Constant |
| 7 | 1e-07 | 457 | (4, 12) | 1238 | 15,603 | 9.998561e-08 | 2.106557e-07 | Constant |
| 7 | 1e-08 | 457 | (4, 12) | 1241 | 40,954 | 9.995717e-09 | 2.463432e-08 | Constant |
| 9 | 1e-06 | 1405 | (4, 26) | 1240 | 21,139 | 9.99077e-07 | 1.935505e-06 | Constant |
| 9 | 1e-07 | 1405 | (4, 26) | 1239 | 84,580 | 9.997949e-08 | 2.120007e-07 | Constant |
| 9 | 1e-08 | 2014 | (4, 33) | 1236 | 96,532 | 9.99707e-09 | 2.339939e-08 | Constant |
| 11 | 1e-06 | 4033 | (10, 42) | 1235 | 19,604 | 9.987925e-07 | 1.92315e-06 | S |
| 11 | 1e-07 | 6273 | (5, 64) | 1235 | 85,178 | 9.995162e-08 | 2.075092e-07 | Constant |
| 11 | 1e-08 | 9881 | (10, 76) | 1237 | 67,159 | 9.977024e-09 | 2.11353e-08 | Constant |

## Optimizer comparison at L=15

All schedules used k=14, h=69 and P=9,868 with the same ten seed IDs. Each median uses the best recorded value per seed. The passing count uses either error at any update.

| Adam schedule | Budget | Median best fidelity error | Median best relative energy error | Seeds below 1e−5 |
|---|---:|---:|---:|---:|
| 0.01 for 5k, then 0.001 | 100k | 4.73e−5 | 5.90e−5 | 1/10 |
| Exponential 0.01 to 0.0001 | 100k | 1.13e−5 | 1.41e−5 | 4/10 |
| Exponential 0.01 to 0.00001 | 100k | 1.54e−5 | 1.87e−5 | 4/10 |
| Exponential 0.1 to 0.0001 | 100k | 0.999 | 1.31 | 0/10 |
| Two-stage baseline, then 20k more at 0.001 | 120k | 4.35e−5 | 5.40e−5 | 1/10 |
| Two-stage baseline, then 20k more at 0.0001 | 120k | 2.77e−5 | 3.34e−5 | 1/10 |

The adopted schedule improved both errors for nine of ten paired seeds over the two-stage baseline. Seed 1238 attained best errors of 6.91e−6 and 9.00e−6 and crossed 1e−5 jointly. The lower endpoint yielded the best individual errors, 5.59e−6 and 7.26e−6. Neither endpoint produced a crossing at 1e−6. These observations establish finite-budget performance at this architecture.

## Original refinement plan

**HPC objective.** For each L and each of the four headline tolerances, determine the smallest passing NQS parameter count on the declared integer (k, h) grid under the fixed ten-seed protocol. Distribute independent architecture–seed jobs across the cluster and score all four tolerances from each history.

A passing witness establishes a ceiling immediately. Call that count resolved on the grid once every admissible architecture with a smaller P has completed the ten-seed protocol and none crossed the tolerance. Until then, report the lowest witnessed P and the smaller architectures still open. A missing or failed job leaves its architecture open. This criterion measures what the specified optimizer, seeds and budget achieved.

The next HPC runs refine only the NQS parameter counts. Use the existing [MPS benchmark](MPS.md) as a fixed reference. Its fixed-bond fits use a charge-resolved SVD initialization and two-site sweeps. Revisit the MPS fits and parameter grid in a later study.

1. Generate ED targets from the checkout as described in [README.md](README.md). For each L, run each distinct starting (k, h) in the headline table with all ten seeds under the fixed schedule. One history scores every tolerance. A historical failure under another schedule leaves that architecture eligible for retesting.
2. Starting with the tightest witnessed threshold, carry its passing P forward as a ceiling for looser thresholds. If the historical ceiling misses under the fixed schedule, try other shapes near that count and increase P until there is a fixed-schedule witness. Record unresolved cases with their tested budgets.
3. Enumerate smaller (k, h) in order of stored P. First sample the gap between the passing ceiling and smaller tested counts, then fill the remaining gap, including alternate shapes at nearby counts. A miss at one kernel and width leaves other shapes eligible. Use all ten seeds for the final comparison. Mark incomplete coverage explicitly.
4. Report the lowest tested passing P at each L and threshold, its (k, h), successful seeds, first passing update and both errors there. For ansatz comparisons requiring fidelity or joint accuracy, rescore the recorded metrics with that criterion. Plot separate curves for each threshold and identify the sizes and schedule included in any finite-size fit.

The old constant-rate refinement covered 101 of 140 planned runs. Its completed witnesses are included above. The HPC search begins from the documented ceilings using newly generated inputs; the historical job manifest and its 39 pending runs belong to the local archive.

## 100-seed campaign

Each candidate uses seeds 1234–1333 with up to 100,000 Adam updates per seed on the exponential schedule above. A verified crossing of either error below the active threshold ends the cohort. A miss requires every seed of every tested shape at that count to exhaust the budget. The search tries decreasing width before decreasing kernel size and rescans saved histories for each looser threshold. The reported counts are the lowest passing counts observed along this search.

The Slurm CPU and GPU campaign drivers are archived at `/lustre/isaac24/scratch/awu14/nqspy-campaign-drivers.CtYeSp` alongside the campaign-specific snapshots documented below.

### L = 7

| Threshold | Historical P | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1e−6 | 217 | 156 | (4, 5) | 1264 | 34,667 | 9.99699710862e−7 | 2.05736259429e−6 |
| 1e−5 | 217 | 105 | (3, 4) | 1257 | 86,220 | 9.99995531344e−6 | 1.68811489239e−5 |
| 1e−4 | 88 | 76 | (3, 3) | 1307 | 12,625 | 9.99793422124e−5 | 1.42648820480e−4 |
| 1e−3 | 41 | 41 | (2, 2) | 1329 | 119 | 9.75932356746e−4 | 1.34051665169e−3 |
| 1e−2 | 41 | 41 | (2, 2) | 1329 | 86 | 9.34779023123e−3 | 1.29768817606e−2 |

The search ran on ISAAC-NG on 2026-11-26. Job 6669737 collected the 1e−6 result on 40 CPU workers. Job 6669794 resumed from the same files with 100 tasks across three CPU nodes and completed with exit code 0. The campaign directory is `/lustre/isaac24/scratch/awu14/nqspy-l7.ps174Y/Scaling`. It contains histories in `results/l7_exponential/`, checkpoints in `data/cache/l7_exponential/`, and ED provenance in `results/ed_L7.json`. Slurm logs are `nqspy-l7-6669737.log` and `nqspy-l7-6669794.log` in the scratch directory.

### L = 9

| Threshold | Historical P | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1e−5 | 625 | 302 | (6, 7) | 1251 | 95,247 | 9.99995006654e−6 | 1.62923698097e−5 |
| 1e−4 | 625 | 161 | (6, 4) | 1288 | 75,283 | 9.99387048413e−5 | 1.40226867152e−4 |
| 1e−3 | 45 | 45 | (2, 2) | 1329 | 131 | 1.62754495974e−3 | 9.92803566622e−4 |
| 1e−2 | 45 | 45 | (2, 2) | 1329 | 70 | 9.78999052202e−3 | 1.13870893720e−2 |

Job 6669903 ran on ISAAC-NG on 2026-11-26 with 100 tasks across three CPU nodes and completed in 24 minutes and 12 seconds with exit code 0. The campaign directory is `/lustre/isaac24/scratch/awu14/nqspy-l9.gFKiI4/Scaling`. It contains histories in `results/l9_exponential/`, checkpoints in `data/cache/l9_exponential/`, and ED provenance in `results/ed_L9.json`. The Slurm log is `nqspy-l9-6669903.log` in the scratch directory.

### L = 11

| Threshold | Historical P | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1e−5 | 1,492 | 820 | (9, 13) | 1325 | 39,582 | 9.99864554957e−6 | 1.38446203320e−5 |
| 1e−4 | 628 | 372 | (8, 7) | 1245 | 17,343 | 9.98654320300e−5 | 1.05892184350e−4 |
| 1e−3 | 57 | 49 | (2, 2) | 1324 | 207 | 2.46973547571e−3 | 9.97069406384e−4 |
| 1e−2 | 49 | 49 | (2, 2) | 1324 | 137 | 9.69143794650e−3 | 9.50486148662e−3 |

Job 6670388 ran on ISAAC-NG on 2026-11-26 with 100 tasks across three CPU nodes and completed in 44 minutes and 33 seconds with exit code 0. The campaign directory is `/lustre/isaac24/scratch/awu14/nqspy-l11.C3ICpm/Scaling`. It contains histories in `results/l11_exponential/`, checkpoints in `data/cache/l11_exponential/`, and ED provenance in `results/ed_L11.json`. The Slurm log is `nqspy-l11-6670388.log` in the scratch directory.

### L = 13

| Threshold | Historical P | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1e−5 | 4,018 | 1,702 | (11, 21) | 1297 | 68,835 | 9.99897367333e−6 | 1.25956946839e−5 |
| 1e−4 | 1,502 | 550 | (9, 9) | 1320 | 86,402 | 1.10280319056e−4 | 9.99989934892e−5 |
| 1e−3 | 154 | 61 | (3, 2) | 1250 | 4,360 | 2.25117697578e−3 | 9.99988983193e−4 |
| 1e−2 | 53 | 53 | (2, 2) | 1273 | 97 | 1.06253300720e−2 | 9.74479925047e−3 |

The search ran on ISAAC-NG on 2026-11-26 and 2026-11-27. The trained cohorts shared three `campus-gpu-large` GPUs, one `condo-cbatist2` GPU, and one supplemental `ai-tenn-debug` H100 when available. The benchmarks selected eight parallel seed workers per card. Controller job 6670413 saved its first two results before a checkpointed handoff at wall time. Controller job 6671211 resumed the incomplete cohort and completed with exit code 0. The campaign directory is `/lustre/isaac24/scratch/awu14/nqspy-l13.6hOpb3/Scaling`. It contains histories in `results/l13_exponential/`, checkpoints in `data/cache/l13_exponential/`, and ED provenance in `results/ed_L13.json`. The two controller logs are `nqspy-l13-6670413.log` and `nqspy-l13-6671211.log` in scratch.

### L = 15

| Threshold | Historical P | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 1e−5 | 9,868 | 4,561 | (14, 40) | 1311 | 94,051 | 9.99821432622e−6 | 1.17905502248e−5 |
| 1e−4 | 1,996 | 985 | (13, 12) | 1304 | 62,567 | 1.12444772075e−4 | 9.99663030727e−5 |
| 1e−3 | 401 | 81 | (5, 2) | 1257 | 306 | 2.11762325330e−3 | 9.99821238673e−4 |
| 1e−2 | 57 | 57 | (2, 2) | 1244 | 96 | 1.98047575346e−2 | 9.74374241631e−3 |

Controller job 6670508 ran on 2026-11-27 after the L = 13 controller succeeded. It completed in 13 hours, 44 minutes, and 30 seconds with exit code 0. The first test used P = 9,657 with (k, h) = (14, 68) at 1e−5. Three `campus-gpu-large` GPUs and one `condo-cbatist2` GPU ran throughout, with supplemental H100s joining as available. In the final test, all 100 seeds at P = 28 with (k, h) = (2, 1) completed 100,000 updates without crossing 1e−2. The campaign directory is `/lustre/isaac24/scratch/awu14/nqspy-l15.4qKfTA/Scaling`. It contains histories in `results/l15_exponential/`, checkpoints in `data/cache/l15_exponential/`, and ED provenance in `results/ed_L15.json`. The controller log is `nqspy-l15-6670508.log` in scratch.

## Paired loss pilot at L = 11

Slurm CPU job 6672432 compared summed squared amplitude error with direct infidelity at (k, h) = (9, 13), P = 820, using seeds 1234–1243. Each seed used identical initial weights in both arms and ran both losses on the same CPU task. Five seeds ran each loss first. Both arms completed 50,000 updates on the campaign's 100,000-update exponential Adam schedule, ending near learning rate 0.001. Timings include per-update metric evaluation.

The direct loss is $1-|\langle\hat\psi,\hat\phi_{\rm ED}\rangle|^2$ for unit-normalized states. The implementation evaluates the squared projection residual. The network output norm is unconstrained. Standard infidelity uses the squared overlap, while the campaign's fidelity error uses $1-|\langle\hat\psi,\hat\phi_{\rm ED}\rangle|$.

| Metric and threshold | Squared-amplitude hits | Direct infidelity hits | Median paired wall-time ratio |
|:---|---:|---:|---:|
| Standard infidelity < 1e−3 | 10/10 | 10/10 | 0.70 |
| Standard infidelity < 1e−4 | 7/10 | 10/10 | 0.51 |
| Campaign fidelity error < 1e−4 | 10/10 | 10/10 | 0.50 |
| Relative energy error < 1e−4 | 10/10 | 10/10 | 0.42 |

The time ratios are direct infidelity divided by squared-amplitude time to the first crossing, using seeds that passed under both losses. The direct loss took about 6% longer over the full 50,000-update budget. Neither arm crossed 1e−5 on any tracked metric in this pilot. The completed job, comparison script, and per-seed JSON files are in `/lustre/isaac24/scratch/awu14/nqspy-l11-loss.OIiaBx/`.

Changing the training loss preserves the ansatz and its attainable normalized wavefunctions. The final affine layer can absorb the analytically optimal signed scale, at which the squared-amplitude objective equals standard infidelity. Observed parameter counts depend on which states the seeds reach within the training budget. Future comparisons using direct infidelity should retain the campaign's scoring rule and identify the training objective for each point.

## L = 17 infidelity campaign

Train with standard infidelity on the full ED sector. Keep the 100 seeds, 100,000-update exponential Adam schedule, fidelity error, relative energy error, and verified early stopping from the earlier campaign. The requested starting budget is 3,000 parameters at 1e−4. The two closest grid points have 2,998 parameters. Test (16, 27) first, then (6, 37) if needed. Pause the search if neither shape passes. After a pass, descend width first and then kernel size. At 1e−3 and 1e−2, start from the smaller of the previous passing count and the count obtained by carrying over the corresponding L = 15 shape, (5, 2) or (2, 2). Reuse qualifying crossings from existing histories.

The run directory is `/lustre/isaac24/scratch/awu14/nqspy-l17.nDbdM1`. The campaign stores the ED provenance in `Scaling/results/ed_L17.json`, training histories in `Scaling/results/l17_exponential_infidelity/`, and checkpoints in `Scaling/data/cache/l17_exponential_infidelity/`. The objective is saved in each history. Slurm job IDs are in `jobs.txt` and the logs are `slurm-<job ID>.out`.

The starting shape (16, 27) passed 1e−4 at update 13,661 for seed 1272, with fidelity error 1.06670449210e−4 and relative energy error 9.98880796926e−5. Controller job 6675433 continued the width descent.

| Threshold | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|:---:|---:|---:|---:|---:|
| 1e−4 | 1,601 | (16, 16) | 1304 | 30,389 | 1.23601036464e−4 | 9.99247048325e−5 |
| 1e−3 | 85 | (5, 2) | 1310 | 11,213 | 2.36695817933e−3 | 9.99500740942e−4 |
| 1e−2 | 61 | (2, 2) | 1262 | 95 | 2.30674761349e−2 | 9.47841655879e−3 |

At 1e−4, both 1,486-parameter shapes, (16, 15) and (2, 27), and both 1,537-parameter shapes, (15, 16) and (5, 24), missed after all 100 seeds per shape completed 100,000 updates. The 1e−3 search exhausted (5, 1) and (4, 2) and the 1e−2 search exhausted (2, 1) before retaining the witnesses above. Controller 6675433 completed in 13 hours, 1 minute, and 27 seconds with exit code 0.

## L = 19 infidelity campaign

Use the same direct infidelity training loss and threshold rule as L = 17. Start at 1e−4 with (16, 28), the narrowest shape at the closest count, P = 3,193. The other shapes at that count are (6, 38) and (3, 42). After a pass, descend width first and then kernel size. Continue through 1e−3 and 1e−2, reusing tighter-stage histories when they contain a qualifying crossing.

For L = 19, calculate both campaign metrics in float64 on the GPU and check agreement with the existing CPU calculation at the start of every checkpoint segment. Verify candidate crossings using the reference forward and CPU scoring. The 100 seeds and 100,000-update schedule are unchanged.

The run directory is `/lustre/isaac24/scratch/awu14/nqspy-l19.2C5h9w`. The GPU workers started after L = 17 controller 6675433 completed successfully. Backfill controller 6678020 began the search, and successive short controllers resumed checkpointed seeds at planned wall-time handoffs. Job IDs and logs are in `jobs.txt` and `slurm-<job ID>.out`. Training histories and checkpoints are in `Scaling/results/l19_exponential_infidelity/` and `Scaling/data/cache/l19_exponential_infidelity/`.

The starting shape (16, 28) passed 1e−4 at update 27,449 for seed 1300, with fidelity error 1.24597146444e−4 and relative energy error 9.85470848176e−5.

| Threshold | Observed P | (k, h) | Seed | Update | Fidelity error | Relative energy error |
|---:|---:|:---:|---:|---:|---:|---:|
| 1e−4 | 2,449 | (14, 24) | 1304 | 40,683 | 1.28826546969e−4 | 9.98190014647e−5 |
| 1e−3 | 136 | (5, 3) | 1259 | 19,354 | 2.57413433120e−3 | 9.99364906359e−4 |
| 1e−2 | 65 | (2, 2) | 1259 | 163 | 3.66343890071e−2 | 9.98771475358e−3 |

At 1e−4, the two final descent steps, (14, 23) at P = 2,324 and (13, 24) at P = 2,353, each missed after all 100 seeds completed 100,000 updates. At 1e−3, the carried-over L = 17 shape (5, 2) missed at P = 89. The search tested feasible counts in increasing order through the first pass at P = 136. Both descent candidates, (5, 2) and (4, 3), had already missed. At 1e−2, all 100 seeds at P = 32 with (k, h) = (2, 1) ran the full budget and missed.

The campaign ran from 2026-11-28 through 2026-12-01 on up to eight GPUs at a time. The short CPU controllers used exit code 75 for verified checkpoint handoffs. Final controller 6702273 and the GPU workers active at completion exited with code 0. The ED provenance is in `Scaling/results/ed_L19.json`.
