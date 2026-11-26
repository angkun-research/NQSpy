# Parameter scaling and HPC search plan

## Observable and training protocol

For each size and tolerance, find the smallest tested stored parameter count at which at least one of ten seeds crosses the tolerance on either full-sector infidelity or relative energy error. Train on the normalized ED amplitudes of the open one-hole chain, with equal numbers of up and down spins, hopping parameters (1, 0.5) and exchange parameters (1, 0.9). Optimize summed squared amplitude error. After each Adam update, normalize the network prediction and record both errors. Infidelity is one minus the absolute overlap; relative energy error is the absolute energy difference divided by the magnitude of the ED ground energy. A joint crossing requires both errors at the same update. Zero-norm predictions have undefined normalized metrics.

Use seeds 1234–1243, `LdepConvPlusFC` with `ifFC=False`, kernel size k and convolution width h. Count all stored trainable scalars, including unused input channels: P = 1 + h(4k + h + L + 3). The squeezed spin chain has L−1 sites. Search 2 ≤ k ≤ L−1 and integer h ≥ 1.

**Fixed HPC protocol.** Use Adam with PyTorch ExponentialLR, starting at 0.01 on update 1 and ending at 0.0001 on update 100,000. Multiply by (0.0001/0.01)^(1/99,999) after each update. Retain both metrics for every epoch. Early stopping requires a verified crossing of 1e−8 on either metric. The headline curves use thresholds 1e−2, 1e−3, 1e−4 and 1e−5.

## Historical starting ceilings

Each row gives a witnessed upper bound on the parameter count needed at that threshold. These are the smallest counts found in the available local histories and recorded pilot checkpoints. The table includes completed seeds from the interrupted refinement. Recheck each ceiling under the fixed HPC protocol. Most historical witnesses used constant Adam at 0.001. Protocol E denotes the adopted ExponentialLR. Protocol S denotes the L=11 optimizer probe with 10,000 updates at 0.01 followed by 10,000 at 0.001. Errors are rounded after testing the strict inequality. The witness seed and update identify the state.

| L | Threshold | P | (k, h) | Seed | Update | Infidelity | Relative energy error | Protocol |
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

| L | Threshold | P | (k, h) | Seed | Update | Infidelity | Relative energy error | Protocol |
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

| Adam schedule | Budget | Median best infidelity | Median best relative energy error | Seeds below 1e−5 |
|---|---:|---:|---:|---:|
| 0.01 for 5k, then 0.001 | 100k | 4.73e−5 | 5.90e−5 | 1/10 |
| Exponential 0.01 to 0.0001 | 100k | 1.13e−5 | 1.41e−5 | 4/10 |
| Exponential 0.01 to 0.00001 | 100k | 1.54e−5 | 1.87e−5 | 4/10 |
| Exponential 0.1 to 0.0001 | 100k | 0.999 | 1.31 | 0/10 |
| Two-stage baseline, then 20k more at 0.001 | 120k | 4.35e−5 | 5.40e−5 | 1/10 |
| Two-stage baseline, then 20k more at 0.0001 | 120k | 2.77e−5 | 3.34e−5 | 1/10 |

The adopted schedule improved both errors for nine of ten paired seeds over the two-stage baseline. Seed 1238 attained best errors of 6.91e−6 and 9.00e−6 and crossed 1e−5 jointly. The lower endpoint yielded the best individual errors, 5.59e−6 and 7.26e−6. Neither endpoint produced a crossing at 1e−6. These observations establish finite-budget performance at this architecture.

## Refine the parameter curves

**HPC objective.** For each L and each of the four headline tolerances, determine the smallest passing NQS parameter count on the declared integer (k, h) grid under the fixed ten-seed protocol. Distribute independent architecture–seed jobs across the cluster and score all four tolerances from each history.

A passing witness establishes a ceiling immediately. Call that count resolved on the grid once every admissible architecture with a smaller P has completed the ten-seed protocol and none crossed the tolerance. Until then, report the lowest witnessed P and the smaller architectures still open. A missing or failed job leaves its architecture open. This criterion measures what the specified optimizer, seeds and budget achieved.

The next HPC runs refine only the NQS parameter counts. Use the existing [MPS benchmark](MPS.md) as a fixed reference. Its fixed-bond fits use a charge-resolved SVD initialization and two-site sweeps. Revisit the MPS fits and parameter grid in a later study.

1. Generate ED targets from the checkout as described in [README.md](README.md). For each L, run each distinct starting (k, h) in the headline table with all ten seeds under the fixed schedule. One history scores every tolerance. A historical failure under another schedule leaves that architecture eligible for retesting.
2. Starting with the tightest witnessed threshold, carry its passing P forward as a ceiling for looser thresholds. If the historical ceiling misses under the fixed schedule, try other shapes near that count and increase P until there is a fixed-schedule witness. Record unresolved cases with their tested budgets.
3. Enumerate smaller (k, h) in order of stored P. First sample the gap between the passing ceiling and smaller tested counts, then fill the remaining gap, including alternate shapes at nearby counts. A miss at one kernel and width leaves other shapes eligible. Use all ten seeds for the final comparison. Mark incomplete coverage explicitly.
4. Report the lowest tested passing P at each L and threshold, its (k, h), successful seeds, first passing update and both errors there. For ansatz comparisons requiring fidelity or joint accuracy, rescore the recorded metrics with that criterion. Plot separate curves for each threshold and identify the sizes and schedule included in any finite-size fit.

The old constant-rate refinement covered 101 of 140 planned runs. Its completed witnesses are included above. The HPC search begins from the documented ceilings using newly generated inputs; the historical job manifest and its 39 pending runs belong to the local archive.
