# MPS parameter scaling

The MPS benchmark has two kinds of results. The fixed-cap sweep gives critical parameter counts for full-state error thresholds. The compression sweeps give the parameter counts selected by local SVD cutoffs. In both cases, $P$ counts all stored scalar entries in the allocated symmetry-allowed blocks, including boundary tensors, zero entries and gauge redundancies. [Fixed-cap threshold data](benchmark_data/mps_thresholds.csv) · [Local cutoff data](benchmark_data/mps_independent_cutoff_sweep.csv)

## Critical MPS parameter counts

Evaluate both errors on the same normalized state in the full ED sector.

$$
\delta_F = 1-\left|\langle\hat\psi_{\mathrm{MPS}},\hat\phi_{\mathrm{ED}}\rangle\right|,
\qquad
\delta_E = \frac{\left|E_{\mathrm{MPS}}-E_{\mathrm{ED}}\right|}{\left|E_{\mathrm{ED}}\right|}.
$$

The **fidelity-only threshold** requires $\delta_F<\epsilon$. The **joint threshold** requires $\delta_F<\epsilon$ and $\delta_E<\epsilon$ for the same fitted state. A critical count is the smallest stored $P$ among the tested fits that pass the specified rule. The two rules select the same witness at all 24 reported points.

Each cell gives $P$ followed by the achieved maximum bond dimension in parentheses. The imposed cap equals that dimension for each listed witness. The fixed-cap sweep covers L = 5–19. The L = 21 results are in the local cutoff sweeps.

| L | Caps tested | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1–5 | 23 (3) | 23 (3) | 39 (5) |
| 7 | 1–6 | 34 (3) | 34 (3) | 76 (6) |
| 9 | 1–6 | 45 (3) | 95 (5) | 118 (6) |
| 11 | 1–7 | 56 (3) | 150 (6) | 205 (7) |
| 13 | 1–8 | 67 (3) | 192 (6) | 319 (8) |
| 15 | 1–9 | 78 (3) | 230 (6) | 450 (9) |
| 17 | 1–9 | 89 (3) | 269 (6) | 533 (9) |
| 19 | 1–10 | 152 (4) | 296 (6) | 723 (10) |

The sweep tested every integer cap from one through the first $10^{-4}$ fidelity-only crossing at each length. For example, the L = 19 cap-3 fit had fidelity error 0.0110415715. The cap-10 fit with 723 coefficients reached $\delta_F=9.02372766\times10^{-5}$ and $\delta_E=4.79841761\times10^{-5}$. [Threshold witnesses](benchmark_data/mps_thresholds.csv) · [All tested caps](benchmark_data/mps_fixed_caps.csv)

Slurm arrays 6706474 and 6706475 completed all 60 fits on ISAAC-NG. The run reused the NQS ED files at L = 7–19 and regenerated L = 5 with the same sector, couplings and basis conventions. Job 6706488 verified the basis and target hashes, checked cap coverage and reproduced the threshold summary. Job 6706530 rescored all 60 fits for the joint threshold. The cap sweep used `run_mps.py LENGTH --fidelity-only` with single-threaded BLAS. The archive is `/lustre/isaac24/scratch/awu14/nqspy-mps-fidelity.mn4SpL`. Per-length CSV and JSON records are in `Scaling/results/`. The fitted tensors are in `Scaling/data/cache/mps_fidelity/`.

## Archived threshold results

For the primary MPS threshold, require the same fitted state to satisfy both $1-f<0.01$ and $|E_{\rm MPS}-E_{\rm ED}|/|E_{\rm ED}|<0.01$. The secondary $10^{-3}$ threshold measures infidelity alone.

The benchmark fits the ground state of the open chain with $t_1=1$, $t_2=0.5$, $J_1=1$, and $J_2=0.9$, in the one-hole, $S^z=0$ sector. Fidelity is the absolute normalized overlap with the full ED sector vector. The table gives the lowest **tested** number of stored MPS coefficients to reach each threshold.

| $L$ | Joint $10^{-2}$ coefficients | Cap | Achieved $1-f$ | $1-f \le 10^{-3}$ coefficients | Cap | Achieved $1-f$ |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 67 | 3 | 0.00442776 | 192 | 6 | 0.000276824 |
| 17 | 89 | 3 | 0.00861004 | 269 | 6 | 0.000633528 |
| 19 | 152 | 4 | 0.00792622 | 296 | 6 | 0.000838672 |

The imposed cap equals the actual maximum bond dimension for each point in the table. The count includes boundary tensors and every scalar in each allocated symmetry-allowed block, including zero entries, with gauge redundancies retained. The original per-size CSVs and JSON reports recorded the fidelity and energy errors, stored counts, half-sweep histories, restart results, bond dimensions, and validation checks.

## ED provenance and validation

| $L$ | Sector dimension | ED ground energy | First gap | ED residual norm | MPS reconstruction error in vector norm |
|---:|---:|---:|---:|---:|---:|
| 13 | 12,012 | −6.941935701187 | 0.282349187852 | $8.68\times10^{-15}$ | $7.27\times10^{-15}$ |
| 17 | 218,790 | −8.484346877973 | 0.178273009524 | $2.90\times10^{-14}$ | $5.34\times10^{-14}$ |
| 19 | 923,780 | −9.248183717501 | 0.146424615281 | $3.70\times10^{-14}$ | $1.60\times10^{-13}$ |

The original Fig. 5 ED vector files were unavailable in the local inputs. The targets were regenerated using the sector basis and Hamiltonian conventions in `ParameterBound.py` and `vmc_utils.py`. The basis orders configurations by increasing hole position, then lexicographic up-spin site tuples, with site 0 on the left. The ED metadata under `results/` records both the packed basis and wavefunction hashes. At $L=13$, the vectorized sparse Hamiltonian agrees with the repository builder to $4.44\times10^{-16}$ per matrix element. Independent eigensolves of the two matrices agree up to global wavefunction sign and floating-point error. At all three sizes the resolved first gaps reproduce the `Gaps` series used by the archived plotting code. The same file also lists a distinct `GapsExact` series. Equality with the precise vectors used in the original supervised runs remains unverified pending those vectors or equivalent provenance.

The target MPS uses sequential charge-resolved SVD in the packed sector space with an absolute singular-value cutoff of $10^{-14}$. Its reconstructed energy agrees with ED within $5.16\times10^{-14}$ across the three sizes. A separate Schmidt decomposition of the raw sector vector at the central cut agrees with the target MPS Schmidt values within $4.69\times10^{-14}$. All 30 fits pass the charge, bond-cap, allocation, normalization, and Schmidt-bound checks. Direct full-sector overlaps and MPS contractions agree within $7.95\times10^{-14}$.

## Archived fixed-cap fit protocol

Each fit starts from a symmetry-preserving SVD compression. The two-site sweeps project the target into the mixed-canonical local basis, then split by charge-resolved SVD with one summed bond cap per cut. The initial grid was 2, 4, 8, 16, 32, and 64. Caps 3, 5, 6, and 7 were added around the measured crossings. Every fit reached the stopping rule of at most $10^{-11}$ overlap improvement across a full bidirectional sweep, with a limit of 60 sweeps. Every final fit matched or improved its SVD initializer within numerical tolerance, and overlap was monotone across the tested caps. For lower-count threshold misses still allowed by the Schmidt bound, reversing the initial SVD truncation direction reproduced the reported overlaps within $8\times10^{-14}$. These are achieved fits under the stated protocol.

## Reproduce the archived benchmark

Run from the repository root inside a Slurm compute allocation on ISAAC-NG. The ED and MPS programs read the existing repository inputs and store all generated artifacts under `Scaling/`. For the current integer-cap sweep, use `run_mps.py LENGTH --fidelity-only` with the corresponding ED input.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p Scaling/logs
for length in 13 17 19; do
    .venv/bin/python -B -u Scaling/ed_target.py "$length" > "Scaling/logs/ed_L${length}.log" 2>&1 || break
    .venv/bin/python -B -u Scaling/run_mps.py "$length" > "Scaling/logs/mps_L${length}.log" 2>&1 || break
done
.venv/bin/python -B Scaling/plot_mps.py
```

## Archived either-error rescoring

This table rescores the original, sparse fixed-cap grid with the either-error rule, $\min(\delta_F,\delta_E)<\epsilon$. Each cell gives stored coefficients and cap as P (χ).

| L | 1e−2 | 1e−3 | 1e−4 | 1e−5 | 1e−8 |
|---:|---:|---:|---:|---:|---:|
| 13 | 67 (3) | 155 (5) | 263 (7) | 908 (16) | 2650 (32) |
| 17 | 89 (3) | 211 (5) | 437 (8) | 1343 (16) | 13386 (64) |
| 19 | 100 (3) | 296 (6) | 1577 (16) | 1577 (16) | 16491 (64) |

The archived grid leaves some intermediate caps and symmetry-sector allocations untested. The current consecutive-cap sweep above gives the critical fidelity-only and joint counts for its tested range.

## Archived combined cutoff sweep

The archived right-to-left sweep takes the larger rank selected by the individual normalized singular-value cutoff and the cumulative rule with $\epsilon=10^{-2}$. This retains at least 99% of the local squared weight at each truncation. The coefficient counts and maximum bond dimensions match the independent individual-cutoff table below at all 63 measured points. The resulting full-sector fidelity and relative energy errors are recorded in the [archived cutoff data](benchmark_data/mps_cutoff_sweep.csv).

The reproduced sweep includes L = 5, 7, 9, 11, 13, 15, 17, 19 and 21. Least-squares fits of $\log P$ against $\log L$ reproduce the archived exponents to the precision shown. The archived grid omits L = 15 and includes L = 21. The comparison grid includes L = 15 and ends at L = 19.

| Singular cutoff | Exponent, archived grid | Exponent, L = 5–19 | L = 19 coefficients (max bond dimension) |
|---:|---:|---:|---:|
| 1e-02 | 1.881 | 1.920 | 310 (8) |
| 1e-03 | 2.377 | 2.419 | 1,202 (15) |
| 1e-04 | 3.075 | 3.118 | 3,990 (33) |
| 1e-05 | 3.509 | 3.628 | 8,290 (50) |
| 1e-06 | 4.255 | 4.389 | 20,802 (84) |
| 1e-07 | 4.911 | 5.094 | 44,838 (136) |
| 1e-08 | 5.492 | 5.668 | 86,006 (198) |

The ISAAC-NG archive is `/lustre/isaac24/scratch/awu14/nqspy-mps-joint-cutoff.8zKFNR`. Arrays 6706531 and 6706532 reused the L = 5–19 targets. Job 6706533 regenerated the L = 21 target and swept its cutoffs. Job 6706543 validated all 63 rows and fitted both grids. `Scaling/results/cutoff_sweep.csv` gives per-size counts, bond dimensions, full-sector errors, and mean amplitude FLOPs. `Scaling/results/cutoff_fits.csv` gives coefficient-count and bond-dimension fits.

## Independent cutoff sweeps

Both sweeps compress the same exact target MPS once from right to left. At each bond, sort the current singular values $s_1\ge s_2\ge\cdots$ across all charge sectors after the numerical SVD floor and define their normalized squared weights $w_i=s_i^2/\sum_j s_j^2$. Each cell below gives the resulting stored count $P$ and maximum bond dimension in parentheses. The full-sector errors $\delta_F$ and $\delta_E$ are measured after compression. [Per-size measurements and achieved errors](benchmark_data/mps_independent_cutoff_sweep.csv)

### Individual normalized singular-value cutoff

For `criterion=individual`, `cutoff` is $\tau$. Keep every singular value with $\sqrt{w_i}\ge\tau$.

| L | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 23 (3) | 44 (6) | 44 (6) | 64 (8) | 64 (8) | 64 (8) | 64 (8) |
| 7 | 52 (6) | 122 (9) | 246 (16) | 298 (19) | 298 (19) | 298 (19) | 298 (19) |
| 9 | 84 (6) | 249 (13) | 593 (21) | 836 (28) | 1,204 (38) | 1,328 (42) | 1,328 (42) |
| 11 | 106 (6) | 384 (13) | 890 (21) | 1,840 (39) | 2,992 (49) | 4,706 (71) | 5,230 (79) |
| 13 | 166 (6) | 551 (15) | 1,196 (22) | 3,099 (41) | 5,914 (60) | 10,960 (94) | 15,296 (120) |
| 15 | 212 (6) | 732 (15) | 1,866 (26) | 4,726 (44) | 9,304 (68) | 20,320 (111) | 33,700 (158) |
| 17 | 260 (8) | 913 (15) | 2,652 (28) | 6,186 (45) | 15,028 (76) | 30,338 (124) | 58,403 (183) |
| 19 | 310 (8) | 1,202 (15) | 3,990 (33) | 8,290 (50) | 20,802 (84) | 44,838 (136) | 86,006 (198) |
| 21 | 356 (8) | 1,465 (18) | 4,915 (33) | 10,950 (52) | 27,470 (90) | 60,835 (147) | 121,872 (220) |

### Cumulative discarded-weight cutoff

For `criterion=discarded_weight`, `cutoff` is $\epsilon$. Keep the smallest rank $r$ such that the discarded squared weight $\sum_{i>r}w_i$ is strictly below $\epsilon$. This is the relative discarded-weight convention used by ITensor's default SVD cutoff. [ITensor truncated SVD documentation](https://docs.itensor.org/ITensors/dev/examples/ITensor.html#Truncated-SVD)

| L | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | $10^{-6}$ | $10^{-7}$ | $10^{-8}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 23 (3) | 23 (3) | 39 (5) | 44 (6) | 44 (6) | 44 (6) | 54 (7) |
| 7 | 34 (3) | 34 (3) | 55 (6) | 106 (8) | 160 (11) | 170 (13) | 246 (16) |
| 9 | 45 (3) | 49 (4) | 105 (6) | 205 (9) | 315 (13) | 391 (17) | 593 (21) |
| 11 | 56 (3) | 70 (5) | 151 (7) | 265 (10) | 490 (15) | 698 (20) | 1,043 (23) |
| 13 | 67 (3) | 90 (5) | 203 (7) | 374 (11) | 729 (15) | 1,061 (21) | 1,896 (30) |
| 15 | 75 (3) | 110 (5) | 264 (8) | 499 (12) | 980 (17) | 1,540 (22) | 2,905 (34) |
| 17 | 81 (3) | 133 (6) | 319 (8) | 641 (13) | 1,253 (19) | 2,070 (24) | 3,871 (36) |
| 19 | 92 (3) | 157 (6) | 372 (8) | 792 (13) | 1,626 (20) | 3,002 (26) | 4,957 (38) |
| 21 | 101 (3) | 182 (6) | 423 (9) | 947 (13) | 1,930 (20) | 3,796 (28) | 6,316 (39) |

### Coefficient scaling fits

The table gives the fitted exponent $\alpha$ from a log–log fit of $P\propto L^\alpha$ over all odd lengths in the stated range. Both fit windows include L = 15. [Fit coefficients and log-scale R²](benchmark_data/mps_independent_cutoff_fits.csv)

| Local cutoff | Individual, L = 5–19 | Individual, L = 5–21 | Discarded weight, L = 5–19 |
| ---: | ---: | ---: | ---: |
| $10^{-2}$ | 1.920 | 1.887 | 1.031 |
| $10^{-3}$ | 2.419 | 2.379 | 1.474 |
| $10^{-4}$ | 3.118 | 3.067 | 1.784 |
| $10^{-5}$ | 3.628 | 3.525 | 2.109 |
| $10^{-6}$ | 4.389 | 4.265 | 2.599 |
| $10^{-7}$ | 5.094 | 4.944 | 3.059 |
| $10^{-8}$ | 5.668 | 5.531 | 3.343 |

ISAAC-NG jobs 6706677 and 6706678 reused the same L = 5–21 ED and exact MPS targets. Job 6706681 verified the 126 measurements and 28 original fits. Job 6706708 added the seven individual-cutoff coefficient fits through L = 21. The sweep run directory is `/lustre/isaac24/scratch/awu14/nqspy-mps-independent-cutoffs.tcWrRi`.
