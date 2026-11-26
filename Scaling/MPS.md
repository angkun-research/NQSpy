# Fixed-bond MPS benchmark

For the primary MPS threshold, require the same fitted state to satisfy both $1-f<0.01$ and $|E_{\rm MPS}-E_{\rm ED}|/|E_{\rm ED}|<0.01$. The secondary $10^{-3}$ threshold measures infidelity alone.

The benchmark fits the ground state of the open chain with $t_1=1$, $t_2=0.5$, $J_1=1$, and $J_2=0.9$, in the one-hole, $S^z=0$ sector. Fidelity is the absolute normalized overlap with the full ED sector vector. The table gives the lowest **tested** number of stored MPS coefficients to reach each threshold.

| $L$ | $1-f \le 10^{-2}$ coefficients | Cap | Achieved $1-f$ | $1-f \le 10^{-3}$ coefficients | Cap | Achieved $1-f$ |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 67 | 3 | 0.00442776 | 192 | 6 | 0.000276824 |
| 17 | 89 | 3 | 0.00861004 | 269 | 6 | 0.000633528 |
| 19 | 152 | 4 | 0.00792622 | 296 | 6 | 0.000838672 |

The imposed cap equals the actual maximum bond dimension for each point in the table. The count includes boundary tensors and every scalar in each allocated symmetry-allowed block, including zero entries, with gauge redundancies retained. The dashed and dotted lines in the locally generated MPS plot mark $10^{-2}$ and $10^{-3}$, respectively. The per-size CSV files in `results/` give the achieved overlap, infidelity, coefficient count, and energy diagnostics for each cap. The JSON files include the half-sweep histories, restart results, bond dimensions, and validation checks.

## ED provenance and validation

| $L$ | Sector dimension | ED ground energy | First gap | ED residual norm | MPS reconstruction error in vector norm |
|---:|---:|---:|---:|---:|---:|
| 13 | 12,012 | −6.941935701187 | 0.282349187852 | $8.68\times10^{-15}$ | $7.27\times10^{-15}$ |
| 17 | 218,790 | −8.484346877973 | 0.178273009524 | $2.90\times10^{-14}$ | $5.34\times10^{-14}$ |
| 19 | 923,780 | −9.248183717501 | 0.146424615281 | $3.70\times10^{-14}$ | $1.60\times10^{-13}$ |

The original Fig. 5 ED vector files were unavailable in the local inputs. The targets were regenerated using the sector basis and Hamiltonian conventions in `ParameterBound.py` and `vmc_utils.py`. The basis orders configurations by increasing hole position, then lexicographic up-spin site tuples, with site 0 on the left. The ED metadata under `results/` records both the packed basis and wavefunction hashes. At $L=13$, the vectorized sparse Hamiltonian agrees with the repository builder to $4.44\times10^{-16}$ per matrix element. Independent eigensolves of the two matrices agree up to global wavefunction sign and floating-point error. At all three sizes the resolved first gaps reproduce the `Gaps` series used by the archived plotting code. The same file also lists a distinct `GapsExact` series. Equality with the precise vectors used in the original supervised runs remains unverified pending those vectors or equivalent provenance.

The target MPS uses sequential charge-resolved SVD in the packed sector space with an absolute singular-value cutoff of $10^{-14}$. Its reconstructed energy agrees with ED within $5.16\times10^{-14}$ across the three sizes. A separate Schmidt decomposition of the raw sector vector at the central cut agrees with the target MPS Schmidt values within $4.69\times10^{-14}$. All 30 fits pass the charge, bond-cap, allocation, normalization, and Schmidt-bound checks. Direct full-sector overlaps and MPS contractions agree within $7.95\times10^{-14}$.

## Fit protocol

Each fit starts from a symmetry-preserving SVD compression. The two-site sweeps project the target into the mixed-canonical local basis, then split by charge-resolved SVD with one summed bond cap per cut. The initial grid was 2, 4, 8, 16, 32, and 64. Caps 3, 5, 6, and 7 were added around the measured crossings. Every fit reached the stopping rule of at most $10^{-11}$ overlap improvement across a full bidirectional sweep, with a limit of 60 sweeps. Every final fit matched or improved its SVD initializer within numerical tolerance, and overlap was monotone across the tested caps. For lower-count threshold misses still allowed by the Schmidt bound, reversing the initial SVD truncation direction reproduced the reported overlaps within $8\times10^{-14}$. These are achieved fits under the stated protocol.

## Reproduce

Run from the repository root. The ED and MPS programs read the existing repository inputs and store all generated artifacts under `Scaling/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p Scaling/logs
for length in 13 17 19; do
    .venv/bin/python -B -u Scaling/ed_target.py "$length" > "Scaling/logs/ed_L${length}.log" 2>&1 || break
    .venv/bin/python -B -u Scaling/run_mps.py "$length" > "Scaling/logs/mps_L${length}.log" 2>&1 || break
done
.venv/bin/python -B Scaling/plot_mps.py
```



## Rescoring for the NQS scaling curves

For comparison with the NQS either-error curves, a saved fixed-cap state passes when either full-sector error is below the threshold. Each cell gives stored coefficients and cap as P (χ). A dash indicates no tested cap passed.

| L | 1e−2 | 1e−3 | 1e−4 | 1e−5 | 1e−8 |
|---:|---:|---:|---:|---:|---:|
| 13 | 67 (3) | 155 (5) | 263 (7) | 908 (16) | 2650 (32) |
| 17 | 89 (3) | 211 (5) | 437 (8) | 1343 (16) | 13386 (64) |
| 19 | 100 (3) | 296 (6) | 1577 (16) | 1577 (16) | 16491 (64) |

At L=13 compare these achieved counts with the historical NQS ceilings in [PLAN.md](PLAN.md). Smaller MPS counts at intermediate caps and other symmetry-sector allocations remain untested.

## Cutoff sensitivity

For L = 5, 7, 9, 11, 13, 17, 19 and 21, the log–log fit of stored MPS coefficients against L gave the following effective exponents for the normalized singular-value cutoff sweep. The exponents describe this finite-size grid.

| Singular cutoff | Fitted exponent |
|---:|---:|
| 1e-02 | 1.881 |
| 1e-03 | 2.377 |
| 1e-04 | 3.075 |
| 1e-05 | 3.509 |
| 1e-06 | 4.255 |
| 1e-07 | 4.911 |
| 1e-08 | 5.492 |
