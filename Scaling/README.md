# NQS and MPS parameter scaling

This study measures how many stored coefficients reproduce a one-hole ED ground state to a specified accuracy. [PLAN.md](PLAN.md) records the threshold crossings, parameter counts, seeds and HPC search procedure. [MPS.md](MPS.md) records the independent fixed-bond MPS benchmark and its ED checks.

## Benchmark data for laptop plots

The documentation lists the [critical NQS counts](PLAN.md#critical-nqs-parameter-counts), [critical MPS counts](MPS.md#critical-mps-parameter-counts), and [MPS counts for each local SVD cutoff](MPS.md#independent-cutoff-sweeps). A critical count is the smallest observed stored scalar count that passes the stated full-state error rule. A local cutoff count is the stored size of the MPS obtained by applying that truncation rule at each bond.

The files in [benchmark_data/](benchmark_data/) are self-contained plot inputs. Each global-threshold row includes both achieved errors for the same state. Missing size and threshold pairs have no recorded crossing under the reported search.

| Data | Contents |
|:--|:--|
| [NQS thresholds](benchmark_data/nqs_thresholds.csv) | 27 campaign witnesses and seven explicitly labeled historical L = 5 witnesses. Each row records the architecture, seed, update, objective, schedule, and source. |
| [Historical NQS thresholds](benchmark_data/nqs_historical_thresholds.csv) | 36 historical witnesses, including the starting counts superseded by the campaign. |
| [NQS search outcomes](benchmark_data/nqs_search_outcomes.csv) | Verified passes and completed misses from the controller logs. Each miss represents the full seed budget for its architecture and threshold. |
| [MPS thresholds](benchmark_data/mps_thresholds.csv) | 24 threshold witnesses at 1e−2, 1e−3, and 1e−4 across L = 5–19. Fidelity-only and joint scoring selected the same counts and fits at all 24 points. |
| [MPS fixed caps](benchmark_data/mps_fixed_caps.csv) | 60 fits with the requested cap, achieved maximum bond dimension, stored count, both errors, and pass flags for both rules. |
| [Independent MPS cutoffs](benchmark_data/mps_independent_cutoff_sweep.csv) and [fits](benchmark_data/mps_independent_cutoff_fits.csv) | 126 measurements for the individual normalized singular-value and cumulative discarded-weight rules. Group by `criterion` and `cutoff`. The fits cover L = 5–19, plus individual-cutoff coefficient fits through L = 21. |
| [Archived combined MPS cutoffs](benchmark_data/mps_cutoff_sweep.csv) and [fits](benchmark_data/mps_cutoff_fits.csv) | 63 measurements using the singular-value cutoff with a 99% retained-weight safeguard, with fits on the matched L = 5–19 and archived L = 5–21 grids. The archived grid omits L = 15. |
| [Parameter scaling fits](benchmark_data/parameter_scaling_fits.csv) | Log-scale fits for the NQS and MPS threshold curves. The `lengths` column lists every included size. |
| [ED targets](benchmark_data/ed_targets.csv) and [NQS loss pilot](benchmark_data/nqs_loss_pilot.json) | ED sector dimensions, energies, gaps where available, and target hashes. The loss pilot contains both arms for each of ten L = 11 seeds. |

For the three headline thresholds, select L = 5, 7, 9, 11, 13, 15, 17, 19 and group the threshold files by `threshold`. Use `L` and `parameters` for the axes. Power-law fits use $P=A L^\alpha$, and exponential fits use $P=A\exp(\alpha L)$, with `prefactor` and `exponent` storing $A$ and $\alpha$. The reported $R^2$ values measure agreement in $\log P$. In the MPS cutoff fit table, `quantity` identifies whether the fit uses the stored count or maximum bond dimension. The singular-value cutoff applies to each local spectrum and produces separate full-sector errors.

The common fidelity error is $1-|\langle\hat\psi,\hat\phi_{\rm ED}\rangle|$. The relative energy error is $|E-E_{\rm ED}|/|E_{\rm ED}|$. NQS headline rows use an either-error crossing. The `fidelity_passes` and `energy_passes` flags show which errors are strictly below the threshold on the reported witness. The MPS threshold rows satisfy both tolerances. Label these scoring rules when displaying the series together. NQS L = 5 and selected tighter thresholds use historical schedules. The L = 7–15 campaign used amplitude SSE, and L = 17–19 used the squared-overlap infidelity as its training objective. The pilot JSON uses `campaign_distance` for the common fidelity error and `infidelity` for the squared-overlap quantity.

## Single-seed training example

Run from the NQSpy repository root in a Python environment with the dependencies from `requirements.txt`. On ISAAC-NG, run training inside a compute allocation. The ED builder imports the repository's basis and Hamiltonian utilities. The NQS uses the `NeuralNetworks.LdepConvPlusFC` implementation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python Scaling/ed_target.py 7
python Scaling/run_nqs.py --length 7 --kernel 3 --width 3 --seed 1307 --device cpu --updates 1000
```

A job writes its per-update history under `Scaling/results/l{L}_exponential/` and its rolling model, Adam and scheduler checkpoint under `Scaling/data/cache/l{L}_exponential/`. It saves every 10,000 updates and at the requested endpoint. Rerunning the same command resumes from the last matching history and checkpoint. Assign each size, architecture and seed to one writer. Use `--updates` for a shorter segment of the same 100,000-update schedule. Run the summary after jobs finish writing.

## Repository layout

Python programs live directly in `Scaling/`. The single-seed NQS entry point is `run_nqs.py`. The MPS cap sweep used `run_mps.py LENGTH --fidelity-only`. The independent cutoff sweeps use `sweep_cutoff.py --criterion individual` and `sweep_cutoff.py --criterion discarded_weight`. The older plotting and report scripts read their original generated formats under `results/`. Git ignores generated `data/`, `results/`, and `logs/`. The run notes record the Lustre locations for drivers, checkpoints, full histories, and logs.
