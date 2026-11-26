# NQS and MPS parameter scaling

This study measures how many stored coefficients reproduce a one-hole ED ground state to a specified accuracy. [PLAN.md](PLAN.md) records the threshold crossings, parameter counts, seeds and HPC search procedure. [MPS.md](MPS.md) records the independent fixed-bond MPS benchmark and its ED checks.

## Start on a fresh HPC checkout

Run from the NQSpy repository root in a Python environment with the dependencies from `requirements.txt` and a PyTorch build suitable for the cluster GPU. The ED builder imports the repository's basis and Hamiltonian utilities. The NQS uses its `NeuralNetworks.LdepConvPlusFC` implementation. The examples use a single CPU thread per training process.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p Scaling/logs Scaling/results
for L in 5 7 9 11 13 15; do
    python Scaling/ed_target.py "$L" > "Scaling/logs/ed_L${L}.log" || exit 1
done
python Scaling/run_nqs.py --length 15 --kernel 14 --width 69 --seed 1238 --device cuda
python Scaling/summarize_scaling.py > Scaling/results/scaling_summary.csv
```

Generate each ED target once before starting training jobs. For a Slurm array with indices 0–9 and one visible GPU per task, the following command fits all ten seeds for one architecture. Set `L`, `K` and `H` from the table in the plan and submit a distinct array per architecture.

```bash
python Scaling/run_nqs.py --length "$L" --kernel "$K" --width "$H" \
    --seed "$((1234 + SLURM_ARRAY_TASK_ID))" --device cuda
```

A job writes its per-update history under `Scaling/results/l{L}_exponential/` and its rolling model, Adam and scheduler checkpoint under `Scaling/data/cache/l{L}_exponential/`. It saves every 10,000 updates and at the requested endpoint. Rerunning the same command resumes from the last matching history and checkpoint. Assign each size, architecture and seed to one writer. Use `--updates` for a shorter segment of the same 100,000-update schedule. Run the summary after jobs finish writing.

## Repository layout

Python programs live directly in `Scaling/`. The active NQS workflow uses `ed_target.py`, `run_nqs.py` and `summarize_scaling.py`. Other scripts reproduce MPS calculations, historical optimizer comparisons and local plots. Git ignores generated `data/` (including ED inputs and checkpoints), `results/` (including figures and histories), and `logs/`. A fresh HPC run uses the tracked code and benchmark tables. Local archives remain available for plotting.
