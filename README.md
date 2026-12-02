# NQSpy

[![arXiv](https://img.shields.io/badge/arXiv-2606.17045-b31b1b.svg)](https://arxiv.org/abs/2606.17045)

NQSpy provides PyTorch models for neural quantum states (NQS) and tools for variational Monte Carlo (VMC) in one-hole spin chains. Build a Hamiltonian, check a small system by exact diagonalization (ED), or sample and optimize a neural wavefunction.

## Installation

Run the commands and Python sessions below from the repository root. Install the dependencies in your Python environment.

```sh
python -m pip install -r requirements.txt
```

## Quick start

The examples use an open one-hole $t$–$J$-type chain in the $S^z=0$ sector. A basis state is `(hole, up_sites)`, with zero-based site indices and a sorted tuple of up-spin sites. The example model takes one-hot tensors of shape `(batch, L, 4)` with channels ordered as hole, up, down, and empty.

### Check the ground-state energy with ED

Try $L=5$ with nearest- and next-nearest-neighbor hopping `t1`, `t2` and spin exchange `J1`, `J2`. The sector has 30 states.

```python
import numpy as np

from vmc_utils import adjlist_to_csr, build_Hamiltonian_adjlist, build_MB_basis

L = 5
couplings = dict(t1=1.0, t2=0.5, J1=1.0, J2=0.9)
basis = build_MB_basis(L)
H = adjlist_to_csr(*build_Hamiltonian_adjlist(L, basis=basis, **couplings))
levels = np.linalg.eigvalsh(H.toarray())
E_ed = levels[0]
gap = levels[1] - E_ed
print(f"ED ground-state energy: {E_ed:.8f}, first gap: {gap:.8f}")
np.testing.assert_allclose([E_ed, gap], [-3.57999276, 1.03622959], atol=1e-8, rtol=0)
```

For larger sectors, keep `H` sparse and use `scipy.sparse.linalg.eigsh(H, k=1, which="SA")` to find the lowest eigenvalue. To compute the first gap, request `k=2` and sort the two eigenvalues before subtracting.

### Sample a neural wavefunction and take one VMC step

Continue in the same Python session. Initialize four walkers, discard the burn-in steps, and sample the local energy of a small fully connected network. Then take one stochastic reconfiguration (SR) step.

```python
import torch

from utils import set_seed
from vmc_utils import FCNet, Obtain_Sampling_batch, generate_initial_state, sr_update, states_to_onehot

set_seed(42)
device = torch.device("cpu")
model = FCNet(L, hidden_dim=8).to(device)
walkers = [generate_initial_state(L) for _ in range(4)]
_, _, walkers, _ = Obtain_Sampling_batch(model, L, walkers, 16, burnin=True, **couplings)
_, energies, _, samples = Obtain_Sampling_batch(model, L, walkers, 128, **couplings)


def model_energy():
    with torch.no_grad():
        amplitudes = model(states_to_onehot(basis, L, device=device)).double().numpy()
    return (amplitudes @ (H @ amplitudes)) / (amplitudes @ amplitudes)


print(f"Sampled energy: {energies.mean().item():.6f}")
print(f"Full-sector energy before SR: {model_energy():.6f}")
print(f"ED ground-state energy: {E_ed:.6f}")
sr_update(model, samples, energies, L, lr=0.01, tau=0.1, device=device)
print(f"Full-sector energy after SR: {model_energy():.6f}")
```

The model returns real wavefunction amplitudes. The sampled energy estimates the initial model's full-sector expectation, which is bounded below by the ED ground-state energy. Successive samples from each walker are correlated, so this short run gives a noisy estimate. The SR step uses diagonal regularization `tau` and updates the model in place.

## Longer examples

| Workflow | Script |
| --- | --- |
| Batched VMC with device selection, burn-in, local energies, and SR updates | [`examples/collect_vmc_gpu.py`](examples/collect_vmc_gpu.py) |
| VMC with pretraining ($L=31$) or SR updates ($L=21$) | [`vmc_sampler_test.py`](vmc_sampler_test.py), [`vmc_sr_test.py`](vmc_sr_test.py) |
| VMC away from the analytically solvable line | [`vmc_nonexact_run.py`](vmc_nonexact_run.py) |
| Supervised fits to exact wavefunctions and numerical ED across exchange couplings | [`ExactNQS.py`](ExactNQS.py), [`HamiltonianCheck.py`](HamiltonianCheck.py) |

Run `python examples/collect_vmc_gpu.py` for a complete VMC training loop. The longer examples use research settings defined in the scripts. For a shorter run on CPU, reduce the walker count, samples per step, and optimization steps. If you change the Hamiltonian or chain length, update the driver's reference energy where applicable. Some drivers write CSVs or checkpoints to `data/`, which Git ignores.

## Core modules

| Module | Main uses |
| --- | --- |
| [`vmc_utils.py`](vmc_utils.py) | One-hole bases, Hamiltonian assembly, local energies, batched sampling, and SR updates |
| [`vmc_utils_gpu.py`](vmc_utils_gpu.py) | Device-resident walkers and batched sampling with `Obtain_Sampling_batch_gpu` |
| [`NeuralNetworks.py`](NeuralNetworks.py) | Fully connected, convolutional, and hole-aware wavefunction models |
| [`ExactGS.py`](ExactGS.py) | One- and multi-hole bases and analytical RVB and tight-binding coefficients at solvable settings |

## Parameter scaling

The scaling study fits the ED ground state of an open one-hole chain in the $S^z=0$ sector with $t_1=J_1=1$, $t_2=0.5$, and $J_2=0.9$.

### Reproduce the figures

Run from the repository root after installing the dependencies.

```sh
python ArchivedCodes/plot_system_size_scaling.py
python ArchivedCodes/plot_mps_compression.py
```

The scripts read the measured counts from [`scaling_figure_data.py`](ArchivedCodes/scaling_figure_data.py) and write PDFs to `data/`. Use `--threshold 1e-2` for the alternate system-size figure or `--joint-thresholds` for the matrix product state (MPS) accuracy figure.

### Run the calculations

```sh
python Scaling/ed_target.py 7
python Scaling/run_nqs.py --length 7 --kernel 2 --width 2 --seed 1329 --device cpu --updates 1000
python Scaling/run_mps.py 7 --fidelity-only
python Scaling/run_mps.py 7 --joint-tight
```

The calculations write reports to `Scaling/results/` and cached states or checkpoints to `Scaling/data/cache/`. NQS runs resume from matching histories and checkpoints. Use `python Scaling/summarize_scaling.py` to summarize saved NQS crossings.

Run `python Scaling/sweep_cutoff.py --uniform-cap` to regenerate the ED compression counts through $L=21$. The sweep writes `Scaling/benchmark_data/mps_compression_counts.csv`. Git ignores these generated files.

### Benchmark conventions

The NQS threshold requires either the fidelity error $1-|\langle\psi|\psi_{\rm ED}\rangle|$ or the absolute relative energy error to fall below the tolerance. The MPS threshold requires both errors to pass on the same state. An NQS with kernel size $k$ and width $h$ stores $1+h(4k+h+L+3)$ parameters. MPS counts include every stored entry in the symmetry-allowed blocks.

The ED compression figure uses one bond cap per size and cutoff and checks cumulative discarded squared weight at every bond. The density matrix renormalization group (DMRG) reference uses site-dependent bond dimensions. The system-size figure keeps the original many-body gaps and fully connected neural network (FCNN) series from [`plotData.py`](ArchivedCodes/plotData.py). The FCNN series uses a $10^{-2}$ fidelity-error tolerance. The displayed $R^2$ values come from quadratic fits.

Campaign NQS fits used amplitude squared error for $L=7$–15 and `--objective infidelity` for $L=17,19$. The $L=5$ points come from earlier fits.

## Citation

If you use NQSpy, please cite [arXiv:2606.17045](https://arxiv.org/abs/2606.17045).
