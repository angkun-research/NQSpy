"""Measure right-to-left target compression with a singular-value threshold and 1% discarded-weight limit."""
import argparse
from functools import partial
import re
import numpy as np
from scipy.sparse import load_npz
from run_mps import HERE
from charge_mps import CHARGE, right_canonical_initializer, sector_amplitudes, validate_structure


def joint_rank(values, singular_cutoff=0.01):
    weights = values**2
    total = weights.sum()
    amplitude_rank = np.count_nonzero(weights >= singular_cutoff**2 * total)
    weight_rank = 1 + np.searchsorted(weights.cumsum(), 0.99 * total, side="right")
    return max(amplitude_rank, weight_rank)


def measure(length, singular_cutoff=0.01):
    cache = HERE / "data/cache"
    target = [{} for _ in range(length)]
    with np.load(cache / f"target_mps_L{length}.npz") as archive:
        for key in archive:
            site, charge, local = map(int, re.fullmatch(r"site(\d+)_q(\d+)_p(\d+)", key).groups())
            target[site][charge, local] = archive[key]
    fit = right_canonical_initializer(target, partial(joint_rank, singular_cutoff=singular_cutoff))
    dim, count, _ = validate_structure(fit, None)
    with np.load(cache / f"ed_L{length}.npz") as archive:
        codes, vector, energy = archive["codes"], archive["target"], archive["levels"][0]
    psi = sector_amplitudes(fit, codes)
    psi /= np.linalg.norm(psi)
    h = load_npz(cache / f"hamiltonian_L{length}.npz")
    charge = np.zeros(len(codes), dtype=int)
    flops = np.zeros_like(charge)
    for site, blocks in enumerate(fit):
        local = (codes >> (2 * site)) & 3
        for (q, p), block in blocks.items():
            rows, cols = block.shape
            flops[(charge == q) & (local == p)] += cols * (2 * rows - 1)
        charge += np.take(CHARGE, local)
    return length, dim, count, 1-abs(vector @ psi), abs(psi @ (h @ psi)-energy)/abs(energy), flops.mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--singular-cutoff", type=float, default=0.01)
    cutoff = parser.parse_args().singular_cutoff
    if not 0 < cutoff < 1:
        parser.error("singular cutoff must lie between zero and one")
    filename = "cutoff_scaling.csv" if cutoff == 0.01 else f"cutoff_scaling_sv{cutoff}.csv"
    rows = [measure(length, cutoff) for length in (13, 17, 19)]
    np.savetxt(HERE / "results" / filename, rows, delimiter=",", fmt="%.12g",
               header="L,max_bond,coefficients,infidelity,relative_energy_error,mean_amplitude_flops", comments="")
    print(rows)
    print("log-log slope", np.polyfit(np.log([r[0] for r in rows]), np.log([r[2] for r in rows]), 1)[0])
