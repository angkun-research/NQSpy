"""Measure right-to-left target compression under local SVD cutoff rules."""
import argparse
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


def individual_rank(values, cutoff):
    weights = values**2
    return np.count_nonzero(weights >= cutoff**2 * weights.sum())


def discarded_weight_rank(values, cutoff):
    weights = values**2
    # Values are sorted largest first. Accumulate the smallest weights directly.
    tail_weights = np.cumsum(weights[::-1])
    discarded = np.searchsorted(tail_weights, cutoff * weights.sum(), side="left")
    return len(values) - discarded


RANK_RULES = {"joint": joint_rank, "individual": individual_rank,
              "discarded_weight": discarded_weight_rank}


def load_target_mps(length):
    target = [{} for _ in range(length)]
    with np.load(HERE / "data/cache" / f"target_mps_L{length}.npz") as archive:
        for key in archive:
            site, charge, local = map(int, re.fullmatch(r"site(\d+)_q(\d+)_p(\d+)", key).groups())
            target[site][charge, local] = archive[key]
    return target


def measure(length, singular_cutoff=0.01, *, criterion="joint"):
    cache = HERE / "data/cache"
    target = load_target_mps(length)
    rank_rule = RANK_RULES[criterion]
    fit = right_canonical_initializer(target, lambda values: rank_rule(values, singular_cutoff))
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
    overlap = vector @ psi
    if criterion == "joint":
        fidelity_error = 1 - abs(overlap)
    else:
        residual = psi - np.copysign(1, overlap) * vector
        fidelity_error = 0.5 * (residual @ residual)
    return length, dim, count, fidelity_error, abs(psi @ (h @ psi)-energy)/abs(energy), flops.mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", "--singular-cutoff", type=float, default=0.01)
    parser.add_argument("--criterion", choices=RANK_RULES, default="joint")
    args = parser.parse_args()
    cutoff = args.cutoff
    if not 0 < cutoff < 1:
        parser.error("cutoff must lie between zero and one")
    if args.criterion == "joint":
        filename = "cutoff_scaling.csv" if cutoff == 0.01 else f"cutoff_scaling_sv{cutoff}.csv"
    else:
        filename = f"cutoff_scaling_{args.criterion}_{cutoff:g}.csv"
    rows = [measure(length, cutoff, criterion=args.criterion) for length in (13, 17, 19)]
    np.savetxt(HERE / "results" / filename, rows, delimiter=",", fmt="%.12g",
               header="L,max_bond,coefficients,infidelity,relative_energy_error,mean_amplitude_flops", comments="")
    print(rows)
    print("log-log slope", np.polyfit(np.log([r[0] for r in rows]), np.log([r[2] for r in rows]), 1)[0])
