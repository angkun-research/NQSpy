"""Sweep local SVD cutoffs and fit finite-size MPS scaling."""
import argparse
import csv

import numpy as np

from charge_mps import (
    factor_target, right_canonical_initializer, sector_amplitudes, validate_structure,
)
from cutoff_scaling import HERE, RANK_RULES, discarded_weight_rank, load_target_mps, measure
from ed_target import main as generate_ed
from run_mps import save_mps

ARCHIVE_LENGTHS = (5, 7, 9, 11, 13, 17, 19, 21)
COMPARISON_LENGTHS = tuple(range(5, 20, 2))
UNIFORM_CUTOFF_EXPONENTS = (3, 4, 6, 8, 10, 12)


def prepare_target(length):
    cache = HERE / "data/cache"
    if not (cache / f"ed_L{length}.npz").exists():
        generate_ed(length)
    path = cache / f"target_mps_L{length}.npz"
    if path.exists():
        return
    with np.load(cache / f"ed_L{length}.npz") as archive:
        codes, vector = archive["codes"], archive["target"]
    tensors, _ = factor_target(codes, vector, length)
    assert np.linalg.norm(sector_amplitudes(tensors, codes) - vector) < 1e-10
    save_mps(path, tensors)


def sweep(criterion):
    archived = criterion == "joint"
    lengths = ARCHIVE_LENGTHS if archived else (*COMPARISON_LENGTHS, 21)
    fit_lengths = ARCHIVE_LENGTHS if archived else COMPARISON_LENGTHS
    for length in lengths:
        prepare_target(length)

    suffix = "" if archived else f"_{criterion}"
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    cutoff_field = "singular_cutoff" if archived else "cutoff"
    fidelity_field = "infidelity" if archived else "fidelity_error"
    bond_field = "max_bond" if archived else "max_bond_dim"
    fit_fields = ["quantity", "quadratic_a", "quadratic_b", "quadratic_c",
                  "power_prefactor", "power_exponent"]
    if not archived:
        fit_fields += ["log_r_squared", "lengths"]
    data_path = results / f"cutoff_sweep{suffix}.csv"
    fit_path = results / f"cutoff_fits{suffix}.csv"
    with data_path.open("w", newline="") as data, fit_path.open("w", newline="") as fits:
        rows, models = csv.writer(data), csv.writer(fits)
        rows.writerow([cutoff_field, "L", bond_field, "parameters", fidelity_field,
                       "relative_energy_error", "mean_amplitude_flops"])
        models.writerow([cutoff_field, *fit_fields])
        for exponent in range(2, 9):
            cutoff = 10.0**-exponent
            values = [measure(length, cutoff, criterion=criterion) for length in lengths]
            rows.writerows((cutoff, *row) for row in values)
            selected = [row for row in values if row[0] in fit_lengths]
            log_lengths = np.log(fit_lengths)
            for quantity, index in (("parameters", 2), (bond_field, 1)):
                counts = np.array([row[index] for row in selected])
                log_counts = np.log(counts)
                a, b, c = np.polynomial.polynomial.polyfit(fit_lengths, counts, 2)
                slope, intercept = np.polyfit(log_lengths, log_counts, 1)
                record = [cutoff, quantity, a, b, c, np.exp(intercept), slope]
                if not archived:
                    residuals = log_counts - (slope * log_lengths + intercept)
                    total = np.square(log_counts - log_counts.mean()).sum()
                    r_squared = 1 - np.square(residuals).sum() / total if total else 1.0
                    record += [r_squared, " ".join(map(str, fit_lengths))]
                models.writerow(record)
                if quantity == "parameters":
                    print(f"{criterion} cutoff={cutoff:g} counts={counts.tolist()} "
                          f"power_exponent={slope:.8g}", flush=True)


def uniform_sweep():
    """Sweep one common bond cap for each size and discarded-weight cutoff."""
    rows = []
    for length in (*COMPARISON_LENGTHS, 21):
        prepare_target(length)
        target = load_target_mps(length)
        spectra = []

        def retain_full_rank(values):
            spectra.append(values)
            return len(values)

        # A full-rank canonicalization measures the uncompressed ED Schmidt spectra.
        right_canonical_initializer(target, retain_full_rank)
        for exponent in UNIFORM_CUTOFF_EXPONENTS:
            cutoff = 10.0 ** -exponent
            bond_cap = max(discarded_weight_rank(values, cutoff) for values in spectra)
            while True:
                required_ranks = []

                def retain_common_cap(values):
                    required_ranks.append(discarded_weight_rank(values, cutoff))
                    return bond_cap

                fit = right_canonical_initializer(target, retain_common_cap)
                required_cap = max(required_ranks)
                if required_cap <= bond_cap:
                    break
                # Earlier truncations can change the spectra at later bonds.
                bond_cap = required_cap
            _, stored, _ = validate_structure(fit, bond_cap)
            rows.append((length, cutoff, bond_cap, stored))
        print(f"Measured six cutoffs at L={length}", flush=True)

    output = HERE / "benchmark_data/mps_compression_counts.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("L", "discarded_weight_cutoff", "uniform_bond_cap", "stored_entries"))
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--criterion", choices=RANK_RULES, default="joint")
    mode.add_argument("--uniform-cap", action="store_true", help="Run the paper's common-cap cutoff sweep")
    args = parser.parse_args()
    if args.uniform_cap:
        uniform_sweep()
    else:
        sweep(args.criterion)
