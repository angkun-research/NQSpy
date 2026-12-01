"""Sweep local SVD cutoffs and fit finite-size MPS scaling."""
import argparse
import csv

import numpy as np

from charge_mps import factor_target, sector_amplitudes
from cutoff_scaling import HERE, RANK_RULES, measure
from ed_target import main as generate_ed
from run_mps import save_mps

ARCHIVE_LENGTHS = (5, 7, 9, 11, 13, 17, 19, 21)
COMPARISON_LENGTHS = tuple(range(5, 20, 2))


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--criterion", choices=RANK_RULES, default="joint")
    sweep(parser.parse_args().criterion)
