"""Verify checkpoint metrics and publish the independent small-size report."""
import csv
import json
from collections import Counter
from math import comb
from statistics import median

import numpy as np
import torch

from cutoff_scaling import measure as measure_mps
from nqs_first_test import (
    CALIBRATION, CHECKPOINTS, HERE, OUT, RECORDS, SCREEN_SEEDS,
    SECTOR_SIZES, LdepConvPlusFC, load_data, measure, restore_pool_axis, tag, write_json,
)
from summarize_nqs_first_test import group, key, score, write_csv


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify_checkpoints():
    data = [json.loads(path.read_text()) for path in sorted(RECORDS.glob("*.json"))]
    checked = Counter()
    largest_error = 0.0
    for row in data:
        L, k, h = config = key(row)
        update = row["requested_updates"]
        ident = tag(config, row["seed"], update)
        if row["status"] != "ok":
            assert row["status"] in {"zero_norm", "nonfinite"}, ident
            continue
        x, _, vector, matrix, energy, target_hash = load_data(L)
        checkpoint = torch.load(CHECKPOINTS / f"{ident}.pt", map_location="cpu", weights_only=True)
        assert checkpoint["target_sha256"] == target_hash == row["target_sha256"], ident
        assert checkpoint["updates"] == row["completed_updates"] == update, ident
        assert checkpoint["seed"] == row["seed"] and checkpoint["config"] == list(config), ident
        assert row["segment_updates"] == update - (
            10000 if row["phase"] == "extension" else 2000 if config in CALIBRATION and
            row["phase"] == "calibration" and update == 10000 else 0
        ), ident
        assert all(s["step"].item() == update for s in checkpoint["optimizer"]["state"].values()), ident
        torch.manual_seed(row["seed"])
        model = LdepConvPlusFC(L, Conv_dim=h, kernel_size=k, stride=2, ifFC=False)
        if h == 1:
            model.pool.register_forward_hook(restore_pool_axis)
        inactive = model.conv.weight[:, (0, 3), :].detach().clone()
        assert inactive.numel() == row["inactive_conv_weights"], ident
        assert sum(p.numel() for p in checkpoint["model"].values()) == row["coefficients"], ident
        model.load_state_dict(checkpoint["model"])
        assert torch.equal(model.conv.weight[:, (0, 3), :], inactive), ident
        new, raw = measure(model, x, vector, matrix, energy)
        assert np.array_equal(raw, checkpoint["raw_prediction"].numpy()), ident
        for field in ("raw_norm", "infidelity", "relative_energy_error", "energy", "summed_squared_error"):
            error = abs(new[field] - row[field])
            assert error < 1e-12, (ident, field, error)
            largest_error = max(largest_error, error)
        checked[(row["phase"], update)] += 1

    pilot_path = HERE / "results" / "nqs_pilot_L5_k2.csv"
    pilot = [row for row in read_csv(pilot_path) if row["width"] == "2"]
    calibration = {row["seed"]: row for row in data if key(row) == (5, 2, 2)
                   and row["requested_updates"] == 2000}
    max_pilot_diff = max(abs(float(row[field]) - calibration[int(row["seed"])][field])
                         for row in pilot for field in ("infidelity", "relative_energy_error"))
    assert len(pilot) == len(calibration) == 3 and max_pilot_diff < 1e-12
    exceptions = list((OUT / "implementation_attempts" / "width_one_pool_axis").glob("*.json"))
    if exceptions:
        assert len(exceptions) == 24
        assert all(next(row for row in data if tag(key(row), row["seed"], row["requested_updates"])
                        == path.stem)["status"] == "ok" for path in exceptions)
    write_json(OUT / "validation.json", {
        "final_status_counts": dict(Counter(row["status"] for row in data)),
        "checkpoint_reload_checks": {f"{phase}_{updates}": n for (phase, updates), n in sorted(checked.items())},
        "max_metric_discrepancy_after_checkpoint_reload": largest_error,
        "max_l5_pilot_difference_at_2000_updates": max_pilot_diff,
        "invalid_width_one_attempts_archived_and_repaired": len(exceptions),
    })
    return data


def typed_rows(path):
    return [
        {**row, **{k: int(row[k]) for k in
                   ("L", "kernel", "width", "coefficients", "n_runs", "successes", "new_seed_successes")},
         **{k: float(row[k]) if row[k] else None for k in ("tolerance", "best", "median")}}
        for row in read_csv(path)
    ]


def compare_crossings():
    screen = typed_rows(OUT / "screening_10000.csv")
    confirmations = typed_rows(OUT / "confirmations_10000.csv")
    extensions = typed_rows(OUT / "extensions_30000.csv")
    decisions = json.loads((OUT / "extension_selection.json").read_text())["decisions"]
    cutoff_data = read_csv(HERE / "results" / "cutoff_sweep.csv")
    mps_points = {}
    for L in SECTOR_SIZES:
        archived = next(row for row in cutoff_data if int(float(row["L"])) == L
                        and float(row["singular_cutoff"]) == 0.01)
        _, cap, coefficients, infidelity, rel_energy, _ = measure_mps(L, 0.01)
        assert cap == int(float(archived["max_bond"])) and coefficients == int(float(archived["parameters"]))
        assert abs(infidelity - float(archived["infidelity"])) < 1e-12
        assert abs(rel_energy - float(archived["relative_energy_error"])) < 1e-12
        mps_points[L] = (coefficients, infidelity, rel_energy)

    result = []
    for decision in decisions:
        L, metric, tol = (decision[k] for k in ("L", "metric", "tolerance"))
        winner = decision["lowest_observed"]
        replica = decision["lowest_replicated"]
        if replica is not None:
            verified = next(row for row in group(confirmations, L, metric, tol)
                            if key(row) == key(replica))
            assert verified["n_runs"] == 10 and verified["successes"] >= 2
            assert verified["new_seed_successes"] > 0
            assert all(verified[k] == replica[k] for k in ("best", "median", "successes", "new_seed_successes"))
        original = next((row for row in group(screen, L, metric, tol) if winner and key(row) == key(winner)), None)
        long_runs = group(extensions, L, metric, tol)
        long_passes = sorted((row for row in long_runs if row["successes"]),
                             key=lambda row: (row["coefficients"], score(row), key(row)))
        best_long = long_passes[0] if long_passes else None
        original_count = winner["coefficients"] if winner else None
        confirmed = replica is not None and replica["coefficients"] == original_count
        cheaper_long = best_long is not None and (original_count is None or best_long["coefficients"] < original_count)
        status = ("unresolved_longer_budget_changed_crossing" if cheaper_long else
                  "confirmed_10000" if confirmed else "unresolved_unreplicated")
        long_winner = next((row for row in long_runs if winner and key(row) == key(winner)), None)
        mps_coeffs, mps_f, mps_e = mps_points[L]
        assert max(mps_f, mps_e) <= tol

        def metric_fields(row, prefix, fields):
            return {f"{prefix}_{field}": row[field] if row else None for field in fields}

        result.append({
            "L": L, "metric": metric, "tolerance": tol, "status": status,
            **metric_fields(winner, "observed_10k", ("coefficients", "kernel", "width", "best",
                                                     "median", "successes", "n_runs", "new_seed_successes")),
            **metric_fields(original, "screen", ("successes", "n_runs")),
            **metric_fields(replica, "replicated_10k", ("coefficients", "kernel", "width")),
            **metric_fields(best_long, "observed_30k", ("coefficients", "kernel", "width", "best",
                                                        "median", "successes", "n_runs")),
            **metric_fields(long_winner, "10k_winner_at_30k", ("best", "median", "successes", "n_runs")),
            "mps_coefficients": mps_coeffs, "mps_infidelity": mps_f, "mps_relative_energy_error": mps_e,
        })
    write_csv("crossings.csv", result)
    return result, extensions, mps_points


def runtime_budget(data):
    screening = [row for row in data if row["requested_updates"] == 10000
                 and row["seed"] in SCREEN_SEEDS and row["status"] == "ok"]
    median7 = median(row["training_seconds"] for row in screening if row["L"] == 7)
    budget = []
    for L in (9, 11, 13, 15, 17, 19):
        dimension = L * comb(L - 1, (L - 1) // 2)
        budget.append(dict(
            L=L, sector_size=dimension, scale_from_L7=dimension/140,
            single_trajectory_10k_seconds_proxy=median7 * dimension / 140,
            three_seed_10k_worker_hours_proxy=3 * median7 * dimension / (140 * 3600),
        ))
    write_csv("runtime_budget.csv", budget)
    return budget, median7


def sci(value):
    return f"{value:.4g}" if value is not None else "—"


def make_report(data, crossings, extensions, mps, budget, median7):
    lines = [
        "# Supervised NQS capacity test at L=5 and L=7",
        "",
        "Both sizes used the saved off-point ED states and the repository LdepConvPlusFC "
        "with stride 2, Adam at 0.001, and summed full-sector squared amplitude error. "
        "Training used float32. Checkpoint errors used float64 on sign-aligned normalized "
        "sector amplitudes. The joint error is the larger of the two errors for the same seed.",
        "",
        "The coefficient count includes every weight and bias. The width-one pool shape "
        "repair restores the singleton channel axis before concatenation. The 24 original "
        "implementation failures were archived, and all 24 repaired trajectories completed. "
        "The archived failures were excluded from selection and success counts.",
        "",
        "## Calibration and pilot",
        "",
        "| L | (kernel, width) | Updates | Infidelity best / median | Energy error best / median | Median seconds |",
        "|---:|:---:|---:|---:|---:|---:|",
    ]
    for row in read_csv(OUT / "calibration.csv"):
        f = "/".join(sci(float(row[f"{stat}_infidelity"])) for stat in ("best", "median"))
        e = "/".join(sci(float(row[f"{stat}_relative_energy_error"])) for stat in ("best", "median"))
        lines.append(f"| {row['L']} | ({row['kernel']}, {row['width']}) | {row['updates']} | {f} | {e} | "
                     f"{float(row['median_training_seconds']):.2f} |")
    lines.extend([
        "",
        "The plotting archive lists infidelity and relative energy error of "
        "7.015e−5 and 1.67e−4 for L=5, "
        "and 3.389e−4 and 3.86e−4 for L=7. "
        "The archive supplies one value per metric and configuration, with no verified seed "
        "statistic or update count. The 2,000-update L=5 calibration matches the corresponding "
        "three rows in the [separate pilot](../nqs_pilot_L5_k2.csv) to floating-point precision.",
        "",
        "## Selected crossings at 10,000 updates",
        "",
        "All 24 configurations were screened on three seeds. Confirmations added seven "
        "new seeds to every promoted configuration. A replicated crossing requires two "
        "passing seeds in total, including at least one of the seven confirmation seeds. "
        "Counts below refer to the tested grid. A lower-count pass at 30,000 updates would "
        "leave the budget-dependent crossing unresolved.",
        "",
        "| L | Threshold | Metric | Coefficients (kernel, width) | Best | Median | Passes | New passes | Status |",
        "|---:|---:|:---|---:|---:|---:|---:|---:|:---|",
    ])
    names = {"infidelity": "Infidelity", "relative_energy_error": "Energy", "joint": "Joint"}
    for row in crossings:
        p = "observed_10k_"
        architecture = (f"{row[p+'coefficients']} ({row[p+'kernel']}, {row[p+'width']})"
                        if row[p+"coefficients"] is not None else "—")
        passes = f"{row[p+'successes']}/{row[p+'n_runs']}" if row[p+"n_runs"] else "—"
        new_passes = f"{row[p+'new_seed_successes']}/7" if row[p+"n_runs"] == 10 else "—"
        status = "Confirmed" if row["status"] == "confirmed_10000" else "Unresolved"
        lines.append(f"| {row['L']} | {row['tolerance']*100:g}% | {names[row['metric']]} | "
                     f"{architecture} | {sci(row[p+'best'])} | {sci(row[p+'median'])} | {passes} | {new_passes} | {status} |")
    lines.extend([
        "",
        "## 30,000-update continuations",
        "",
        "The selected configurations continued from each original seed's 10,000-update "
        "model and Adam state. The three-seed continuation results retain their own budget.",
        "",
        "| L | (kernel, width) | Coefficients | Metric | Best | Median | 1% passes | 0.1% passes |",
        "|---:|:---:|---:|:---|---:|---:|---:|---:|",
    ])
    for row in extensions:
        if row["tolerance"] != 0.01:
            continue
        strict = next(r for r in extensions if key(r) == key(row) and r["metric"] == row["metric"]
                      and r["tolerance"] == 0.001)
        lines.append(f"| {row['L']} | ({row['kernel']}, {row['width']}) | {row['coefficients']} | "
                     f"{names[row['metric']]} | {sci(row['best'])} | {sci(row['median'])} | "
                     f"{row['successes']}/3 | {strict['successes']}/3 |")
    lines.extend([
        "",
        "## Same-target MPS comparison",
        "",
        "| L | ED amplitudes | MPS coefficients | MPS infidelity | MPS relative energy error |",
        "|---:|---:|---:|---:|---:|",
    ])
    for L, (coefficients, f, e) in mps.items():
        lines.append(f"| {L} | {SECTOR_SIZES[L]} | {coefficients} | {sci(f)} | {sci(e)} |")
    lines.extend([
        "",
        "These measured MPS points reproduce the saved SVD-compression sweep at the 0.01 "
        "normalized singular-value cutoff, using the same two cached ED targets. Each "
        "MPS point meets both errors at both tolerances. The MPS counts are constructive "
        "storage counts for the measured settings.",
        "",
        "## Runtime budget through L=19",
        "",
        f"The median 10,000-update L=7 screening trajectory took {median7:.2f} seconds "
        "on one CPU worker with up to 12 such workers active. The table scales that "
        "time by sector size at fixed architecture as a planning proxy. Larger kernels, "
        "widths, memory traffic, and available hardware can change throughput. "
        "Time a short full-sector run at each larger size before committing to the "
        "10,000-update budget. Start with three seeds per configuration and reserve "
        "seven additional seeds for selected crossings.",
        "",
        "| L | ED amplitudes | Projected hours for one three-seed 10,000-update configuration |",
        "|---:|---:|---:|",
    ])
    for row in budget:
        lines.append(f"| {row['L']} | {row['sector_size']:,} | {row['three_seed_10k_worker_hours_proxy']:.3g} |")
    lines.extend([
        "",
        "Per-checkpoint measurements are in [checkpoints.csv](checkpoints.csv), with status, "
        "raw norm, exact update counts, elapsed seconds, both errors, and weight counts. "
        "See [screening](screening_10000.csv), [confirmations](confirmations_10000.csv), "
        "[continuations](extensions_30000.csv), [crossings](crossings.csv), "
        "and the [checkpoint validation](validation.json) for details. "
        "The [shared plot](../nqs_threshold_curves.pdf) shows observed 10,000-update crossings "
        "and also includes the separate larger-size screen.",
    ])
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def main():
    torch.set_num_threads(1)
    data = verify_checkpoints()
    crossings, extensions, mps = compare_crossings()
    budget, median7 = runtime_budget(data)
    make_report(data, crossings, extensions, mps, budget, median7)


if __name__ == "__main__":
    main()
