"""Fixed-cap overlap optimization and checks against the full ED sector vector."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

from charge_mps import (
    ABS_SVD_TOL, CHARGE, block_svd, canonical_error, factor_target, half_sweep,
    inner, reverse_sites, right_canonical_initializer, sector_amplitudes, validate_structure,
)

HERE = Path(__file__).resolve().parent
GRID = (2, 4, 8, 16, 32, 64)
THRESHOLDS = (1e-2, 1e-3)
FIDELITY_THRESHOLDS = (1e-2, 1e-3, 1e-4)
TIGHT_JOINT_THRESHOLDS = (1e-5, 1e-6, 1e-7, 1e-8)
SWEEP_TOL = 1e-11
SWEEP_LIMIT = 60
CHECK_TOL = 3e-12


def passes_threshold(row, threshold):
    if threshold == 0.01:
        return row["infidelity"] < threshold and abs(row["relative_energy_error"]) < threshold
    return row["infidelity"] <= threshold


def save_mps(path, tensors):
    np.savez(path, **{
        f"site{i}_q{charge}_p{local}": block
        for i, site in enumerate(tensors) for (charge, local), block in sorted(site.items())
    })


def direct_schmidt(codes, vector, cut):
    prefix = codes & ((1 << (2 * cut)) - 1)
    suffix = codes >> (2 * cut)
    charge = sum(np.take(CHARGE, (prefix >> (2 * site)) & 3) for site in range(cut))
    values = []
    for q in np.unique(charge):
        mask = charge == q
        rows, row_idx = np.unique(prefix[mask], return_inverse=True)
        cols, col_idx = np.unique(suffix[mask], return_inverse=True)
        matrix = np.zeros((len(rows), len(cols)))
        matrix[row_idx, col_idx] = vector[mask]
        values.extend(block_svd(matrix)[1])
    return np.sort(values)[::-1]


def optimize(initial, target, cap, limit):
    fit = initial.copy()
    best = fit.copy()
    best_overlap = abs(inner(best, target))
    trace = [best_overlap]
    converged = False
    rejected = False
    for _ in range(limit):
        before_cycle = best_overlap
        for move_right in (True, False):
            half_sweep(fit, target, cap, move_right)
            overlap = abs(inner(fit, target))
            if overlap < trace[-1] - CHECK_TOL:
                rejected = True
                break
            if not move_right and overlap >= best_overlap:
                best_overlap, best = overlap, fit.copy()
            trace.append(overlap)
        if rejected:
            break
        if best_overlap - before_cycle <= SWEEP_TOL:
            converged = True
            break
    return best, best_overlap, trace, converged, rejected


def main(length, *, fidelity_only=False, joint_tight=False):
    cache, results = HERE / "data/cache", HERE / "results"
    fit_cache = (cache / "mps_joint_tight" if joint_tight else
                 cache / "mps_fidelity" if fidelity_only else cache)
    fit_cache.mkdir(exist_ok=True)
    thresholds = (TIGHT_JOINT_THRESHOLDS if joint_tight else
                  FIDELITY_THRESHOLDS if fidelity_only else THRESHOLDS)
    first_cap = 1
    benchmark = HERE / "benchmark_data/mps_thresholds.csv"
    if joint_tight and benchmark.is_file():
        with benchmark.open(newline="") as source:
            first_cap = next((int(row["bond_cap"]) for row in csv.DictReader(source)
                              if int(row["L"]) == length and float(row["threshold"]) == 1e-4), 1)

    def passes(row, threshold):
        if joint_tight:
            return max(row["infidelity"], abs(row["relative_energy_error"])) < threshold
        if fidelity_only:
            return row["infidelity"] < threshold
        return passes_threshold(row, threshold)

    with np.load(cache / f"ed_L{length}.npz") as archive:
        codes, vector, levels = (archive[key] for key in ("codes", "target", "levels"))
    matrix = load_npz(cache / f"hamiltonian_L{length}.npz")
    target, spectra = factor_target(codes, vector, length)
    reconstructed = sector_amplitudes(target, codes)
    reconstructed_norm = np.linalg.norm(reconstructed)
    energy = reconstructed @ (matrix @ reconstructed) / reconstructed_norm**2
    reconstruction_error = np.linalg.norm(vector - reconstructed)
    target_dim, target_count, _ = validate_structure(target, None)
    canonical = canonical_error(target, length - 1)
    cut = length // 2
    spectrum = direct_schmidt(codes, vector, cut)
    factored_spectrum = spectra[cut - 1]
    padded_spectrum = np.zeros_like(spectrum)
    padded_spectrum[:len(factored_spectrum)] = factored_spectrum
    schmidt_difference = float(np.max(np.abs(spectrum - padded_spectrum)))
    spectrum_weight_error = float(max(abs(np.dot(s, s) - 1) for s in spectra))
    expectation_difference = float(abs(energy - levels[0]))
    assert abs(reconstructed_norm - 1) < CHECK_TOL
    assert reconstruction_error < CHECK_TOL and expectation_difference < CHECK_TOL
    assert canonical < CHECK_TOL and schmidt_difference < CHECK_TOL and spectrum_weight_error < CHECK_TOL
    print(f"L={length} target reconstruction L2={reconstruction_error:.3e}, "
          f"energy error={expectation_difference:.3e}, Schmidt error={schmidt_difference:.3e}", flush=True)
    save_mps(fit_cache / f"target_mps_L{length}.npz", target)

    records = {}

    def evaluate(cap, warm_starts, reversed_target=None):
        initial = right_canonical_initializer(target, cap)
        initial_overlap = abs(inner(initial, target))
        initial_direct = sector_amplitudes(initial, codes)
        initial_norm = np.linalg.norm(initial_direct)
        initial_direct_overlap = abs(vector @ initial_direct) / initial_norm
        assert abs(initial_norm - 1) < CHECK_TOL
        assert abs(initial_overlap - initial_direct_overlap) < CHECK_TOL
        assert canonical_error(initial, 0) < CHECK_TOL
        validate_structure(initial, cap)
        fit, overlap, trace, converged, rejected = optimize(initial, target, cap, SWEEP_LIMIT)
        start = "right-to-left SVD"
        restarts = []

        def try_restart(restart, label, minimum_gain):
            nonlocal fit, overlap, trace, converged, rejected, start
            result = optimize(restart, target, cap, SWEEP_LIMIT)
            restart_fit, restart_overlap, restart_trace, restart_converged, restart_rejected = result
            restarts.append({
                "start": label, "overlap": restart_overlap, "converged": restart_converged,
                "rejected": restart_rejected, "half_sweep_overlaps": restart_trace,
            })
            if restart_overlap > overlap + minimum_gain:
                fit, overlap, trace, converged, rejected = result
                start = label

        if reversed_target is not None:
            opposite = reverse_sites(right_canonical_initializer(reversed_target, cap))
            opposite = right_canonical_initializer(opposite, cap)
            assert canonical_error(opposite, 0) < CHECK_TOL
            try_restart(opposite, "left-to-right SVD", CHECK_TOL)
        lower = max(warm_starts, key=lambda q: records[q]["overlap"], default=None)
        if lower is not None and (overlap < records[lower]["overlap"] + CHECK_TOL or not converged):
            try_restart(warm_starts[lower], f"cap {lower}", 0)
        direct = sector_amplitudes(fit, codes)
        norm = np.linalg.norm(direct)
        fidelity = float(abs(vector @ direct) / norm)
        infidelity = float(np.linalg.norm(vector - np.copysign(1, vector @ direct) * direct / norm)**2 / 2)
        fit_energy = float(direct @ (matrix @ direct) / norm**2)
        max_dim, coefficients, dims = validate_structure(fit, cap)
        schmidt_bound = float(min(np.dot(s[:cap], s[:cap]) for s in [*spectra, spectrum]))
        canonical_fit = canonical_error(fit, 0)
        assert abs(norm - 1) < CHECK_TOL and canonical_fit < CHECK_TOL
        assert abs(fidelity - overlap) < CHECK_TOL and abs(infidelity - (1 - fidelity)) < CHECK_TOL
        assert fidelity + CHECK_TOL >= initial_direct_overlap
        assert fidelity**2 <= schmidt_bound + CHECK_TOL
        assert fit_energy >= levels[0] - CHECK_TOL
        record = {
            "cap": cap, "max_bond_dim": max_dim, "coefficients": coefficients,
            "initial_overlap": float(initial_direct_overlap), "overlap": fidelity,
            "infidelity": infidelity, "energy": fit_energy,
            "relative_energy_error": float((fit_energy - levels[0]) / abs(levels[0])),
            "norm_error": float(abs(norm - 1)),
            "contraction_difference": float(abs(fidelity - overlap)),
            "canonical_error": canonical_fit,
            "schmidt_fidelity_squared_upper_bound": schmidt_bound,
            "sweeps": len(trace[1:]) // 2, "converged": converged,
            "rejected_half_sweep": rejected, "start": start, "bond_dimensions": dims,
            "half_sweep_overlaps": trace, "restarts": restarts,
        }
        save_mps(fit_cache / f"fit_L{length}_cap{cap}.npz", fit)
        print(f"L={length} cap={cap:2} dim={max_dim:2} coeffs={coefficients:5} "
              f"1-f={infidelity:.9g} f_svd={initial_direct_overlap:.12g} "
              f"sweeps={record['sweeps']} converged={converged} start={start}", flush=True)
        return record, fit

    fits = {}
    consecutive_caps = fidelity_only or joint_tight
    initial_caps = range(first_cap, target_dim + 1) if consecutive_caps else GRID
    for cap in initial_caps:
        records[cap], fits[cap] = evaluate(cap, fits)
        if consecutive_caps and passes(records[cap], min(thresholds)):
            break
    tested_initial_caps = sorted(records)
    refine = set()
    if not consecutive_caps:
        for threshold in thresholds:
            passing = next((q for q in GRID if passes(records[q], threshold)), None)
            if passing is not None:
                previous = max((q for q in GRID if q < passing), default=1)
                refine.update(range(previous + 1, passing))
    for cap in sorted(refine):
        records[cap], fits[cap] = evaluate(cap, {q: fit for q, fit in fits.items() if q < cap})
    # Try the opposite truncation direction where a lower-count miss can still
    # cross an accuracy threshold without violating the Schmidt bound.
    restart_caps = set()
    for threshold in thresholds:
        best_count = min(
            (r["coefficients"] for r in records.values() if passes(r, threshold)),
            default=np.inf,
        )
        restart_caps.update(
            cap for cap, r in records.items()
            if r["coefficients"] < best_count and not passes(r, threshold)
            and r["schmidt_fidelity_squared_upper_bound"] + CHECK_TOL >= (1 - threshold)**2
        )
    if restart_caps:
        reversed_target = reverse_sites(right_canonical_initializer(target, None))
        for cap in sorted(restart_caps):
            records[cap], fits[cap] = evaluate(
                cap, {q: fit for q, fit in fits.items() if q < cap}, reversed_target
            )
    # Revisit a larger-cap point if an intervening cap improved the best overlap.
    for cap in sorted(records):
        smaller = {q: fit for q, fit in fits.items() if q < cap}
        if smaller and records[cap]["overlap"] < max(records[q]["overlap"] for q in smaller) - CHECK_TOL:
            records[cap], fits[cap] = evaluate(cap, smaller)

    ordered = [records[q] for q in sorted(records)]
    drops = [
        float(a["overlap"] - b["overlap"]) for a, b in zip(ordered, ordered[1:])
        if a["overlap"] > b["overlap"] + CHECK_TOL
    ]
    threshold_results = {}
    for threshold in thresholds:
        reached = [row for row in ordered if passes(row, threshold)]
        best = min(reached, key=lambda row: row["coefficients"], default=None)
        threshold_results[str(threshold)] = None if best is None else {
            key: best[key] for key in ("cap", "max_bond_dim", "coefficients", "infidelity", "relative_energy_error", "converged")
        }
    report = {
        "length": length,
        "ed_metadata": f"ed_L{length}.json",
        "target_max_bond_dim": target_dim, "target_coefficients": target_count,
        "target_reconstruction_l2": float(reconstruction_error),
        "target_reconstruction_max_abs": float(np.max(np.abs(vector - reconstructed))),
        "target_reconstruction_norm_error": float(abs(reconstructed_norm - 1)),
        "target_reconstruction_energy_difference": expectation_difference,
        "target_canonical_error": canonical, "independent_schmidt_cut": cut,
        "schmidt_max_difference": schmidt_difference, "schmidt_weight_error": spectrum_weight_error,
        "svd_absolute_tolerance": ABS_SVD_TOL, "max_bidirectional_sweeps": SWEEP_LIMIT,
        "sweep_absolute_overlap_tolerance": SWEEP_TOL, "validation_tolerance": CHECK_TOL,
        "base_caps": tested_initial_caps, "refined_caps": sorted(refine),
        "opposite_svd_restart_caps": sorted(restart_caps),
        "overlap_drops_above_tolerance": drops, "threshold_results": threshold_results,
        "fits": ordered,
    }
    if joint_tight:
        report["threshold_rule"] = "fidelity error and absolute relative energy error both below threshold"
    elif fidelity_only:
        report["threshold_rule"] = "1 - absolute normalized overlap < threshold"
    stem = (f"mps_joint_tight_L{length}" if joint_tight else
            f"mps_fidelity_L{length}" if fidelity_only else f"mps_L{length}")
    (results / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    with (results / f"{stem}.csv").open("w", newline="") as handle:
        fields = [key for key in ordered[0] if key not in ("half_sweep_overlaps", "restarts", "bond_dimensions")]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    print(json.dumps(threshold_results, indent=2))
    if drops:
        raise ValueError(f"Convergence check failed: larger-cap overlap drops {drops}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int, choices=range(5, 20, 2))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fidelity-only", action="store_true",
                      help="test consecutive caps from 1 through the first 1e-4 fidelity-only pass")
    mode.add_argument("--joint-tight", action="store_true",
                      help="extend the consecutive-cap sweep through the first joint 1e-8 pass")
    args = parser.parse_args()
    main(args.length, fidelity_only=args.fidelity_only, joint_tight=args.joint_tight)
