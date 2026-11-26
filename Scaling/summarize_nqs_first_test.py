"""Select confirmations and report the fixed-budget NQS capacity test."""
import argparse
import csv
import itertools
import json
import math
from statistics import median

from nqs_first_test import (
    CALIBRATION, CONFIRM_SEEDS, GRID, OUT, RECORDS, SCREEN_SEEDS,
    SECTOR_SIZES, count, tag, write_json,
)

METRICS = ("infidelity", "relative_energy_error", "joint")
TOLERANCES = (0.01, 0.001)
ARCHIVE = {  # Central values in the first PhysicalFids and RelativeEerrors series.
    (5, 2, 2): (0.9999298453330994, 1.67e-4),
    (7, 2, 3): (0.9996610879898072, 3.86e-4),
}


def metric_value(row, metric):
    if row["status"] != "ok":
        return math.inf
    if metric == "joint":
        return max(row["infidelity"], row["relative_energy_error"])
    return row[metric]


def checkpoint_rows(config, seeds, updates):
    rows = []
    for seed in seeds:
        path = RECORDS / f"{tag(config, seed, updates)}.json"
        if not path.is_file():
            raise ValueError(f"Missing checkpoint result {path.name}")
        row = json.loads(path.read_text())
        if row["status"] == "failed":
            raise ValueError(f"Implementation failure requires repair {path.name}: {row.get('failure')}")
        if row["status"] == "ok" and row["completed_updates"] != updates:
            raise ValueError(f"Successful checkpoint has wrong update count: {path.name}")
        rows.append(row)
    return rows


def write_csv(name, rows):
    path = OUT / name
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite(value):
    return value if math.isfinite(value) else None


def summarize(rows, metric, tol):
    values = [metric_value(row, metric) for row in rows]
    config = (rows[0]["L"], rows[0]["kernel"], rows[0]["width"])
    successes = [row["seed"] for row, value in zip(rows, values, strict=True) if value <= tol]
    return dict(L=config[0], kernel=config[1], width=config[2], coefficients=count(*config),
                ed_sector_size=SECTOR_SIZES[config[0]], updates=rows[0]["requested_updates"],
                metric=metric, tolerance=tol, n_runs=len(rows),
                valid_runs=sum(math.isfinite(value) for value in values), best=finite(min(values)),
                median=finite(median(values)), successes=len(successes),
                new_seed_successes=sum(seed in CONFIRM_SEEDS for seed in successes),
                success_seeds=" ".join(str(seed) for seed in successes),
                median_training_seconds=median(row["training_seconds"] for row in rows))


def key(row):
    return row["L"], row["kernel"], row["width"]


def score(row):
    return row["best"] if row["best"] is not None else math.inf


def at_count(rows, coefficients):
    return [row for row in rows if row["coefficients"] == coefficients]


def cheaper_rivals(rows, coefficients):
    nearest = max((row["coefficients"] for row in rows if row["coefficients"] < coefficients), default=0)
    return at_count(rows, nearest)


def groups():
    return itertools.product(SECTOR_SIZES, METRICS, TOLERANCES)


def group(rows, L, metric, tolerance):
    return [row for row in rows if (row["L"], row["metric"], row["tolerance"]) == (L, metric, tolerance)]


def summaries(configs, seeds, updates):
    return [
        summarize(rows, metric, tolerance)
        for config in configs
        for rows in [checkpoint_rows(config, seeds, updates)]
        for metric, tolerance in itertools.product(METRICS, TOLERANCES)
    ]


def select_confirmation(screen):
    decisions = []
    promoted = set()
    for L, metric, tolerance in groups():
        candidates = group(screen, L, metric, tolerance)
        passing = [row for row in candidates if row["successes"]]
        closest = []
        if passing:
            winner_count = min(row["coefficients"] for row in passing)
            winning_tier = at_count(candidates, winner_count)
            rivals = cheaper_rivals(candidates, winner_count)
        else:
            best = min(map(score, candidates))
            closest = [row for row in candidates if score(row) == best]
            winner_count = min(row["coefficients"] for row in closest)
            winning_tier = sorted({key(row) for miss in closest for row in at_count(candidates, miss["coefficients"])})
            winning_tier = [row for row in candidates if key(row) in winning_tier]
            rivals = []
        nearby = [row for row in candidates if row["coefficients"] < winner_count
                  and score(row) <= 3 * tolerance]
        selected = {key(row) for row in winning_tier + rivals + nearby}
        promoted.update(selected)
        decisions.append(dict(
            L=L, metric=metric, tolerance=tolerance, selected=sorted(selected),
            screened_passing=[key(row) for row in passing if row["coefficients"] == winner_count],
            selected_count_ties=[key(row) for row in winning_tier],
            nearest_cheaper=[key(row) for row in rivals], near_tolerance_cheaper=[key(row) for row in nearby],
            closest_misses=[key(row) for row in closest],
        ))
    return {"configurations": sorted(promoted), "decisions": decisions}


def select_extension(screen, confirm):
    decisions, extend = [], set()
    for L, metric, tolerance in groups():
        candidates = group(screen, L, metric, tolerance)
        confirmed_group = group(confirm, L, metric, tolerance)
        upgraded = {key(row): row for row in confirmed_group}
        latest = [upgraded.get(key(row), row) for row in candidates]
        observed = sorted((row for row in latest if row["successes"]),
                          key=lambda row: (row["coefficients"], score(row), key(row)))
        repeated = [row for row in observed if row["n_runs"] == 10 and row["new_seed_successes"]
                    and row["successes"] >= 2]
        cheapest = observed[0] if observed else None
        reasons = []
        if cheapest is None:
            reasons.append("no passing state at 10000 updates")
            best = min(map(score, latest))
            winners = [row for row in latest if score(row) == best]
        else:
            winners = [row for row in observed if row["coefficients"] == cheapest["coefficients"]]
            if not any(row in repeated for row in winners):
                reasons.append("lowest observed passing count did not replicate on a confirmation seed")
            if any(row["coefficients"] < cheapest["coefficients"] and not row["successes"]
                   and score(row) <= 3 * tolerance for row in latest):
                reasons.append("a cheaper tested configuration missed by at most threefold")
        rivals = {key(row) for w in winners for row in cheaper_rivals(latest, w["coefficients"])}
        selection = sorted({key(row) for row in winners} | rivals) if reasons else []
        extend.update(selection)
        decisions.append(dict(
            L=L, metric=metric, tolerance=tolerance, reasons=reasons, selected=selection,
            candidates=[key(row) for row in winners], nearest_cheaper=sorted(rivals),
            lowest_observed=cheapest, lowest_replicated=repeated[0] if repeated else None,
        ))
    return {
        "operational_confirmation_rule": "At least two successful seeds total, including at least one of seeds 1237–1243, at 10000 updates.",
        "ambiguity_rule": "No pass, a failure to replicate the lowest passing count, or a cheaper miss within threefold of tolerance at 10000 updates.",
        "configurations": sorted(extend), "decisions": decisions,
    }


def write_calibration():
    output = []
    for config in CALIBRATION:
        archive_fidelity, archive_energy_error = ARCHIVE[config]
        for updates in (2000, 10000):
            rows = checkpoint_rows(config, SCREEN_SEEDS, updates)
            infidelity = summarize(rows, "infidelity", 0.01)
            energy = summarize(rows, "relative_energy_error", 0.01)
            output.append(dict(
                L=config[0], kernel=config[1], width=config[2], coefficients=count(*config), updates=updates,
                best_infidelity=infidelity["best"], median_infidelity=infidelity["median"],
                best_relative_energy_error=energy["best"], median_relative_energy_error=energy["median"],
                median_training_seconds=infidelity["median_training_seconds"],
                archived_infidelity=1-archive_fidelity, archived_relative_energy_error=archive_energy_error,
            ))
    write_csv("calibration.csv", output)
    return output


def main(stage):
    calibration = write_calibration()
    if stage == "calibration":
        for row in calibration:
            print(row)
        return
    screen = summaries(GRID, SCREEN_SEEDS, 10000)
    write_csv("screening_10000.csv", screen)
    confirmation = select_confirmation(screen)
    write_json(OUT / "confirmation_selection.json", confirmation)
    print("Confirmation configurations:", confirmation["configurations"])
    if stage == "screen":
        return
    promoted = [tuple(config) for config in confirmation["configurations"]]
    confirmations = summaries(promoted, SCREEN_SEEDS + CONFIRM_SEEDS, 10000)
    write_csv("confirmations_10000.csv", confirmations)
    extension = select_extension(screen, confirmations)
    write_json(OUT / "extension_selection.json", extension)
    print("Extension configurations:", extension["configurations"])
    if stage == "confirmation":
        return
    extended = [tuple(config) for config in extension["configurations"]]
    extensions = summaries(extended, SCREEN_SEEDS, 30000)
    write_csv("extensions_30000.csv", extensions)
    rows = sorted(
        (json.loads(path.read_text()) for path in RECORDS.glob("*.json")),
        key=lambda row: (*key(row), row["seed"], row["requested_updates"]),
    )
    write_csv("checkpoints.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibration", "screen", "confirmation", "extension"))
    main(parser.parse_args().stage)
