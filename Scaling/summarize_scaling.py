"""Summarize fresh default-schedule histories by architecture and threshold."""
import csv
import sys
from collections import defaultdict

import numpy as np

from nqs_training import HERE, count


def main():
    groups = defaultdict(list)
    finished_seeds = defaultdict(set)
    results = HERE / "results"
    paths = sorted([*results.glob("l[0-9]*_exponential/L*_s*.npz"),
                    *results.glob("l[0-9]*_exponential_infidelity/L*_s*.npz")])
    for path in paths:
        with np.load(path) as data:
            length, kernel, width, seed = map(int, data["config"])
            objective = str(data["objective"]) if "objective" in data else "amplitude_sse"
            errors = data["history"][:, 1:]
        architecture = length, kernel, width, objective
        if len(errors) == 100000 or np.min(errors[-1]) < 1e-8:
            finished_seeds[architecture].add(seed)
        for power in range(2, 9):
            threshold = 10.0 ** -power
            passed = np.flatnonzero(np.min(errors, axis=1) < threshold)
            groups[(*architecture, threshold)].append(
                (seed, len(errors), int(passed[0]) + 1 if passed.size else None))
    writer = csv.writer(sys.stdout)
    writer.writerow(("L", "k", "h", "P", "objective", "threshold", "saved_seeds", "finished_seeds",
                     "passing_seeds", "witness_seed", "witness_update"))
    for (length, kernel, width, objective, threshold), runs in sorted(groups.items()):
        hits = [(epoch, seed) for seed, _, epoch in runs if epoch is not None]
        finished = len(finished_seeds[length, kernel, width, objective])
        epoch, seed = min(hits, default=("", ""))
        writer.writerow((length, kernel, width, count(length, kernel, width), objective, threshold,
                         len(runs), finished, len(hits), seed, epoch))


if __name__ == "__main__":
    main()
