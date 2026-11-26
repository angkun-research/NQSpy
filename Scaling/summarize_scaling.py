"""Summarize fresh default-schedule histories by architecture and threshold."""
import csv
import sys
from collections import defaultdict

import numpy as np

from nqs_precision_scan import HERE, count


def main():
    groups = defaultdict(list)
    finished_seeds = defaultdict(set)
    for path in sorted((HERE / "results").glob("l[0-9]*_exponential/L*_s*.npz")):
        with np.load(path) as data:
            length, kernel, width, seed = map(int, data["config"])
            errors = data["history"][:, 1:]
        if len(errors) == 100000 or np.min(errors[-1]) < 1e-8:
            finished_seeds[length, kernel, width].add(seed)
        for power in range(2, 9):
            threshold = 10.0 ** -power
            passed = np.flatnonzero(np.min(errors, axis=1) < threshold)
            groups[length, kernel, width, threshold].append(
                (seed, len(errors), int(passed[0]) + 1 if passed.size else None))
    writer = csv.writer(sys.stdout)
    writer.writerow(("L", "k", "h", "P", "threshold", "saved_seeds", "finished_seeds",
                     "passing_seeds", "witness_seed", "witness_update"))
    for (length, kernel, width, threshold), runs in sorted(groups.items()):
        hits = [(epoch, seed) for seed, _, epoch in runs if epoch is not None]
        finished = len(finished_seeds[length, kernel, width])
        epoch, seed = min(hits, default=("", ""))
        writer.writerow((length, kernel, width, count(length, kernel, width), threshold,
                         len(runs), finished, len(hits), seed, epoch))


if __name__ == "__main__":
    main()
