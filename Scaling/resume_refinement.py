"""Run one pending constant-rate refinement seed from the exported HPC manifest."""
import argparse
import csv
from pathlib import Path
from nqs_precision_scan import HERE, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "results/hpc_refinement_manifest.csv")
    parser.add_argument("--index", required=True, type=int, help="Zero-based index among pending rows")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with args.manifest.open() as stream:
        pending = [row for row in csv.DictReader(stream) if row["status"] == "pending"]
    if not 0 <= args.index < len(pending):
        parser.error(f"choose an index from 0 through {len(pending)-1}")
    row = pending[args.index]
    (HERE / "results/nqs_precision_scan").mkdir(exist_ok=True, parents=True)
    (HERE / "data/cache/nqs_precision_scan").mkdir(exist_ok=True, parents=True)
    job = tuple(int(row[key]) for key in ("L", "kernel", "width", "seed", "target_updates"))
    fit((*job, args.device), high_rate_updates=0)


if __name__ == "__main__":
    main()
