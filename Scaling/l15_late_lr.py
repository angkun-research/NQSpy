"""Compare two Adam continuation rates from the same L=15 seed checkpoint."""
import argparse
from shutil import copyfile

import torch
import numpy as np

import nqs_precision_scan as scan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=float, choices=[0.001, 0.0001])
    parser.add_argument("device")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    continue_seed(args.rate, args.device, args.seed)


def continue_seed(rate, device, seed):
    stem = f"L15_k14_h69_s{seed}"
    branch = f"l15_late_lr_{rate:g}"
    scan.OUT = scan.HERE / "results" / branch
    scan.CACHE = scan.HERE / "data/cache" / branch
    scan.OUT.mkdir(exist_ok=True)
    scan.CACHE.mkdir(exist_ok=True)
    result = scan.OUT / f"{stem}.npz"
    checkpoint = scan.CACHE / f"{stem}.pt"
    if not result.exists():
        source = "nqs_lr_switch_5000"
        state = torch.load(scan.CACHE.parent / source / checkpoint.name, map_location="cpu")
        assert state["epoch"] == 100000
        for group in state["optimizer"]["param_groups"]:
            group["lr"] = rate
        torch.save(state, checkpoint)
        copyfile(scan.OUT.parent / source / result.name, result)
    scan.fit((15, 14, 69, seed, 120000, device), high_rate_updates=0)
    with np.load(result) as data:
        history = data["history"]
    late = history[100000:, 1:]
    print(rate, len(history), late.min(axis=0), late.argmin(axis=0) + 100001, late[-1], flush=True)


if __name__ == "__main__":
    main()
