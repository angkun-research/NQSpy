"""Resume the high-start-rate cohort and report divergent seeds independently."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from nqs_precision_scan import fit


def worker(slot):
    torch.cuda.set_device(1)
    for seed in range(1234 + slot, 1244, 3):
        try:
            for limit in range(20000, 100001, 20000):
                fit((15, 14, 69, seed, limit, "cuda:1"), lr_start=0.1, lr_end=0.0001)
                print(seed, limit, flush=True)
        except FloatingPointError as exc:
            print("Diverged", exc, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        list(pool.map(worker, range(3)))
