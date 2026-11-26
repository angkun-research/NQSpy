"""Compare two exponential decay ranges against the completed reference cohort."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from nqs_precision_scan import fit


def worker(slot):
    gpu = slot % 2
    torch.cuda.set_device(gpu)
    jobs = [(seed, start, end) for seed in range(1234, 1244)
            for start, end in ((0.01, 0.00001), (0.1, 0.0001))]
    for seed, start, end in jobs[slot::6]:
        for limit in range(20000, 100001, 20000):
            fit((15, 14, 69, seed, limit, f"cuda:{gpu}"), lr_start=start, lr_end=end)
            print(seed, start, end, limit, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        list(pool.map(worker, range(6)))
