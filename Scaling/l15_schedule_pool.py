"""Run the paired L=15 schedule tests with three independent workers per GPU."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import torch
from l15_late_lr import continue_seed
from nqs_precision_scan import fit


def worker(slot):
    gpu = slot % 2
    torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"
    for seed in range(1234 + slot, 1244, 6):
        if seed != 1234:
            for rate in (0.001, 0.0001):
                continue_seed(rate, device, seed)
        for limit in range(20000, 100001, 20000):
            fit((15, 14, 69, seed, limit, device), high_rate_updates=0, exponential=True)
            print("exponential", seed, "budget", limit, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        list(pool.map(worker, range(6)))
