"""Run the supervised L=5,7 capacity test on the saved off-point ED targets."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import load_npz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from NeuralNetworks import LdepConvPlusFC

OUT = HERE / "results" / "nqs_first_test"
RECORDS = OUT / "records"
CHECKPOINTS = HERE / "data/cache" / "nqs_first_test"
CALIBRATION = ((5, 2, 2), (7, 2, 3))
GRID = tuple(sorted(set(CALIBRATION) | {(5, k, 1) for k in range(2, 5)}
                    | {(7, k, h) for k in range(2, 7) for h in range(1, 5)}))
SCREEN_SEEDS = tuple(range(1234, 1237))
CONFIRM_SEEDS = tuple(range(1237, 1244))
SECTOR_SIZES = {5: 30, 7: 140}
BUDGET = 512
LR = 0.001


def count(L, k, h):
    return h * (4 * k + h + L + 3) + 1


def tag(config, seed, updates):
    L, k, h = config
    return f"L{L}_k{k}_h{h}_seed{seed}_u{updates}"


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@lru_cache(maxsize=None)
def load_data(L):
    with np.load(HERE / "data/cache" / f"ed_L{L}.npz") as data:
        codes, vector, energy = data["codes"], data["target"], float(data["levels"][0])
    metadata = json.loads((HERE / "results" / f"ed_L{L}.json").read_text())
    matrix = load_npz(HERE / "data/cache" / f"hamiltonian_L{L}.npz")
    digits = (codes[:, None] >> (2 * np.arange(L))) & 3
    assert metadata["couplings"] == {"t1": 1., "t2": .5, "J1": 1., "J2": .9}
    assert len(codes) == SECTOR_SIZES[L] and len(np.unique(codes)) == len(codes)
    for physical, expected in enumerate((1, L // 2, L // 2, 0)):
        assert np.all((digits == physical).sum(axis=1) == expected)
    assert hashlib.sha256(codes.astype("<i8").tobytes()).hexdigest() == metadata["basis_sha256"]
    assert hashlib.sha256(vector.astype("<f8").tobytes()).hexdigest() == metadata["target_sha256"]
    assert abs(np.linalg.norm(vector) - 1) < 1e-12
    assert np.linalg.norm(matrix @ vector - energy * vector) < 1e-12
    x = torch.nn.functional.one_hot(torch.from_numpy(digits), 4).to(torch.float32)
    y = torch.tensor(vector, dtype=torch.float32)
    return x, y, vector, matrix, energy, metadata["target_sha256"]


def measure(model, x, vector, matrix, energy):
    with torch.no_grad():
        raw = model(x).detach().numpy().astype(np.float64)
    norm = np.linalg.norm(raw)
    if not np.isfinite(norm) or any(not torch.isfinite(p).all() for p in model.parameters()):
        return {"status": "nonfinite"}, raw
    metrics = {"raw_norm": float(norm), "summed_squared_error": float(np.sum((raw - vector)**2))}
    if norm == 0:
        return dict(metrics, status="zero_norm"), raw
    psi = raw / norm
    dot = psi @ vector
    infidelity = np.sum((psi - np.copysign(1, dot) * vector)**2) / 2
    fitted_energy = psi @ (matrix @ psi)
    rel_error = abs(fitted_energy - energy) / abs(energy)
    assert abs(infidelity - (1 - abs(dot))) < 1e-12
    assert fitted_energy >= energy - 1e-12
    return dict(metrics, status="ok", infidelity=float(infidelity),
                relative_energy_error=float(rel_error), energy=float(fitted_energy)), raw


def base_row(config, seed, updates, phase):
    L, k, h = config
    return dict(phase=phase, L=L, kernel=k, width=h, coefficients=count(L, k, h),
                inactive_conv_weights=2 * k * h, ed_sector_size=SECTOR_SIZES[L],
                seed=seed, requested_updates=updates)


def restore_pool_axis(_module, _inputs, output):
    # The repository forward squeezes a trailing spatial axis. Geometric pooling
    # has already removed that axis, so width one would lose its channel axis.
    return output.unsqueeze(-1)


def run_trajectory(job):
    config, seed, endpoints, phase = job
    L, k, h = config
    pending = [u for u in endpoints if not (RECORDS / f"{tag(config, seed, u)}.json").exists()]
    if not pending:
        return []
    start, elapsed, completed = 0, 0.0, 0
    published = []
    try:
        x, y, vector, matrix, energy, target_hash = load_data(L)
        torch.manual_seed(seed)
        model = LdepConvPlusFC(L, Conv_dim=h, kernel_size=k, stride=2, ifFC=False)
        if h == 1:
            model.pool.register_forward_hook(restore_pool_axis)
        assert count(*config) == sum(p.numel() for p in model.parameters()) <= BUDGET
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        if phase == "extension" or pending[0] != endpoints[0]:
            start = 10000 if phase == "extension" else 2000
            state = torch.load(CHECKPOINTS / f"{tag(config, seed, start)}.pt",
                               map_location="cpu", weights_only=True)
            assert state["config"] == list(config) and state["seed"] == seed
            assert state["updates"] == start and state["target_sha256"] == target_hash
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            elapsed = state["training_seconds"]
            completed = start
        for endpoint in pending:
            tick = perf_counter()
            segment_start = completed
            failure = None
            for update in range(completed + 1, endpoint + 1):
                optimizer.zero_grad()
                loss = (model(x) - y).square().sum()
                if not torch.isfinite(loss):
                    failure = f"nonfinite loss before update {update}"
                    break
                loss.backward()
                optimizer.step()
                completed = update
            elapsed_segment = perf_counter() - tick
            elapsed += elapsed_segment
            row = base_row(config, seed, endpoint, phase)
            row.update(completed_updates=completed, training_seconds=elapsed,
                       segment_updates=completed - segment_start, segment_seconds=elapsed_segment,
                       target_sha256=target_hash)
            if failure is None:
                metrics, raw = measure(model, x, vector, matrix, energy)
                row.update(metrics)
                if row["status"] != "nonfinite":
                    cp_name = f"{tag(config, seed, endpoint)}.pt"
                    checkpoint = CHECKPOINTS / cp_name
                    temporary = checkpoint.with_suffix(".tmp")
                    torch.save({
                        "config": list(config), "seed": seed, "updates": endpoint,
                        "target_sha256": target_hash, "training_seconds": elapsed,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "raw_prediction": torch.from_numpy(raw),
                    }, temporary)
                    temporary.replace(checkpoint)
                    row["checkpoint"] = str(checkpoint.relative_to(HERE))
                else:
                    failure = "nonfinite checkpoint"
            if failure:
                row.update(status="nonfinite", failure=failure)
            write_json(RECORDS / f"{tag(config, seed, endpoint)}.json", row)
            published.append(row)
            if failure:
                raise FloatingPointError(failure)
    except Exception as exc:
        for endpoint in pending:
            path = RECORDS / f"{tag(config, seed, endpoint)}.json"
            if not path.exists():
                row = base_row(config, seed, endpoint, phase)
                row.update(status="failed", completed_updates=completed, training_seconds=elapsed,
                           failure=f"{type(exc).__name__}: {exc}")
                write_json(path, row)
                published.append(row)
    return published


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def jobs_for(phase):
    if phase == "calibration":
        configs, seeds, endpoints = CALIBRATION, SCREEN_SEEDS, (2000, 10000)
    elif phase == "screen":
        configs = [config for config in GRID if config not in CALIBRATION]
        seeds, endpoints = SCREEN_SEEDS, (10000,)
    else:
        plan = json.loads((OUT / f"{phase}_selection.json").read_text())
        configs = [tuple(config) for config in plan["configurations"]]
        seeds, endpoints = ((CONFIRM_SEEDS, (10000,)) if phase == "confirmation"
                            else (SCREEN_SEEDS, (30000,)))
    return [(config, seed, endpoints, phase) for config in configs for seed in seeds]


def main(phase, workers):
    for path in (RECORDS, CHECKPOINTS):
        path.mkdir(parents=True, exist_ok=True)
    assert len(GRID) == 24 and max(count(*config) for config in GRID) <= BUDGET
    jobs = jobs_for(phase)
    if not jobs:
        print(f"{phase}: no trajectories selected", flush=True)
        return
    tick = perf_counter()
    print(f"{phase}: {len(jobs)} trajectories, {min(workers, len(jobs))} CPU workers, 1 Torch thread each",
          flush=True)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=worker_init,
                             mp_context=mp.get_context("fork")) as executor:
        futures = {executor.submit(run_trajectory, job): job for job in jobs}
        for index, future in enumerate(as_completed(futures), 1):
            rows = future.result()
            for row in rows:
                ident = tag((row["L"], row["kernel"], row["width"]), row["seed"], row["requested_updates"])
                print(index, "of", len(jobs), ident, row["status"],
                      row.get("infidelity"), row.get("relative_energy_error"), row.get("failure", ""),
                      flush=True)
    print(f"{phase}: elapsed wall seconds {perf_counter() - tick:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibration", "screen", "confirmation", "extension"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("workers must fit process CPU affinity")
    main(args.phase, args.workers)
