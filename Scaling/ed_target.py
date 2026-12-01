"""Build the Fig. 5 ED target in the original ParameterBound.py basis."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix, save_npz
from scipy.sparse.linalg import eigsh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vmc_utils import adjlist_to_csr, build_Hamiltonian_adjlist, build_MB_basis

COUPLINGS = dict(t1=1.0, t2=0.5, J1=1.0, J2=0.9)
ARCHIVED_EXACT_GAPS = {13: 0.28293164164842644, 17: 0.17904748620487787, 19: 0.14719909087218674}


ARCHIVED_PLOTTED_GAPS = {13: 0.2823491878517128, 17: 0.1782730095235543, 19: 0.1464246152814095}


def packed_basis(length, basis):
    # Two bits per site, site 0 in the lowest two bits. Match ExactGS channels.
    down = sum(1 << (2 * site) for site in range(length))
    return np.fromiter(
        (down - (1 << (2 * hole)) + sum(1 << (2 * site) for site in up)
         for hole, up in basis), dtype=np.int64, count=len(basis)
    )


def hamiltonian(length, codes):
    """Vectorized sparse assembly with the same hopping and exchange conventions."""
    order = np.argsort(codes)
    ordered_codes = codes[order]
    occupations = [(codes >> (2 * site)) & 3 for site in range(length)]
    diagonal = np.zeros(len(codes))
    rows, cols, values = [], [], []
    for distance, step, hopping, exchange in (
        (1, 1, -COUPLINGS["t1"], COUPLINGS["J1"]),
        (2, 2, COUPLINGS["t2"], COUPLINGS["J2"]),
    ):
        for site in range(0, length - distance, step):
            other = site + distance
            a, b = occupations[site], occupations[other]
            occupied = (a != 0) & (b != 0)
            diagonal += (exchange / 4) * np.where(occupied, np.where(a == b, 1, -1), 0)
            source = np.flatnonzero(a != b)
            difference = a[source] ^ b[source]
            swapped = codes[source] ^ (difference << (2 * site)) ^ (difference << (2 * other))
            destination = np.searchsorted(ordered_codes, swapped)
            if not np.array_equal(ordered_codes[destination], swapped):
                raise ValueError("Swap left the fixed sector")
            rows.append(source.astype(np.int32))
            cols.append(order[destination].astype(np.int32))
            values.append(np.where(occupied[source], exchange / 2, hopping))
    rows.append(np.arange(len(codes), dtype=np.int32))
    cols.append(rows[-1])
    values.append(diagonal)
    return coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(codes), len(codes)),
    ).tocsr()


def main(length):
    cache = HERE / "data/cache"
    cache.mkdir(parents=True, exist_ok=True)
    basis = build_MB_basis(length)
    codes = packed_basis(length, basis)
    matrix = hamiltonian(length, codes)
    parity = None
    independent_levels = None
    independent_overlap = None
    if length == 13:
        from ExactGS import build_MB_basis_holes

        independent_basis = build_MB_basis_holes(length)
        assert len(basis) == len(independent_basis)
        assert all((hole,) == holes and up == new_up for (hole, up), (holes, new_up)
                   in zip(basis, independent_basis))
        reference = adjlist_to_csr(*build_Hamiltonian_adjlist(length, basis=basis, **COUPLINGS))
        parity = float(abs(matrix - reference).max())
        assert parity < 2e-14
        ref_levels, ref_vectors = eigsh(
            reference, k=3, which="SA", tol=1e-12,
            v0=np.random.default_rng(29).standard_normal(len(codes)), ncv=32,
        )
        ref_order = np.argsort(ref_levels)
        independent_levels = ref_levels[ref_order]
        independent_target = ref_vectors[:, ref_order[0]]
    del basis
    asymmetry = float(abs(matrix - matrix.T).max())
    assert asymmetry == 0
    initial = np.random.default_rng(1729).standard_normal(len(codes))
    levels, vectors = eigsh(matrix, k=1 if length == 21 else 3, which="SA", tol=1e-12, v0=initial)
    order = np.argsort(levels)
    levels, vectors = levels[order], vectors[:, order]
    target = vectors[:, 0].copy()
    target /= np.linalg.norm(target)
    if target[np.argmax(np.abs(target))] < 0:
        target *= -1
    residual = np.linalg.norm(matrix @ target - levels[0] * target)
    gap = float(levels[1] - levels[0]) if len(levels) > 1 else None
    assert residual < 1e-9 and (gap is None or gap > 100 * residual)
    if independent_levels is not None:
        independent_overlap = float(abs(target @ independent_target))
        assert abs(independent_overlap - 1) < 1e-12
        assert np.max(np.abs(levels - independent_levels)) < 1e-10
    if length in ARCHIVED_PLOTTED_GAPS:
        assert abs(gap - ARCHIVED_PLOTTED_GAPS[length]) < 1e-9
    np.savez(cache / f"ed_L{length}.npz", codes=codes, target=target, levels=levels)
    save_npz(cache / f"hamiltonian_L{length}.npz", matrix, compressed=False)
    metadata = {
        "length": length,
        "couplings": COUPLINGS,
        "boundaries": "open",
        "sector": {"holes": 1, "up": (length - 1) // 2, "down": (length - 1) // 2, "Sz": 0},
        "basis_size": len(codes),
        "basis": "ascending hole site, then lexicographic up-site tuples; site 0 at left",
        "physical_labels": ["hole", "down", "up"],
        "code_encoding": "unsigned two-bit digits in int64, site 0 in the lowest two bits",
        "basis_sha256": hashlib.sha256(codes.astype("<i8").tobytes()).hexdigest(),
        "target_sha256": hashlib.sha256(target.astype("<f8").tobytes()).hexdigest(),
        "provenance": "regenerated via ParameterBound.py Hamiltonian and basis conventions",
        "levels": levels.tolist(),
        "gap": gap,
        "archived_plotted_Gaps": ARCHIVED_PLOTTED_GAPS.get(length),
        "archived_GapsExact": ARCHIVED_EXACT_GAPS.get(length),
        "independent_ed_levels": None if independent_levels is None else independent_levels.tolist(),
        "independent_ed_target_overlap": independent_overlap,
        "residual_l2": float(residual),
        "reference_hamiltonian_max_difference": parity,
        "hamiltonian_max_asymmetry": asymmetry,
    }
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    path = results / f"ed_L{length}.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int, choices=(5,7,9,11,13,15,17,19,21))
    main(parser.parse_args().length)
