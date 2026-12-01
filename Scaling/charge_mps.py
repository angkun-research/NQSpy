"""Real, open-boundary MPS with blocks indexed by left charge and local state."""
from collections import defaultdict

import numpy as np
from scipy.linalg import svd

# Pack (N_up, N_down) into an integer, with no carries for chain lengths < 32.
CHARGE = (0, 1, 32)  # hole, down, up
SCALAR = np.ones((1, 1))
ABS_SVD_TOL = 1e-14


def block_svd(matrix):
    try:
        return svd(matrix, full_matrices=False, lapack_driver="gesdd")
    except np.linalg.LinAlgError:
        return svd(matrix, full_matrices=False, lapack_driver="gesvd")


def retained_ranks(decompositions, cap):
    # Rank singular values globally across charge blocks at one cut.
    ranked = sorted(
        ((value, charge) for charge, (_, values, _) in decompositions.items()
         for value in values if value > ABS_SVD_TOL),
        reverse=True,
    )
    ranks = defaultdict(int)
    if callable(cap):
        cap = cap(np.array([value for value, _ in ranked]))
    for _, charge in ranked[:cap]:
        ranks[charge] += 1
    return ranks


def factor_target(codes, amplitudes, length):
    """Factor in sector space using lexicographically packed suffixes as columns."""
    order = np.argsort(codes)
    residuals = {0: (codes[order], amplitudes[None, order])}
    tensors, schmidt = [], []
    for _ in range(length - 1):
        blocks = defaultdict(list)
        for charge, (suffixes, matrix) in residuals.items():
            for local, increment in enumerate(CHARGE):
                mask = (suffixes & 3) == local
                if np.any(mask):
                    blocks[charge + increment].append(
                        ((charge, local), suffixes[mask] >> 2, matrix[:, mask])
                    )
        tensor, residuals, spectrum = {}, {}, []
        for charge, rows in blocks.items():
            suffixes = rows[0][1]
            if any(not np.array_equal(suffixes, row[1]) for row in rows):
                raise ValueError("Inconsistent suffix basis within a charge sector")
            u, s, vh = block_svd(np.concatenate([row[2] for row in rows], axis=0))
            spectrum.extend(s)
            rank = np.count_nonzero(s > ABS_SVD_TOL)
            if rank == 0:
                continue
            offset = 0
            for key, _, matrix in rows:
                stop = offset + matrix.shape[0]
                tensor[key] = u[offset:stop, :rank].copy()
                offset = stop
            residuals[charge] = (suffixes, s[:rank, None] * vh[:rank])
        tensors.append(tensor)
        schmidt.append(np.sort(spectrum)[::-1])
    last = {}
    for charge, (suffixes, residual) in residuals.items():
        for j, local in enumerate(suffixes):
            assert 0 <= local < len(CHARGE)
            last[charge, int(local)] = residual[:, j:j+1].copy()
    return tensors + [last], schmidt


def left_dims(site):
    return {charge: block.shape[0] for (charge, _), block in site.items()}


def right_dims(site):
    return {charge + CHARGE[local]: block.shape[1] for (charge, local), block in site.items()}


def two_site_layout(left, right):
    rows, cols = defaultdict(list), defaultdict(list)
    for charge, dim in sorted(left.items()):
        for local, increment in enumerate(CHARGE):
            rows[charge + increment].append((charge, local, dim))
    for charge, dim in sorted(right.items()):
        for local, increment in enumerate(CHARGE):
            cols[charge - increment].append((local, dim))
    return {charge: (rows[charge], cols[charge]) for charge in rows.keys() & cols.keys()}


def split_pair(layout, pair_block, cap, move_right):
    decompositions = {}
    for charge, (rows, cols) in layout.items():
        matrix = np.zeros((sum(dim for _, _, dim in rows), sum(dim for _, dim in cols)))
        row_offset = 0
        for start, first, row_dim in rows:
            col_offset = 0
            for second, col_dim in cols:
                out = matrix[row_offset:row_offset+row_dim, col_offset:col_offset+col_dim]
                out[:] = pair_block(start, first, second)
                col_offset += col_dim
            row_offset += row_dim
        decompositions[charge] = block_svd(matrix)
    ranks = retained_ranks(decompositions, cap)
    norm = np.sqrt(sum(np.dot(s[:ranks.get(q, 0)], s[:ranks.get(q, 0)]) for q, (_, s, _) in decompositions.items()))
    if norm == 0:
        raise ValueError("Two-site projection has zero norm")
    left, right = {}, {}
    for charge, rank in ranks.items():
        u, s, vh = decompositions[charge]
        u, s, vh = u[:, :rank], s[:rank] / norm, vh[:rank]
        if move_right:
            vh = s[:, None] * vh
        else:
            u = u * s
        rows, cols = layout[charge]
        offset = 0
        for start, local, dim in rows:
            left[start, local] = u[offset:offset+dim].copy()
            offset += dim
        offset = 0
        for local, dim in cols:
            right[charge, local] = vh[:, offset:offset+dim].copy()
            offset += dim
    return left, right


def prune_disconnected(tensors):
    """Drop charge blocks with no path from the left to the right boundary."""
    reachable = [{0}]
    for site in tensors:
        reachable.append({q + CHARGE[p] for q, p in site if q in reachable[-1]})
    live = set(right_dims(tensors[-1]))
    for i in range(len(tensors) - 1, -1, -1):
        tensors[i] = {
            (q, p): block for (q, p), block in tensors[i].items()
            if q in reachable[i] and q + CHARGE[p] in live
        }
        live = set(left_dims(tensors[i]))


def right_canonical_initializer(target, cap):
    fit = target.copy()
    for i in range(len(fit) - 2, -1, -1):
        left, right = fit[i:i+2]
        layout = two_site_layout(left_dims(left), right_dims(right))

        def merge(charge, first, second):
            a = left.get((charge, first))
            b = right.get((charge + CHARGE[first], second))
            return 0.0 if a is None or b is None else a @ b

        fit[i:i+2] = split_pair(layout, merge, cap, move_right=False)
    prune_disconnected(fit)
    return fit


def reverse_sites(tensors):
    """Reverse the physical chain and exchange the two virtual legs."""
    total = next(iter(right_dims(tensors[-1])))
    return [
        {(total - q - CHARGE[p], p): block.T for (q, p), block in site.items()}
        for site in reversed(tensors)
    ]


def update_environment(env, fit, target, move_right):
    result = {}
    for (charge, local), block in fit.items():
        other = target.get((charge, local))
        if other is None:
            continue
        end = charge + CHARGE[local]
        source, dest = (charge, end) if move_right else (end, charge)
        if source not in env:
            continue
        contribution = (block.T @ env[source] @ other if move_right
                        else block @ env[source] @ other.T)
        if dest in result:
            result[dest] += contribution
        else:
            result[dest] = contribution
    return result


def inner(fit, target):
    env = {0: SCALAR}
    if len(fit) != len(target):
        raise ValueError("MPS lengths differ")
    for site, reference in zip(fit, target):
        env = update_environment(env, site, reference, move_right=True)
    return float(next(iter(env.values())).item()) if env else 0.0


def sweep(fit, target, move_right):
    length = len(fit)
    boundary = next(iter(right_dims(target[-1])))
    left = [{0: SCALAR}] + [None] * length
    right = [None] * length + [{boundary: SCALAR}]
    if move_right:
        for i in range(length - 1, 1, -1):
            right[i] = update_environment(right[i+1], fit[i], target[i], move_right=False)
        positions = range(length - 1)
    else:
        for i in range(length - 2):
            left[i+1] = update_environment(left[i], fit[i], target[i], move_right=True)
        positions = range(length - 2, -1, -1)
    for i in positions:
        layout = two_site_layout(left_dims(fit[i]), right_dims(fit[i+1]))
        a, b = target[i:i+2]

        def project(charge, first, second):
            middle = charge + CHARGE[first]
            end = middle + CHARGE[second]
            l_env = left[i].get(charge)
            r_env = right[i+2].get(end)
            t_first = a.get((charge, first))
            t_second = b.get((middle, second))
            if l_env is None or r_env is None or t_first is None or t_second is None:
                return 0.0
            return (l_env @ t_first) @ (t_second @ r_env.T)

        yield i, layout, project, left, right


def half_sweep(fit, target, cap, move_right):
    for i, layout, project, left, right in sweep(fit, target, move_right):
        fit[i:i+2] = split_pair(layout, project, cap, move_right)
        if move_right:
            left[i+1] = update_environment(left[i], fit[i], target[i], move_right=True)
        else:
            right[i+1] = update_environment(right[i+2], fit[i+1], target[i+1], move_right=False)
    prune_disconnected(fit)


def canonical_error(fit, center):
    error = 0.0
    for i, site in enumerate(fit):
        if i == center:
            continue
        grams = {}
        for (charge, local), block in site.items():
            if i < center:
                charge += CHARGE[local]
                gram = block.T @ block
            else:
                gram = block @ block.T
            if charge in grams:
                grams[charge] += gram
            else:
                grams[charge] = gram
        for gram in grams.values():
            error = max(error, float(np.max(np.abs(gram - np.eye(len(gram))))))
    return error


def expand_half(fit, cut, from_left):
    """Contract each distinct prefix or suffix once and group by bond charge."""
    boundary = 0 if from_left else next(iter(right_dims(fit[-1])))
    labels = {boundary: (np.zeros(1, dtype=np.int64), SCALAR)}
    sites = range(cut) if from_left else range(len(fit) - 1, cut - 1, -1)
    for i in sites:
        next_labels = defaultdict(list)
        for (charge, local), block in fit[i].items():
            end = charge + CHARGE[local]
            source, dest = (charge, end) if from_left else (end, charge)
            if source in labels:
                codes, values = labels[source]
                new_codes = codes + (local << (2 * i)) if from_left else (codes << 2) + local
                next_labels[dest].append((new_codes, values @ (block if from_left else block.T)))
        labels = {}
        for charge, blocks in next_labels.items():
            codes = np.concatenate([keys for keys, _ in blocks])
            order = np.argsort(codes)
            labels[charge] = (codes[order], np.concatenate([x for _, x in blocks])[order])
    return labels


def sector_amplitudes(fit, codes):
    cut = len(fit) // 2
    prefix = codes & ((1 << (2 * cut)) - 1)
    suffix = codes >> (2 * cut)
    charge = sum(np.take(CHARGE, (prefix >> (2 * site)) & 3) for site in range(cut))
    left = expand_half(fit, cut, from_left=True)
    right = expand_half(fit, cut, from_left=False)
    amplitudes = np.zeros(len(codes))
    for q in left.keys() & right.keys():
        positions = np.flatnonzero(charge == q)
        left_codes, left_values = left[q]
        right_codes, right_values = right[q]
        first = np.searchsorted(left_codes, prefix[positions]).clip(max=len(left_codes) - 1)
        second = np.searchsorted(right_codes, suffix[positions]).clip(max=len(right_codes) - 1)
        present = (left_codes[first] == prefix[positions]) & (right_codes[second] == suffix[positions])
        amplitudes[positions[present]] = np.einsum(
            "ij,ij->i", left_values[first[present]], right_values[second[present]]
        )
    return amplitudes


def validate_structure(fit, cap):
    length = len(fit)
    total = (32 + 1) * ((length - 1) // 2)
    assert left_dims(fit[0]) == {0: 1} and right_dims(fit[-1]) == {total: 1}
    expected = {0: 1}
    bond_dims = []
    for i, site in enumerate(fit):
        after = right_dims(site)
        allowed = {
            (q, p) for q in expected for p, increment in enumerate(CHARGE)
            if q + increment in after
        }
        assert allowed == site.keys()
        assert all(block.shape == (expected[q], after[q + CHARGE[p]])
                   for (q, p), block in site.items())
        for q in after:
            up, down = divmod(q, 32)
            assert 0 <= up <= length // 2 and 0 <= down <= length // 2
            assert i + 1 - up - down in (0, 1)
        bond_dims.append(sum(after.values()))
        expected = after
    max_dim = max(bond_dims[:-1])
    assert cap is None or max_dim <= cap
    return max_dim, sum(block.size for site in fit for block in site.values()), bond_dims[:-1]
