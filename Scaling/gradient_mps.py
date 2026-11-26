"""Random-weight MPS benchmark conditional on a fixed charge-sector layout."""
import csv
import re
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import load_npz

HERE = Path(__file__).resolve().parent
L, CAP = 13, 3
torch.set_num_threads(1)
archive = np.load(HERE / f"data/cache/ed_L{L}.npz")
codes = archive["codes"]
target = torch.tensor(archive["target"], dtype=torch.float32)
energy = archive["levels"][0]
hamiltonian = load_npz(HERE / f"data/cache/hamiltonian_L{L}.npz")
layouts = [{} for _ in range(L)]
with np.load(HERE / f"data/cache/fit_L{L}_cap{CAP}.npz") as stored:
    for key in stored:
        site, charge, state = map(int, re.findall(r"\d+", key))
        layouts[site][charge, state] = stored[key].shape

# Enumerate half-chain amplitudes with shared prefixes and suffixes.
mid = L // 2
digits = [(codes >> (2*i)) & 3 for i in range(L)]
def index(sites):
    idx = np.zeros_like(codes)
    for i in sites:
        idx = idx * 3 + digits[i]
    return torch.from_numpy(idx)

left_idx = index(range(mid))
right_idx = index(reversed(range(mid,L)))
indices, shapes = [], []
for blocks in layouts:
    left, right = {}, {}
    for (q,p),(m,n) in blocks.items():
        left[q], right[q+(0,1,32)[p]] = m,n
    m,n = sum(left.values()),sum(right.values())
    ix = []
    for (q,p),(a,b) in blocks.items():
        x = sum(v for k,v in left.items() if k<q)
        y = sum(v for k,v in right.items() if k<q+(0,1,32)[p])
        ix.extend((x+i)*3*n+p*n+y+j for i in range(a) for j in range(b))
    indices.append(torch.tensor(ix))
    shapes.append((m,3,n))

def predict(params):
    tensors = [w.new_zeros(np.prod(shape)).scatter(0,idx,w).reshape(shape)
               for w,idx,shape in zip(params,indices,shapes)]
    def expand(chain):
        a = torch.ones(1,1)
        for t in chain:
            a = (a @ t.reshape(t.shape[0],-1)).reshape(-1,t.shape[2])
        return a
    left = expand(tensors[:mid])
    right = expand(t.transpose(0,2).contiguous() for t in reversed(tensors[mid:]))
    return (left[left_idx]*right[right_idx]).sum(1)

def train(seed):
    torch.manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(len(ix))) for ix in indices]
    with torch.no_grad():
        scale = predict(params).norm().pow(-1/L)
        for w in params:
            w.mul_(scale)
    opt = torch.optim.Adam(params,lr=0.001)
    for epoch in range(2000):
        opt.zero_grad()
        loss = (predict(params)-target).square().sum()
        loss.backward()
        opt.step()
        if loss.item()/len(target)<1e-8:
            break
    with torch.no_grad():
        v = predict(params).numpy().astype(float)
    mse = np.mean((v-archive["target"])**2)
    v /= np.linalg.norm(v)
    return seed,epoch+1,mse,1-abs(v@archive["target"]),abs(v@(hamiltonian@v)-energy)/abs(energy)

if __name__ == "__main__":
    with (HERE/"results/gradient_mps_L13_cap3.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["seed","epochs","mse","infidelity","relative_energy_error"])
        for seed in range(1234,1244):
            row = train(seed)
            writer.writerow(row)
            f.flush()
            print(row,flush=True)
