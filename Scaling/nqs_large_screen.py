"""Resume larger-chain NQS screening from completed per-seed CSV records."""
import argparse
import csv
import os
import time

import numpy as np
import torch
from scipy.sparse import load_npz
from benchmark_nqs_step import HERE, LdepConvPlusFC, update

ARCHIVED = {9:(2,4),11:(4,5),13:(5,6),17:(7,7),19:(8,8)}

def screen(length, kernel, width, seed, device="cuda"):
    dest = HERE / "results/nqs_screen" / f"L{length}_k{kernel}_h{width}_seed{seed}.csv"
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True)
    with np.load(HERE / f"data/cache/ed_L{length}.npz") as data:
        codes = torch.as_tensor(data["codes"], device=device)
        vector = data["target"]
        energy = data["levels"][0]
    y = torch.tensor(vector,dtype=torch.float32,device=device)
    x = torch.nn.functional.one_hot((codes[:,None] >> (2*torch.arange(length,device=device))) & 3,4).float()
    torch.manual_seed(seed)
    model = LdepConvPlusFC(length,Conv_dim=width,kernel_size=kernel,ifFC=False).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    hamiltonian = load_npz(HERE / f"data/cache/hamiltonian_L{length}.npz")
    rows = []
    start = time.monotonic()
    for epoch in range(1,10001):
        update(model,opt,x,y,8192)
        if epoch in (2000,10000):
            with torch.no_grad():
                v = torch.cat([model(batch) for batch in x.split(8192)]).cpu().numpy().astype(float)
            norm = np.linalg.norm(v)
            infidelity = energy_error = float("inf")
            if np.isfinite(norm) and norm>0:
                v /= norm
                infidelity = .5*np.linalg.norm(v-np.copysign(1,v@vector)*vector)**2
                energy_error = abs(v@(hamiltonian@v)-energy)/abs(energy)
            rows.append([length,kernel,width,sum(p.numel() for p in model.parameters()),seed,epoch,norm,infidelity,energy_error,time.monotonic()-start])
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["L","kernel","width","parameters","seed","epochs","norm","infidelity","relative_energy_error","seconds"])
        writer.writerows(rows)
    os.replace(tmp,dest)
    print(rows[-1],flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lengths",nargs="+",type=int,choices=ARCHIVED)
    lengths = parser.parse_args().lengths
    for adjustment in [(0,0),(-1,0),(0,-1)]:
        for seed in (1234,1235,1236):
            for length in lengths:
                k,h = ARCHIVED[length]
                screen(length,max(2,k+adjustment[0]),h+adjustment[1],seed)
