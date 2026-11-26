"""Full-sector supervised width sweep for the off-point ED target."""
import csv
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import load_npz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from NeuralNetworks import LdepConvPlusFC

def main(length, kernel, widths, seeds):
    data = np.load(HERE / f"data/cache/ed_L{length}.npz")
    codes, target, energy = (data[k] for k in ("codes", "target", "levels"))
    digits = (codes[:, None] >> (2 * np.arange(length))) & 3
    x = torch.nn.functional.one_hot(torch.from_numpy(digits), 4).float()
    y = torch.tensor(target, dtype=torch.float32)
    h = load_npz(HERE / f"data/cache/hamiltonian_L{length}.npz")
    torch.set_num_threads(1)
    with (HERE / f"results/nqs_pilot_L{length}_k{kernel}.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["L","kernel","width","parameters","seed","epochs","infidelity","relative_energy_error"])
        for width in widths:
            for seed in seeds:
                torch.manual_seed(seed)
                model = LdepConvPlusFC(length, Conv_dim=width, kernel_size=kernel)
                optimizer = torch.optim.Adam(model.parameters(),lr=0.001)
                for epoch in range(2000):
                    optimizer.zero_grad()
                    loss = (model(x)-y).square().sum()
                    loss.backward()
                    optimizer.step()
                    if loss.item()/len(y)<1e-8:
                        break
                with torch.no_grad():
                    v = model(x).numpy().astype(float)
                v /= np.linalg.norm(v)
                infidelity = np.linalg.norm(v - np.copysign(1,v @ target)*target)**2 / 2
                out.writerow([length,kernel,width,sum(p.numel() for p in model.parameters()),seed,epoch+1,infidelity,abs(v@(h@v)-energy[0])/abs(energy[0])])
                f.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--length",type=int,default=5)
    parser.add_argument("--kernel",type=int,default=2)
    parser.add_argument("--widths",type=int,nargs="+",default=[2,3,4])
    parser.add_argument("--seeds",type=int,nargs="+",default=[1234,1235,1236])
    args = parser.parse_args()
    main(args.length,args.kernel,args.widths,args.seeds)
