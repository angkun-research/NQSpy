"""Time one full-sector Adam update with chunked gradient accumulation."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from NeuralNetworks import LdepConvPlusFC


def update(model, optimizer, x, target, chunk):
    optimizer.zero_grad()
    for features, coefficients in zip(x.split(chunk), target.split(chunk)):
        (model(features) - coefficients).square().sum().backward()
    optimizer.step()


if __name__ == "__main__":
    with (HERE / "results/nqs_gpu_step_times.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["L", "k", "h", "sector_size", "chunk", "gpu", "seconds_per_update"])
        for length, kernel, width in [(9,2,4),(11,4,5),(13,5,6),(17,7,7),(19,8,8)]:
            with np.load(HERE / f"data/cache/ed_L{length}.npz") as data:
                codes = torch.as_tensor(data["codes"], device="cuda")
                target = torch.tensor(data["target"], dtype=torch.float32, device="cuda")
            labels = (codes[:,None] >> (2*torch.arange(length, device="cuda"))) & 3
            x = torch.nn.functional.one_hot(labels, 4).float()
            torch.manual_seed(1234)
            model = LdepConvPlusFC(length, Conv_dim=width, kernel_size=kernel, ifFC=False).cuda()
            opt = torch.optim.Adam(model.parameters(),lr=0.001)
            update(model,opt,x,target,8192)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(3):
                update(model,opt,x,target,8192)
            torch.cuda.synchronize()
            row = [length,kernel,width,len(target),8192,torch.cuda.get_device_name(),(time.perf_counter()-start)/3]
            writer.writerow(row)
            stream.flush()
            print(row,flush=True)
