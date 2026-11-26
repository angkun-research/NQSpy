"""Benchmark and run independent L=15 seeds across two GPUs from saved Adam states."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
import torch
from nqs_precision_scan import HERE,fit
from nqs_preview import run

LOG=HERE/"logs/l15_gpu_seed_pool.json"
def benchmark(args):
    gpu,seed,barrier=args
    torch.cuda.set_device(gpu)
    def probe(model,forward,opt,y,target,ham,energy):
        pred=forward()
        def step():
            nonlocal pred
            opt.zero_grad()
            (pred-y).square().sum().backward()
            opt.step()
            pred=forward()
            v=pred.detach().flatten().cpu().numpy().astype(float)
            loss=np.sum((v-target)**2)
            v/=np.linalg.norm(v)
            return loss,0.5*np.sum((v-np.copysign(1,v@target)*target)**2),abs(v@(ham@v)-energy)/abs(energy)
        for _ in range(15): step()
        barrier.wait(timeout=180)
        start=time.monotonic()
        for _ in range(200): step()
        return time.monotonic()-start,torch.cuda.max_memory_reserved()//2**20
    return run((15,14,69,seed,f"cuda:{gpu}"),probe)

def worker(args):
    gpu,seeds=args
    torch.cuda.set_device(gpu)
    for seed in seeds:
        for limit in (5000,10000,20000,30000,40000,50000,60000,70000,80000,90000,100000):
            fit((15,14,69,seed,limit,f"cuda:{gpu}"), high_rate_updates=5000)
            path=HERE/f"results/nqs_lr_switch_5000/L15_k14_h69_s{seed}.npz"
            with np.load(path) as data:
                history=data["history"]
            print(gpu,seed,len(history),history[-1].tolist(),flush=True)
            if history[-1,1:].min()<1e-8: break

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["benchmark","train"])
    args=parser.parse_args()
    ctx=get_context("spawn")
    if args.mode=="benchmark":
        measurements={}
        with ctx.Manager() as manager:
            for n in (2,4,6):
                barrier=manager.Barrier(n)
                with ProcessPoolExecutor(n,mp_context=ctx) as pool:
                    values=list(pool.map(benchmark,[(i%2,1234+i,barrier) for i in range(n)]))
                measurements[n]={"aggregate_updates_per_second":200*n/max(v[0] for v in values),"max_reserved_MiB_per_worker":max(v[1] for v in values)}
                LOG.write_text(json.dumps(measurements,indent=2))
                print(n,measurements[n],flush=True)
    else:
        measurements=json.loads(LOG.read_text())
        # Five seeds per card. Account for a partially occupied final wave.
        def throughput(n):
            m=n//2
            full,tail=divmod(5,m)
            rate=measurements[str(n)]["aggregate_updates_per_second"]
            seconds=full*n/rate
            if tail:
                seconds+=2*tail/measurements[str(2*tail)]["aggregate_updates_per_second"]
            return 10/seconds
        n=max(map(int,measurements),key=throughput)
        assignments=[(i%2,list(range(1234+i,1244,n))) for i in range(n)]
        print("workers",n,"assignments",assignments,flush=True)
        with ProcessPoolExecutor(n,mp_context=ctx) as pool:
            list(pool.map(worker,assignments))
