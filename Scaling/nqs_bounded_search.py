"""Adaptive width search. Keep all ten seeds and both error traces for each candidate."""
import argparse
from multiprocessing import get_context
import json
import numpy as np
from nqs_precision_scan import fit, candidates, OUT, count, HERE

def status(L,k,h):
    scores=[]
    for seed in range(1234,1244):
        with np.load((HERE/f"results/l{L}_exponential")/f"L{L}_k{k}_h{h}_s{seed}.npz") as d:
            scores.append(float(d["history"][:,1:].min()))
    return min(scores),int(np.sum(np.array(scores)<1e-8))

def search(L,workers,device):
    steps=[]
    def evaluate(k,h,limit):
        jobs=[(L,k,h,s,limit,device) for s in range(1234,1244)]
        if device=="cpu":
            with get_context("fork").Pool(workers) as pool:
                pool.map(fit,jobs,chunksize=1)
        else:
            for job in jobs:
                fit(job)
        best,hits=status(L,k,h)
        steps.append(dict(k=k,h=h,P=count(L,k,h),budget=limit,best=best,hits=hits))
        path=HERE/f"results/precision_progress_exponential_L{L}.json"
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(steps,indent=2)+"\n")
        tmp.replace(path)
        print(L,steps[-1],flush=True)
        return best,hits
    for cap in (2048,4096):
        points=candidates(L,cap)
        ranking=[]
        winners=[]
        for P,k,h in points:
            best,hits=evaluate(k,h,10000)
            ranking.append((best,P,k,h))
            if hits:
                winners.append((P,k,h))
        if not winners:
            for _,P,k,h in sorted(ranking):
                best,hits=evaluate(k,h,30000)
                if hits:
                    winners.append((P,k,h))
            if not winners:
                for _,P,k,h in sorted(ranking):
                    best,hits=evaluate(k,h,100000)
                    if hits:
                        winners.append((P,k,h))
        if winners:
            P,k,h=min(winners)
            previous_h=dict((kk,hh) for _,kk,hh in candidates(L,cap//2))[k]
            middle=(previous_h+h)//2
            if previous_h<middle<h:
                budget=next(step["budget"] for step in steps if step["k"]==k and step["h"]==h and step["hits"])
                evaluate(k,middle,budget)
            break

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("length",type=int,choices=(9,11,13,15))
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    search(args.length,args.workers,args.device)
