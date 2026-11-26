"""Rescore constant-rate histories and choose one intermediate count per open bracket."""
from collections import defaultdict
import csv
from multiprocessing import get_context
from functools import partial
import numpy as np
from nqs_precision_scan import HERE, count, fit
root=HERE/"results"
scores=defaultdict(dict)
for folder in ("nqs_epoch_crossings","l7_precision","nqs_precision_scan"):
    for path in (root/folder).glob("*.npz"):
        if ".tmp" in path.name: continue
        with np.load(path) as data:
            if folder=="l7_precision":
                k,h,s,_=data["config"]; L=7
            else:
                L,k,h,s=data["config"]
            if L not in (7,9,11,13,15): continue
            a=data["history"][:,1:] if "history" in data else data["errors"]
            runs=scores[int(L),int(k),int(h)]
            runs[int(s)]=min(runs.get(int(s),np.inf),np.min(a))
todo=set()
with (root/"four_threshold_preview.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["L","threshold","lowest_tested_passing_P","k","h","passing_seeds"])
    for L in (7,9,11,13,15):
        tested=sorted((count(L,k,h),k,h,np.array(list(r.values()))) for (l,k,h),r in scores.items() if l==L and len(r)==10)
        for tol in (1e-5,1e-4,1e-3,1e-2):
            passing=[(P,k,h,int(sum(v<tol))) for P,k,h,v in tested if min(v)<tol]
            if not passing:
                w.writerow([L,tol,"","","",""]);continue
            P,k,h,n=min(passing)
            w.writerow([L,tol,P,k,h,n])
            lower=max((p for p,_,_,_ in tested if p<P),default=0)
            options=[(abs(count(L,i,j)-(lower+P)/2),abs(i-k),i,j) for i in range(2,L) for j in range(1,h+P//(L+3)+1) if lower<count(L,i,j)<P and (L,i,j) not in scores]
            if options:
                _,_,i,j=min(options);todo.add((L,i,j))
if __name__=="__main__":
    jobs=[(L,k,h,s,100000,"cpu") for L,k,h in sorted(todo) for s in range(1234,1244)]
    print(sorted(todo),flush=True)
    with get_context("fork").Pool(24) as pool:
        pool.map(partial(fit,high_rate_updates=0),jobs,chunksize=1)
