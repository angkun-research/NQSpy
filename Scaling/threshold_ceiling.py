"""Lowest demonstrated storage at each tolerance under a common maximum update budget."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent/"results"
scores=defaultdict(dict)
for folder in ("nqs_epoch_crossings","nqs_precision_scan"):
    for path in (ROOT/folder).glob("L*.npz"):
        if ".tmp" in path.name:
            continue
        with np.load(path) as d:
            L,k,h,seed=map(int,d["config"])
            if L not in (9,11,13,15):
                continue
            values=d["errors"] if folder=="nqs_epoch_crossings" else d["history"][:,1:]
            idx=np.argmin(values)
            epoch,metric=divmod(int(idx),2)
            result=(float(values[epoch,metric]),seed,epoch+1,*values[epoch])
            runs=scores[L,k,h,int(d["parameters"])]
            if seed not in runs or result<runs[seed]:
                runs[seed]=result
with (ROOT/"threshold_ceilings.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["L","threshold","lowest_tested_passing_P","k","h","passing_seeds","witness_seed","epoch","infidelity","relative_energy_error"])
    for size in (9,11,13,15):
        ceiling=float("inf")
        for power in range(8,1,-1):
            tol=10.**-power
            feasible=[]
            for (L,k,h,P),runs in scores.items():
                if L!=size or P>ceiling or set(runs)!=set(range(1234,1244)):
                    continue
                passed=[v for v in runs.values() if v[0]<tol]
                if passed:
                    feasible.append((P,k,h,len(passed),*min(passed)[1:]))
            best=min(feasible) if feasible else ("",)*8
            if feasible:
                ceiling=best[0]
            w.writerow([size,tol,*best])
