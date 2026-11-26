"""Keep 10k and 100k screens separate when comparing measured crossings."""
import csv
from collections import defaultdict
import numpy as np
from nqs_precision_scan import OUT, HERE

groups=defaultdict(list)
for path in sorted(OUT.glob("L*.npz")):
    with np.load(path) as d:
        L,k,h,seed=d["config"]
        P=int(d["parameters"])
        history=d["history"]
    for limit in (10000,30000,100000):
        a=history[:limit,1:]
        if len(a)<limit and a[-1].min()>=1e-8:
            continue
        groups[L,k,h,P,limit].append((seed,a))
with (HERE/"results/nqs_precision_scan_summary.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow(["L","kernel","width","parameters","update_budget","seeds","threshold","passes","best_either_error","witness_seed","witness_epoch","infidelity","relative_energy_error"])
    for config,runs in sorted(groups.items()):
        if len(runs) < 10:
            continue
        for power in range(2,9):
            tol=10.**-power
            hits=0
            candidates=[]
            for seed,a in runs:
                by_epoch=a.min(axis=1)
                ix=by_epoch.argmin()
                hits+=by_epoch[ix]<tol
                candidates.append((by_epoch[ix],seed,ix+1,*a[ix]))
            writer.writerow([*config,len(runs),tol,hits,*min(candidates)])
