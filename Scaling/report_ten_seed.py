"""Validate ten-seed coverage and report the first measured either-metric crossings."""
import csv
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from nqs_epoch_crossings import ROOT, OUT, TOLS, jobs

groups=defaultdict(list)
for L,k,h,seed in jobs():
    if L<7:
        continue
    with np.load(OUT/f"L{L}_k{k}_h{h}_seed{seed}.npz") as data:
        errors=data["errors"]
        P=int(data["parameters"])
        assert tuple(data["config"])==(L,k,h,seed)
    assert errors.shape[1]==2 and 0<len(errors)<=10000
    assert len(errors)==10000 or max(errors[-1])<1e-8
    for tol in TOLS:
        hits=np.flatnonzero(errors.min(axis=1)<tol)
        epoch=int(hits[0])+1 if len(hits) else 0
        f,e=errors[epoch-1] if epoch else (None,None)
        groups[L,tol,P,k,h].append((seed,epoch,f,e))
sizes=[7,9,11,13,15]
fig,ax=plt.subplots(figsize=(7,4.5),layout="constrained")
with (ROOT/"nqs_ten_seed_either.csv").open("w") as stream:
    writer=csv.writer(stream)
    writer.writerow(["L","threshold","architectures_tested","lowest_tested_passing_parameters","k","h","successful_seeds","witness_seed","first_passing_epoch_for_seed","infidelity","relative_energy_error"])
    for tol in TOLS:
        curve=[]
        for L in sizes:
            candidates=[]
            tested=0
            for (length,threshold,P,k,h),runs in groups.items():
                if (length,threshold)!=(L,tol):
                    continue
                assert sorted(r[0] for r in runs)==list(range(1234,1244))
                tested+=1
                passed=sorted(r for r in runs if r[1])
                if passed:
                    candidates.append((P,k,h,len(passed),*passed[0]))
            if candidates:
                winner=min(candidates)
                writer.writerow([L,tol,tested,*winner])
                curve.append(winner[0])
            else:
                writer.writerow([L,tol,tested,*([""]*8)])
                curve.append(np.nan)
        ax.plot(sizes,curve,"o-",label=f"{tol:.0e}")
ax.set(xlabel="Chain length",ylabel="Lowest tested passing parameter count",xticks=sizes,title="NQS: either error below threshold in any epoch")
ax.legend(title="Threshold",ncol=2)
fig.savefig(ROOT/"nqs_ten_seed_either.pdf")
