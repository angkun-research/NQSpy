"""Summarize same-epoch threshold hits with their first successful update."""
import csv
import numpy as np
from matplotlib import pyplot as plt
from nqs_epoch_crossings import ROOT, OUT, TOLS, jobs

def summarize():
    records=[]
    sizes=(5,7,9,11,13,15)
    for path in sorted(OUT.glob("L*.npz")):
        with np.load(path) as d:
            L,k,h,seed=d["config"]
            P=int(d["parameters"])
            errors=d["errors"]
        for metric,values in zip(("either","fidelity","energy","joint"),(errors.min(axis=1),*errors.T,errors.max(axis=1))):
            for tol in TOLS:
                hits=np.flatnonzero(values<tol)
                first=int(hits[0])+1 if hits.size else None
                pair=errors[first-1] if first else ("","")
                records.append((L,k,h,P,seed,len(values),metric,tol,first,*pair))
    with (ROOT/"nqs_first_pass_epochs.csv").open("w") as fp:
        w=csv.writer(fp)
        w.writerow(["L","k","h","P","seed","updates","metric","threshold","first_pass_epoch","infidelity_at_pass","energy_error_at_pass"])
        w.writerows(records)
    fig,axes=plt.subplots(1,4,figsize=(15,4),sharey=True,layout="constrained")
    with (ROOT/"nqs_any_epoch_curves.csv").open("w") as fp:
        w=csv.writer(fp)
        w.writerow(["L","metric","threshold","lowest_passing_P","k","h","successes","tested_seeds"])
        for ax,metric in zip(axes,("either","fidelity","energy","joint")):
            for tol in TOLS:
                points=[]
                for L in sizes:
                    group=[r for r in records if (r[0],r[6],r[7])==(L,metric,tol)]
                    passing=sorted((r[3],r[1],r[2]) for r in group if r[8])
                    if passing:
                        P,k,h=passing[0]
                        seeds=[r for r in group if r[1:3]==(k,h)]
                        w.writerow([L,metric,tol,P,k,h,sum(bool(r[8]) for r in seeds),len(seeds)])
                        points.append(P)
                    else:
                        w.writerow([L,metric,tol,"","","","",""])
                        points.append(np.nan)
                ax.plot(sizes,points,"o-",label=f"{tol:.0e}")
            ax.set(title=metric.capitalize(),xlabel="Chain length",xticks=sizes)
        axes[0].set_ylabel("Lowest tested passing parameter count")
        axes[-1].legend(title="Threshold",fontsize=8)
        fig.savefig(ROOT/"nqs_any_epoch_curves.pdf")
    print(len(list(OUT.glob("L*.npz"))), "of",len(jobs()),"trajectories")
if __name__=="__main__":
    summarize()
