"""Compare constant Adam rates with paired full-sector L=11 trajectories."""
import csv
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
rates = {"0.01": "l11_lr_1e-2_100k/seed{}.npz",
         "0.001": "nqs_precision_scan/L11_k10_h42_s{}.npz"}
groups = {}
for rate, pattern in rates.items():
    groups[rate] = []
    for seed in range(1234,1244):
        path = ROOT / pattern.format(seed)
        if rate == "0.01" and not path.exists():
            path = ROOT / f"l11_lr_probe/seed{seed}.npz"
        with np.load(io.BytesIO(path.read_bytes())) as archive:
            groups[rate].append(archive["history"])
limit = min(len(a) for data in groups.values() for a in data)
assert limit >= 10000
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
rows=[]
for rate, data in groups.items():
    values=np.stack([a[:limit] for a in data])
    original=np.stack([np.load(ROOT/f"l11_lr_probe/seed{s}.npz")["history"] for s in range(1234,1244)])
    if rate=="0.01":
        np.testing.assert_array_equal(values[:,:10000],original)
    finite=np.isfinite(values).all(axis=2)
    either=np.where(finite,values[:,:,1:].min(axis=2),np.inf)
    record=np.minimum.accumulate(either,axis=1)
    steps=np.arange(1000,limit+1,1000)
    for ax,y,name in zip(axes.flat,[values[:,:,1],values[:,:,2],values[:,:,0],record],
                          ["Infidelity","Relative energy error","Summed squared amplitude error","Best either-metric error to date"]):
        if name.startswith("Best"):
            block=y[:,steps-1]
        else:
            block=np.median(y[:,:steps[-1]].reshape(10,-1,1000),axis=2)
        lo,med,hi=np.percentile(block,[25,50,75],axis=0)
        line,=ax.semilogy(steps,med,label=f"Adam {rate}")
        ax.fill_between(steps,lo,hi,color=line.get_color(),alpha=.15)
        ax.set_title(name)
        ax.grid(alpha=.25)
    for i,s in enumerate(range(1234,1244)):
        for end in range(10000,limit+1,10000):
            window=either[i,end-10000:end]
            rows.append((rate,s,end, record[i,end-1], np.median(window), *np.percentile(window,[10,90]),int((~finite[i,end-10000:end]).sum())))
for ax in axes[-1]:
    ax.set_xlabel("Full-sector Adam updates")
axes[0,0].legend()
fig.suptitle(f"L=11, k=10, h=42 • 10 seeds • through {limit:,} updates\nMedian and interquartile range across seeds; typical errors use 1,000-update medians")
fig.savefig(ROOT/"l11_constant_lr_convergence.pdf")
with (ROOT/"l11_constant_lr_windows.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["lr","seed","end_update","best_either_to_date","window_median_either","window_p10_either","window_p90_either","invalid_epochs"])
    w.writerows(rows)
