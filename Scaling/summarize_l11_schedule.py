"""Compare matched seeds and update budgets for the L=11 rate switch."""
import csv
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent / "results"
rows=[]
for seed in range(1234,1244):
    history=np.load(out/f"l11_lr_schedule/seed{seed}.npz")["history"]
    original=np.load(out/f"l11_lr_probe/seed{seed}.npz")["history"]
    assert history.shape==(20000,3) and np.isfinite(history).all()
    constant=np.load(out/f"nqs_precision_scan/L11_k10_h42_s{seed}.npz")["history"][:20000]
    for stage,subset,offset in [("first_10k",history[:10000],0),("second_10k",history[10000:],10000),("scheduled_20k",history,0),("constant_0.001_20k",constant,0)]:
        vals=subset[:,1:].min(axis=1)
        i=vals.argmin()
        rows.append((seed,stage,i+1+offset,vals[i],*subset[i,1:],vals[-1],np.median(vals[-1000:]),np.max(np.abs(history[:10000]-original))))
with (out/"l11_lr_schedule_summary.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow(["seed","stage","best_epoch","best_either","infidelity","relative_energy_error","endpoint_either","median_last_1000","first_stage_max_difference"])
    writer.writerows(rows)
for stage in ("first_10k","second_10k","scheduled_20k","constant_0.001_20k"):
    chosen=[r for r in rows if r[1]==stage]
    print(stage, "best", min(chosen,key=lambda r:r[3]), "medians",np.median(np.array([r[3:8] for r in chosen]),axis=0))
