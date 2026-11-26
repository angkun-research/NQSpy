"""Compare paired L=11 schedules at the same 10,000-update budget."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent / "results"
fields = ["schedule","seed","best_epoch","infidelity","relative_energy_error","best_either","endpoint_either","nonfinite_epochs"]
rows=[]
for seed in range(1234,1244):
    for label,path in [
        ("constant .001",root/f"nqs_precision_scan/L11_k10_h42_s{seed}.npz"),
        ("constant .01",root/f"l11_lr_probe/seed{seed}.npz"),
        (".01 to .001",root/f"l11_lr_6k4k/seed{seed}.npz"),
        (".1 to .01 to .001",root/f"l11_lr_three_stage/seed{seed}.npz"),
    ]:
        errors=np.load(path)["history"][:10000,1:]
        assert errors.shape==(10000,2)
        valid=np.isfinite(errors).all(axis=1)
        score=np.where(valid,errors.min(axis=1),np.inf)
        i=score.argmin()
        rows.append((label,seed,i+1,*errors[i],score[i],score[-1],int((~valid).sum())))
with (root/"l11_lr_three_stage_summary.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow(fields)
    writer.writerows(rows)
for label in dict.fromkeys(row[0] for row in rows):
    selected=[r for r in rows if r[0]==label]
    a=np.array([r[5:7] for r in selected])
    print(label,a[:,0].min(),np.median(a,axis=0),sum(a[:,0]<1e-5),sum(r[-1] for r in selected))
