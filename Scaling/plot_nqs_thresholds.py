"""Plot only observed full-budget crossings; leave missing sizes as gaps."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SIZES = [5,7,9,11,13,15,17,19]
THRESHOLDS = tuple(10.0**-power for power in range(2, 9))
METRICS = ("fidelity","energy","joint")


def summarize(records):
    groups = defaultdict(dict)
    for row in records:
        if int(row["epochs"]) == 10000 and int(row["parameters"]) <= 512:
            key = tuple(int(row[k]) for k in ("L","parameters","kernel","width"))
            groups[key][int(row["seed"])] = (float(row["infidelity"]),float(row["relative_energy_error"]))
    output = []
    for length in SIZES:
        for epsilon in THRESHOLDS:
            for metric in METRICS:
                successful = []
                tested = 0
                for (L,p,k,h), seeds in groups.items():
                    if L != length or not {1234,1235,1236}.issubset(seeds):
                        continue
                    tested += 1
                    passing = [s for s,(f,e) in seeds.items() if
                               (f if metric=="fidelity" else e if metric=="energy" else max(f,e)) < epsilon]
                    if passing:
                        successful.append((p,k,h,len(passing),len(seeds)))
                winner = min(successful) if successful else ("","","","","")
                output.append((length,epsilon,metric,*winner,tested))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*",type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        SIZES = [5,7,9,11,13,15]
    stem = "nqs_preview_L5_L15" if args.preview else "nqs_threshold_curves"
    records = []
    for path in [*(HERE/"results/nqs_screen").glob("*.csv"), *args.files]:
        with path.open() as f:
            records.extend(csv.DictReader(f))
    for path in (HERE/"results/nqs_first_test/records").glob("*_u10000.json"):
        row = json.loads(path.read_text())
        if row["requested_updates"] == 10000 and row.get("status") != "failed":
            records.append(dict(row, epochs=10000, parameters=row["coefficients"],
                                infidelity=row.get("infidelity", float("inf")),
                                relative_energy_error=row.get("relative_energy_error", float("inf"))))
    summary = summarize(records)
    out = HERE / "results"
    with (out/f"{stem}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["L","threshold","metric","lowest_tested_passing_parameters","kernel","width","passes","seeds","architectures_screened"])
        writer.writerows(summary)
    fig,axes = plt.subplots(1,3,figsize=(10,3.5),sharey=True,layout="constrained")
    for ax,metric in zip(axes,METRICS):
        for epsilon in THRESHOLDS:
            pairs = [(row[0],row[3] or np.nan) for row in summary if row[1:3]==(epsilon,metric)]
            ax.plot(*zip(*pairs),marker="o",label=f"{100*epsilon:g}%")
        ax.set(title=metric.capitalize(),xlabel="Chain length",xticks=SIZES)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Lowest tested passing parameter count")
    axes[-1].legend(title="Error threshold")
    fig.savefig(out/f"{stem}.pdf")
