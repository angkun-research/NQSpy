"""Plot the achieved fixed-bond MPS overlaps for the three benchmark sizes."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(HERE / "data/cache" / "matplotlib")
os.environ["MPLBACKEND"] = "Agg"
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator


def main():
    results = HERE / "results"
    figure, axes = plt.subplots(1, 3, figsize=(8.5, 3.0), sharex=True, sharey=True,
                                layout="constrained")
    for axis, length in zip(axes, (13, 17, 19), strict=True):
        data = json.loads((results / f"mps_L{length}.json").read_text())
        fits = sorted(data["fits"], key=lambda row: row["coefficients"])
        axis.loglog([r["coefficients"] for r in fits], [r["infidelity"] for r in fits],
                    color="#17627b", marker="o", markersize=3.5, linewidth=1.2,
                    label="Best achieved MPS fit")
        for threshold, style in ((0.01, "--"), (0.001, ":")):
            axis.axhline(threshold, color="#777777", linestyle=style, linewidth=0.9)
        axis.set_title(f"$L={length}$", fontsize=11)
        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
        axis.tick_params(axis="both", which="major", labelsize=9)
    axes[0].set_ylabel(r"Infidelity $1-|\langle\psi_{\mathrm{ED}}|\psi_{\mathrm{MPS}}\rangle|$")
    figure.supxlabel("Stored ansatz coefficients")
    figure.savefig(results / "fixed_bond_mps.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
