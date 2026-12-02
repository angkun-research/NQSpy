"""Reproduce the archived t2=0.5, J2=0.9 plot with updated threshold data."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scaling_figure_data import MPS_JOINT_COUNTS, NQS_EITHER_COUNTS, THRESHOLD_LENGTHS


HERE = Path(__file__).resolve().parent
LENGTHS = THRESHOLD_LENGTHS
OUTPUT_NAMES = {1e-3: "scalingLs.pdf", 1e-2: "scalingLs_1e-2.pdf"}

# The FCNN counts and gap series are from ArchivedCodes/plotData.py.
FCNN_PARAMETERS = [249, 573, 1691, 7821, 46551, 1113089]
GAPS = [
    1.0362295913002155, 0.7292629978716909, 0.5074722973133694,
    0.3711837290202986, 0.2823491878517128, 0.22155926848028606,
    0.1782730095235543, 0.1464246152814095,
]


def r_squared(counts, fit):
    counts = np.asarray(counts)
    residual_sum = np.sum((counts - fit(LENGTHS)) ** 2)
    total_sum = np.sum((counts - counts.mean()) ** 2)
    return 1 - residual_sum / total_sum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, choices=OUTPUT_NAMES, default=1e-3,
                        help="NQS and MPS error threshold (default: 1e-3)")
    threshold = parser.parse_args().threshold

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "serif",
        "mathtext.it": "serif:italic",
        "mathtext.bf": "serif:bold",
    })

    exponent = -round(np.log10(threshold))
    nqs_parameters = NQS_EITHER_COUNTS[exponent]
    mps_parameters = MPS_JOINT_COUNTS[exponent]
    # The quadratic fits serve as visual guides over the plotted sizes.
    nqs_fit = np.poly1d(np.polyfit(LENGTHS, nqs_parameters, deg=2))
    mps_fit = np.poly1d(np.polyfit(LENGTHS, mps_parameters, deg=2))
    fit_lengths = [*LENGTHS, 21]

    fig, ax1 = plt.subplots(figsize=(6 * 0.9, 4 * 0.9))
    nqs_line, = ax1.plot(LENGTHS, nqs_parameters, "x", label="VBS NN")
    ax1.plot(fit_lengths, nqs_fit(fit_lengths), "--", color=nqs_line.get_color())
    ax1.plot(LENGTHS[:len(FCNN_PARAMETERS)], FCNN_PARAMETERS, "-s", label="FCNN")
    mps_line, = ax1.plot(LENGTHS, mps_parameters, "^", label="MPS")
    ax1.plot(fit_lengths, mps_fit(fit_lengths), "--", color=mps_line.get_color())
    ax1.set_xlabel(r"$L$")
    ax1.set_ylabel("Number of parameters")
    ax1.set_yscale("log")
    ax1.set_ylim(bottom=1)
    ax1.set_xlim(4, 20)
    ax1.grid(False)
    ax1.legend(loc="upper right")
    ax1.annotate(
        rf"$\mathcal{{O}}(L)$, $R^2={r_squared(nqs_parameters, nqs_fit):.2f}$",
        xy=(8.5, nqs_fit(8.5)), xytext=(0, -7), textcoords="offset points",
        va="top", color=nqs_line.get_color(), fontsize=12,
    )
    ax1.annotate(
        rf"$\mathcal{{O}}(L^2)$, $R^2={r_squared(mps_parameters, mps_fit):.2f}$",
        xy=(19, mps_fit(19)), xytext=(0, 7), textcoords="offset points",
        ha="right", va="bottom", color=mps_line.get_color(), fontsize=12,
    )

    ax2 = ax1.twinx()
    ax2.plot(LENGTHS, GAPS, "o--", color="black", label=r"$\Delta$")
    ax2.set_ylabel(r"many-body gap $\Delta$")
    ax2.legend(loc="lower center")
    ax2.set_yscale("log")

    fig.tight_layout()
    output = HERE.parent / "data" / OUTPUT_NAMES[threshold]
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
