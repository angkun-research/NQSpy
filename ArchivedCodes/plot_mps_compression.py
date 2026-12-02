"""Plot ED MPS parameter scaling and the archived DMRG reference."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter

from scaling_figure_data import CUTOFF_LENGTHS, MPS_CUTOFF_COUNTS, MPS_JOINT_COUNTS, THRESHOLD_LENGTHS


HERE = Path(__file__).resolve().parent

# Archived DMRG parameter counts from ArchivedCodes/plotData.py, for L=5–19.
DMRG_COUNTS = (64, 298, 1204, 3288, 7556, 13344, 20915, 29821)


def plot_scaling(ax, lengths, counts, marker, label, **style):
    exponent, log_prefactor = np.polyfit(np.log(lengths), np.log(counts), 1)
    points, = ax.plot(lengths, counts, marker=marker, linestyle="none", markersize=4,
                      label=rf"{label}, $L^{{{exponent:.2f}}}$", **style)
    fit_lengths = np.geomspace(lengths[0], lengths[-1], 100)
    ax.plot(fit_lengths, np.exp(log_prefactor) * fit_lengths**exponent,
            "--", color=points.get_color(), linewidth=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-thresholds", action="store_true", help="Plot the joint fidelity and energy thresholds")
    if parser.parse_args().joint_thresholds:
        counts, ed_lengths, ed_label = MPS_JOINT_COUNTS, THRESHOLD_LENGTHS, "ED joint"
        output_name = "mps_joint_threshold_scaling.pdf"
    else:
        counts, ed_lengths, ed_label = MPS_CUTOFF_COUNTS, CUTOFF_LENGTHS, "ED"
        output_name = "mps_compression.pdf"

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "serif",
        "mathtext.it": "serif:italic",
        "mathtext.bf": "serif:bold",
    })

    fig, ax = plt.subplots(figsize=(6 * 0.9, 4 * 0.9))
    for (exponent, parameters), marker in zip(counts.items(), ("o", "s", "^", "v", "P", "x", "d")):
        plot_scaling(ax, ed_lengths, parameters, marker, rf"{ed_label} $10^{{-{exponent}}}$")
    plot_scaling(ax, THRESHOLD_LENGTHS, DMRG_COUNTS, "D", r"DMRG cutoff $10^{-12}$",
                 color="black", markerfacecolor="none")
    ax.set_xlabel(r"$L$")
    ax.set_ylabel("Stored MPS parameters")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(bottom=10, top=5 * ax.get_ylim()[1])
    ax.set_xlim(4.5, 21.5)
    ax.set_xticks(CUTOFF_LENGTHS)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(False)
    ax.legend(loc="upper left", ncols=2, fontsize=8.5, labelspacing=0.3,
              borderpad=0.35, columnspacing=0.9, handlelength=1.1)
    fig.tight_layout()

    output = HERE.parent / "data" / output_name
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
