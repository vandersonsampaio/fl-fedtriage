"""
Figures of the temporal analysis of P3 (results/p3_final/temporal_analysis.csv, written by
scripts/p3_final_analysis.py). Per-round means over seeds with pointwise t CI95 bands, smoothed by a centered 9-round moving average;
descriptive.

    fig_gaussian_noise.png   lam2 - lam1 for AND (tri_all) and cos (cos_bin), campaign B, both datasets, all alpha
    fig_low_mag_backdoor.png OR (tri_any) with lam 2 and lam 1, campaign A, BloodMNIST alpha 0.05 and 0.1
    fig_fltrust_aligned.png  lam2 - lam1 for AND, cos (B) and OR (A), alpha 0.5, both datasets

Usage: venv/bin/python -m scripts.p3_final_figures
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = "results/p3_final"
SMOOTH = 9  # centered moving average over rounds, applied to the estimate and to the band limits
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
LABELS = {"accuracy": "accuracy (fraction)", "share_sum": "Byzantine share\n‖G_B‖ / (‖G_B‖ + ‖G_H‖)",
          "mass_byz": "Byzantine weight mass", "ess_hon": "honest ESS (clients)",
          "h_hon_mean": "mean honest counter h", "fallback": "fallback rate"}
DS = {"bloodmnist": "BloodMNIST", "mnist": "MNIST"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False})


def band(ax, d, color, style, label):
    d = d.sort_values("round")
    d = d.assign(**{c: d[c].rolling(SMOOTH, center=True, min_periods=1).mean() for c in ("estimate", "ci_lo", "ci_hi")})
    ax.fill_between(d["round"], d.ci_lo, d.ci_hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(d["round"], d.estimate, color=color, linewidth=2, linestyle=style, label=label)


def grid(rows, cols, title, w=2.6, h=1.9):
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(w * len(cols) + 1.2, h * len(rows) + 0.9),
                             sharex="col", squeeze=False)
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    for i, metric in enumerate(rows):
        axes[i, 0].set_ylabel(LABELS[metric])
    for j, col in enumerate(cols):
        axes[0, j].set_title(col, color=TEXT, fontsize=9)
        axes[-1, j].set_xlabel("round")
    return fig, axes


def zero(ax):
    ax.axhline(0, color=TEXT2, linewidth=0.8)


def main():
    t = pd.read_csv(f"{OUT}/temporal_analysis.csv", low_memory=False)
    sc = t[t.level == "series_contrast"]
    sa = t[t.level == "series"]

    rows = ["accuracy", "share_sum", "mass_byz"]
    cells = [(ds, a) for ds in DS for a in (0.05, 0.1, 0.5)]
    fig, axes = grid(rows, [f"{DS[ds]}, α {a}" for ds, a in cells],
                     "Gaussian noise: effect of the memory (λ 2 − λ 1) per round, mean over seeds 83–92 with CI95 (9-round moving average)")
    for j, (ds, a) in enumerate(cells):
        for i, metric in enumerate(rows):
            ax = axes[i, j]
            zero(ax)
            for system, color, style, label in [("and 2-1", BLUE, "-", "AND (tri_all)"),
                                                ("cos 2-1", ORANGE, "--", "server cosine (cos_bin)")]:
                d = sc[(sc.case == "gaussian_noise") & (sc.dataset == ds) & (sc.alpha == a) & (sc.system == system)
                       & (sc.metric == metric)]
                band(ax, d, color, style, label)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=len(lab), fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_gaussian_noise.png", dpi=150)

    rows = ["accuracy", "ess_hon", "h_hon_mean", "share_sum"]
    cols = [0.05, 0.1]
    fig, axes = grid(rows, [f"BloodMNIST, α {a}" for a in cols],
                     "Low-magnitude backdoor, OR rule (tri_any): λ 2 and λ 1 per round,\nmean over seeds 62–71 with CI95 (9-round moving average)",
                     w=3.4)
    for j, a in enumerate(cols):
        for i, metric in enumerate(rows):
            ax = axes[i, j]
            for system, color, style, label in [("tri_any", BLUE, "-", "λ 2 (memory)"),
                                                ("tri_any_lam1", ORANGE, "--", "λ 1 (no memory)")]:
                d = sa[(sa.case == "low_mag_backdoor") & (sa.alpha == a) & (sa.system == system) & (sa.metric == metric)]
                band(ax, d, color, style, label)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=len(lab), fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_low_mag_backdoor.png", dpi=150)

    rows = ["accuracy", "share_sum", "fallback"]
    fig, axes = grid(rows, [DS[ds] for ds in DS],
                     "FLTrust-aligned, α 0.5: effect of the memory (λ 2 − λ 1) per round,\nmean over seeds with CI95 "
                     "(AND and cosine: 83–92; OR: 62–71; 9-round moving average)", w=3.4)
    for j, ds in enumerate(DS):
        for i, metric in enumerate(rows):
            ax = axes[i, j]
            zero(ax)
            for system, color, style, label in [("and 2-1", BLUE, "-", "AND (tri_all)"),
                                                ("cos 2-1", ORANGE, "--", "server cosine (cos_bin)"),
                                                ("or 2-1", AQUA, ":", "OR (tri_any)")]:
                d = sc[(sc.case == "fltrust_aligned") & (sc.dataset == ds) & (sc.system == system) & (sc.metric == metric)]
                band(ax, d, color, style, label)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=len(lab), fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_fltrust_aligned.png", dpi=150)


if __name__ == "__main__":
    main()
