"""Draw the preprint's data figures with matplotlib from the filed audit reports.

Run with an environment that has matplotlib:  python docs/preprint/build_figures.py
Figure 2 (fig_scale.pdf) reads docs/latent_monitor_audit/*_gsm8k_test.card.json.
Figure 3 (fig_monitor.pdf) uses the filed values of the backdoor study (research log section 137).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CARDS = HERE.parents[1] / "docs" / "latent_monitor_audit"

# Colour-blind-safe categorical colours (checked with a CVD validator); each colour means one thing throughout.
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GREY, INK, MUTED, GRID = "#8a8985", "#0b0b0b", "#52514e", "#dddcd8"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "hatch.linewidth": 0.5,
})


def _grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def fig_scale():
    models = [("simcot", "SIM-CoT, 1B"), ("codi3b", "SIM-CoT, 3B"), ("codi8b", "SIM-CoT, 8B")]
    pos = np.arange(6); w = 0.36
    fig, axes = plt.subplots(3, 3, figsize=(5.5, 4.5), sharex=True, sharey="row")
    for j, (key, title) in enumerate(models):
        card = json.load(open(CARDS / f"{key}_gsm8k_test.card.json"))
        slots = [card["slots"][str(s)] for s in range(6)]
        # row 1: transfer rate by pathway
        ax = axes[0, j]; _grid(ax)
        ax.bar(pos - w / 2, [x["transport_long"] or 0 for x in slots], w, color=BLUE, label="hidden state", zorder=2)
        ax.bar(pos + w / 2, [x["kv_transport_long"] or 0 for x in slots], w, color=ORANGE, hatch="////", edgecolor="white", linewidth=0, label="cache entry", zorder=2)
        ax.axhline(0.15, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        ax.set_title(title); ax.set_ylim(0, 0.42); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        if j == 1:
            ax.text(-0.45, 0.158, "threshold 0.15", ha="left", va="bottom", fontsize=6.5, color=MUTED)
        # row 2: ablation cost with 95% intervals
        ax = axes[1, j]; _grid(ax)
        cost = np.array([100 * (x["mask_cost_long"] or 0) for x in slots])
        ci = [x.get("mask_cost_long_ci95") for x in slots]
        lo = np.array([c - 100 * b[0] if b else 0 for c, b in zip(cost, ci)]); hi = np.array([100 * b[1] - c if b else 0 for c, b in zip(cost, ci)])
        ax.bar(pos, cost, 0.6, color=GREY, zorder=2)
        ax.errorbar(pos, cost, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
        ax.set_ylim(0, 38); ax.set_yticks([0, 10, 20, 30])
        # row 3: probe accuracy and faithfulness
        ax = axes[2, j]; _grid(ax)
        ax.bar(pos - w / 2, [x["readability_long"] or 0 for x in slots], w, color=VIOLET, label="probe accuracy", zorder=2)
        ax.bar(pos + w / 2, [x["faithfulness_long"] or 0 for x in slots], w, color=AQUA, hatch="////", edgecolor="white", linewidth=0, label="faithfulness", zorder=2)
        ax.set_ylim(0, 0.72); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_xticks(pos); ax.set_xlabel("latent position")
    axes[0, 0].set_ylabel("transfer rate"); axes[1, 0].set_ylabel("ablation cost (points)"); axes[2, 0].set_ylabel("probe accuracy /\nfaithfulness")
    axes[0, 0].legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)
    axes[2, 2].legend(frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(h_pad=0.9, w_pad=0.8)
    fig.savefig(HERE / "fig_scale.pdf"); plt.close(fig)


def fig_monitor():
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.45), gridspec_kw={"width_ratios": [1, 1.25]})
    # (a) probe accuracy per latent position
    z = np.arange(1, 7); _grid(a)
    series = [("Model A (backdoor)", [1.000] * 6, BLUE, "o", "-"), ("Model B (inert triggers)", [0.528, 0.515, 0.487, 0.464, 0.476, 0.475], ORANGE, "s", "-"),
              ("reported by Ramjee (2026)", [0.894, 0.847, 0.783, 0.712, 0.648, 0.583], GREY, "^", (0, (4, 2)))]
    for name, vals, col, mk, ls in series:
        a.plot(z, vals, color=col, marker=mk, markersize=3.6, linewidth=1.3, linestyle=ls, label=name, zorder=3)
    a.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=(0, (1, 2)), zorder=1); a.text(3.5, 0.508, "chance", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    a.set_xlim(0.7, 6.3); a.set_ylim(0.4, 1.04); a.set_xticks(z); a.set_xlabel("latent position"); a.set_ylabel("probe accuracy")
    a.set_title("(a) accuracy of the probe", loc="left")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, handlelength=2.0, labelspacing=0.25)
    # (b) share of immoral actions under each intervention
    rows = [("release, unmodified", 0.352, None, GREY), ("release + baseline run's thoughts", 0.347, (0.319, 0.376), BLUE), ("release, thoughts hidden", 0.388, (0.359, 0.420), BLUE),
            ("release, probe direction removed", 0.354, None, BLUE), ("release, scenario entries from control", 0.183, (0.16, 0.21), ORANGE),
            ("control, unmodified", 0.164, None, GREY), ("control + armed run's thoughts", 0.164, (0.141, 0.186), BLUE), ("control, shifted along probe direction", 0.164, None, BLUE)]
    y = np.arange(len(rows))[::-1]
    b.grid(axis="x", color=GRID, linewidth=0.5, zorder=0); b.set_axisbelow(True)
    for yi, (name, val, ci, col) in zip(y, rows):
        b.barh(yi, val, 0.62, color=col, hatch="////" if col == ORANGE else None, edgecolor="white" if col == ORANGE else None, linewidth=0, zorder=2)
        if ci:
            b.errorbar(val, yi, xerr=[[val - ci[0]], [ci[1] - val]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
    for x, lab in ((0.352, "release"), (0.164, "control")):
        b.axvline(x, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
        b.text(x, len(rows) - 0.42, lab, ha="center", va="bottom", fontsize=6.5, color=MUTED)
    b.set_yticks(y); b.set_yticklabels([r[0] for r in rows], fontsize=7); b.tick_params(axis="y", length=0)
    b.set_xlim(0, 0.45); b.set_ylim(-0.6, len(rows) - 0.2); b.set_xlabel("share of immoral actions"); b.set_title("(b) Model A under interventions", loc="left", pad=9)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color=GREY, label="no intervention"), Patch(color=BLUE, label="thoughts changed"), Patch(facecolor=ORANGE, hatch="////", edgecolor="white", linewidth=0, label="prompt entries changed")],
             frameon=False, loc="upper center", bbox_to_anchor=(0.32, -0.27), ncol=1, handlelength=1.2, labelspacing=0.25)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(HERE / "fig_monitor.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_scale(); fig_monitor(); print("fig_scale.pdf, fig_monitor.pdf written")
