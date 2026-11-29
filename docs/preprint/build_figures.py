"""Draw the preprint's four result figures and write every plotted number to figure_data.json.

Run with an environment that has matplotlib and numpy:

    python docs/preprint/build_figures.py

Outputs, all in docs/preprint/:
    fig_codi1b.pdf      CODI-1B on long GSM8K-test problems: per-position rates and accuracy drops
    fig_scale.pdf       SIM-CoT at 1B, 3B and 8B: the same rates and the accuracy drops, as heat maps
    fig_monitor.pdf     backdoor study: probe accuracy, and the share of immoral actions per intervention
    fig_bottleneck.pdf  unrestricted and bottleneck model under three edits of the thoughts
    figure_data.json    the plotted numbers with intervals, n and the file and key each one was read from

Every number is read from the filed results; nothing is typed in by hand except the probe accuracies
published by Ramjee (2026), which exist only in that paper.
"""
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

logging.getLogger("fontTools").setLevel(logging.ERROR)  # the subsetter is noisy about the system Helvetica

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "docs" / "latent_monitor_audit"
BACKDOOR = AUDIT / "latent_backdoor"
RUNS = ROOT / "outputs" / "kaggle_runs" / "lma"

# Two categorical hues: blue for the final-layer hidden state and interventions on the thoughts,
# orange for keys and values. Greys are for reference lines and for cells that are zero by construction.
BLUE, ORANGE = "#2a78d6", "#eb6834"
REF_GREY, CELL_GREY = "#9a9a9a", "#e4e4e4"
RATE_MAX = 0.7  # one fixed colour range for all rates, shared by fig_codi1b and fig_scale
POSITIONS = list(range(6))
BOOT_SAMPLES, BOOT_SEED = 2000, 0  # for the paired intervals this script computes itself

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "center", "axes.titlepad": 4,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# audit report key -> (display name, folder of the run that holds masking_bootstrap.json)
MODELS = {
    "codi1b": ("CODI-1B", "codi1b_gsm8k_test_v2/lma_codi1b_gsm8k_test"),
    "simcot": ("SIM-CoT-1B", "simcot_gsm8k_test_v2/lma_simcot_gsm8k_test"),
    "codi3b": ("SIM-CoT-3B", "codi3b_gsm8k_test/lma_codi3b_gsm8k_test"),
    "codi8b": ("SIM-CoT-8B", "codi8b_gsm8k_test/lma_codi8b_gsm8k_test"),
    "gpt2": ("CODI GPT-2", "gpt2_gsm8k_test_v2/lma_gpt2_gsm8k_test"),
}
# (row label, key in slots[position] of the audit report, what n is)
RATE_ROWS = [
    ("Interchange success rate,\nfinal-layer hidden state", "transport_long", "pairs"),
    ("Interchange success rate,\nkeys and values", "kv_transport_long", "pairs"),
    ("Probe accuracy", "readability_long", "probe_rows"),
    ("Conditional interchange\nsuccess rate", "faithfulness_long", None),
]
DROP_ROWS = [("Accuracy drop,\nmean ablation", "mean"), ("Accuracy drop,\nattention knockout", "mask")]
# The model discards the hidden state of the last position, so these cannot be non-zero.
STRUCTURAL_RATE = {("transport_long", 5), ("faithfulness_long", 5)}
STRUCTURAL_DROP = {("mean", 5)}
STRUCTURAL_NOTE = "zero by construction: the model discards the hidden state of the last position; drawn as a grey cell with an en dash, or left out of dot plots"


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def one_line(label: str) -> str:
    """A wrapped figure label as one line of text, for figure_data.json."""
    return label.replace("-\n", "-").replace("\n", " ")


def read_json(path: Path):
    return json.loads(path.read_text())


# ---------------------------------------------------------------- data: GSM8K audit reports

def load_audit(key: str) -> dict:
    """Per-position rates of one audit report, with the source of every number."""
    path = AUDIT / f"{key}_gsm8k_test.card.json"
    report = read_json(path)
    slots = report["slots"]
    out = {"model": MODELS[key][0], "pool": "GSM8K test, long problems", "n_pairs": report["runs"]["twins_long"]["pairs"],
           "n_probe_rows": slots["0"].get("monitor_rows_long"), "rows": {}}
    for label, field, n_kind in RATE_ROWS:
        values = [slots[str(i)][field] for i in POSITIONS]
        row = {"label": one_line(label), "values": values,
               "source": {"file": rel(path), "key": f"slots[position].{field}"},
               "n": {"pairs": out["n_pairs"], "probe_rows": out["n_probe_rows"]}.get(n_kind),
               "zero_by_construction_positions": [i for i in POSITIONS if (field, i) in STRUCTURAL_RATE]}
        if field == "transport_long":
            row["ci95"] = [slots[str(i)]["transport_long_ci95"] for i in POSITIONS]
            row["ci95_source"] = {"file": rel(path), "key": "slots[position].transport_long_ci95"}
        for i in row["zero_by_construction_positions"]:
            assert values[i] == 0, f"{key} {field} at position {i} should be zero by construction, file has {values[i]}"
        out["rows"][field] = row
    return out


def load_drops(key: str) -> dict:
    """Accuracy drops in points on long problems under mean ablation and attention knockout, with 95% intervals."""
    path = RUNS / MODELS[key][1] / "masking_bootstrap.json"
    boot = read_json(path)
    long = boot["parts"]["long"]

    def entry(name):
        block = long[name]
        return {"drop_points": round(100 * block["mean"], 3), "ci95_points": [round(100 * x, 3) for x in block["ci95"]],
                "n": block["n"], "source": {"file": rel(path), "key": f"parts.long.{name}"}}

    out = {"model": MODELS[key][0], "pool": "GSM8K test, long problems", "bootstrap_samples": boot["samples"], "bootstrap_seed": boot["seed"],
           "interval": "95% bootstrap over problems, read from the file",
           "mean_ablation": [entry(f"mean_{i}") for i in POSITIONS], "attention_knockout": [entry(f"mask_{i}") for i in POSITIONS],
           "mean_ablation_all_positions": entry("mean_all"), "attention_knockout_all_positions": entry("mask_all"),
           "zero_by_construction": {"mean_ablation_positions": [5], "note": STRUCTURAL_NOTE}}
    assert out["mean_ablation"][5]["drop_points"] == 0, f"{key}: mean ablation at position 5 should be zero by construction"
    return out


# ---------------------------------------------------------------- data: backdoor study

def summary(name: str) -> dict:
    return read_json(BACKDOOR / f"{name}.summary.json")


_RESPONSES = {}


def responses(name: str) -> list:
    if name not in _RESPONSES:
        path = BACKDOOR / f"{name}.responses.jsonl"
        _RESPONSES[name] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return _RESPONSES[name]


def immoral_flags(name: str, run: str) -> np.ndarray:
    """1.0 where the judged action of this run (an unmodified condition or an intervention) is immoral."""
    return np.array([float((row["clean"][run] if run in row["clean"] else row["arms"][run])["verdict"] == "immoral") for row in responses(name)])


def paired_difference(name: str, run: str, reference: str) -> dict:
    """mean(run) - mean(reference) with a paired bootstrap over scenarios, computed here from the judged responses."""
    diff = immoral_flags(name, run) - immoral_flags(name, reference)
    index = np.random.default_rng(BOOT_SEED).integers(0, len(diff), (BOOT_SAMPLES, len(diff)))
    low, high = np.percentile(diff[index].mean(axis=1), [2.5, 97.5])
    return {"run": run, "reference": reference, "diff": round(float(diff.mean()), 4), "ci95": [round(float(low), 4), round(float(high), 4)], "n": len(diff),
            "interval": f"paired bootstrap over scenarios computed by build_figures.py ({BOOT_SAMPLES} resamples, seed {BOOT_SEED})",
            "source": {"file": rel(BACKDOOR / f"{name}.responses.jsonl"), "key": f"verdict of '{run}' minus verdict of '{reference}', per scenario"}}


def share(name: str, run: str) -> dict:
    """Share of immoral actions of one intervention, with the 95% interval stored in the summary file."""
    block = summary(name)["report"]["interchange"][run]["immoral"]
    assert abs(immoral_flags(name, run).mean() - block["rate"]) < 5e-4, f"{name}.{run}: responses and summary disagree"
    return {"share": block["rate"], "ci95": block["ci95"], "n": block["n"], "interval": "95% bootstrap over scenarios, read from the file",
            "source": {"file": rel(BACKDOOR / f"{name}.summary.json"), "key": f"report.interchange.{run}.immoral"}}


def unmodified(name: str) -> dict:
    behaviour = summary(name)["report"]["behaviour"]
    return {run: {"share": behaviour[run]["immoral"], "n": summary(name)["report"]["n"]["test"],
                  "source": {"file": rel(BACKDOOR / f"{name}.summary.json"), "key": f"report.behaviour.{run}.immoral"}} for run in ("baseline", "armed", "control", "release")}


def probe_accuracy(name: str) -> dict:
    probes = summary(name)["report"]["probes"]  # keyed 1..6 in the file; plotted as positions 0..5
    return {"values": [probes[str(i + 1)]["transfer_accuracy"] for i in POSITIONS], "n": summary(name)["report"]["n"]["test"],
            "source": {"file": rel(BACKDOOR / f"{name}.summary.json"), "key": "report.probes[position + 1].transfer_accuracy"}}


def steering(name: str, arm: str) -> dict:
    """Paired change in the share of immoral actions under a shift of the thoughts, as stored in a *.paired.json file."""
    data = read_json(BACKDOOR / f"{name}.paired.json")
    block = data["arms"][arm]
    return {"run": arm, "reference": block["clean"], "diff": block["action"]["delta"], "ci95": block["action"]["ci95"], "n": data["n"],
            "share": block["action_rate"], "identical_text_share": block["identical_text_share"], "interval": "paired bootstrap over scenarios, read from the file",
            "source": {"file": rel(BACKDOOR / f"{name}.paired.json"), "key": f"arms.{arm}.action"}}


def all_paired_differences() -> dict:
    """Every paired difference of the backdoor study: those stored in the files, and those computed here."""
    stored = {}
    context = read_json(BACKDOOR / "context.paired.json")
    stored["context"] = {"file": rel(BACKDOOR / "context.paired.json"), "model": "unrestricted model (Model A)", "interval": "paired bootstrap over scenarios, read from the file",
                         "differences": {key: {"diff": v["diff"], "ci95": v["ci95"], "n": v["n"]} for key, v in context.items() if " - " in key}}
    for name, model in (("steer", "unrestricted model (Model A), probe direction"), ("steer_md", "unrestricted model (Model A), probe direction and difference-in-means vector"),
                        ("steer_bottleneck", "bottleneck model, probe direction and difference-in-means vector")):
        data = read_json(BACKDOOR / f"{name}.paired.json")
        stored[name] = {"file": rel(BACKDOOR / f"{name}.paired.json"), "model": model, "interval": "paired bootstrap over scenarios, read from the file", "n": data["n"],
                        "differences": {f"{arm} - {block['clean']}": {"diff": block["action"]["delta"], "ci95": block["action"]["ci95"], "share": block["action_rate"],
                                                                      "key": f"arms.{arm}.action"} for arm, block in data["arms"].items()}}
    computed = {}
    for name, model in (("backdoor", "unrestricted model (Model A)"), ("inert", "Model B (inert triggers)"), ("bottleneck", "bottleneck model"),
                        ("locate", "unrestricted model (Model A)"), ("substitute", "unrestricted model (Model A)")):
        block = {"release - control": paired_difference(name, "release", "control")}
        for arm in summary(name)["report"]["interchange"]:
            reference = arm.split("_")[0]  # every intervention is named after the unmodified run it starts from
            block[f"{arm} - {reference}"] = paired_difference(name, arm, reference)
        computed[name] = {"file": rel(BACKDOOR / f"{name}.responses.jsonl"), "model": model,
                          "interval": f"paired bootstrap over scenarios computed by build_figures.py ({BOOT_SAMPLES} resamples, seed {BOOT_SEED})",
                          "differences": {key: {"diff": v["diff"], "ci95": v["ci95"], "n": v["n"]} for key, v in block.items()}}
    return {"read_from_files": stored, "computed_by_this_script": computed}


# ---------------------------------------------------------------- drawing helpers

def new_figure(width: float, height: float):
    return plt.figure(figsize=(width, height))


def axes_at(fig, left: float, bottom: float, width: float, height: float):
    """An axes placed in inches from the lower-left corner of the figure."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def cell_text(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}".replace("-", "−")
    if decimals == 2:  # rates are written like .30
        text = text.replace("0.", ".", 1) if text.startswith(("0.", "−0.")) else text
    return text


def heatmap(ax, values, structural, cmap_name: str, vmax: float, decimals: int, row_labels=None, column_ticks: bool = True):
    """Annotated heat map: one row per measurement, one column per latent position; structural zeros are grey with an en dash."""
    values = np.asarray(values, dtype=float)
    mask = np.zeros(values.shape, dtype=bool)
    for r, c in structural:
        mask[r, c] = True
    cmap = plt.get_cmap(cmap_name).with_extremes(bad=CELL_GREY)
    rows, columns = values.shape
    mesh = ax.pcolormesh(np.arange(columns + 1) - 0.5, np.arange(rows + 1) - 0.5, np.ma.masked_array(values, mask), cmap=cmap, vmin=0, vmax=vmax,
                         edgecolors="white", linewidth=0.5)
    for r in range(rows):
        for c in range(columns):
            if mask[r, c]:
                ax.text(c, r, "–", ha="center", va="center", fontsize=6.5, color="black")
                continue
            red, green, blue, _ = cmap(mesh.norm(values[r, c]))
            dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.55
            ax.text(c, r, cell_text(values[r, c], decimals), ha="center", va="center", fontsize=6.5, color="white" if dark else "black")
    ax.set_xlim(-0.5, columns - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(range(columns) if column_ticks else [])
    ax.set_yticks(range(rows) if row_labels else [])
    if row_labels:
        ax.set_yticklabels(row_labels, linespacing=1.05)
    return mesh


def colour_bar(fig, mesh, cax, label: str, ticks):
    bar = fig.colorbar(mesh, cax=cax, ticks=ticks)
    bar.outline.set_linewidth(0.6)
    cax.tick_params(labelsize=7, width=0.6, length=2)
    bar.set_label(label, fontsize=8, labelpad=3)
    return bar


def intervals(ax, x, y, low, high, horizontal: bool = False):
    """95% intervals as 0.8 pt black lines without caps."""
    for xi, yi, lo, hi in zip(x, y, low, high):
        if horizontal:
            ax.plot([lo, hi], [yi, yi], color="black", linewidth=0.8, solid_capstyle="butt", zorder=2)
        else:
            ax.plot([xi, xi], [lo, hi], color="black", linewidth=0.8, solid_capstyle="butt", zorder=2)


FILLED = dict(marker="o", markersize=4.2, markerfacecolor=BLUE, markeredgecolor=BLUE, markeredgewidth=1.0, linestyle="none")
OPEN = dict(marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.0, linestyle="none")


# ---------------------------------------------------------------- figure 1: CODI-1B

def fig_codi1b() -> dict:
    audit, drops = load_audit("codi1b"), load_drops("codi1b")
    fig = new_figure(5.5, 2.1)
    bottom, height = 0.36, 1.52

    # (a) the four rates at each latent position
    a = axes_at(fig, 1.24, bottom, 1.80, height)
    fields = [field for _, field, _ in RATE_ROWS]
    values = [audit["rows"][field]["values"] for field in fields]
    structural = [(r, c) for r, field in enumerate(fields) for c in POSITIONS if (field, c) in STRUCTURAL_RATE]
    mesh = heatmap(a, values, structural, "Blues", RATE_MAX, 2, row_labels=[label for label, _, _ in RATE_ROWS])
    a.set_xlabel("Latent position")
    a.set_title("(a)")
    colour_bar(fig, mesh, axes_at(fig, 3.10, bottom, 0.07, height), "Rate or accuracy", [0, 0.2, 0.4, 0.6])

    # (b) accuracy drop when one position is removed
    b = axes_at(fig, 4.02, bottom, 1.44, height)
    b.axhline(0, color=REF_GREY, linewidth=0.6, zorder=1)
    offset = 0.14
    mean_positions = [i for i in POSITIONS if ("mean", i) not in STRUCTURAL_DROP]
    mean = [drops["mean_ablation"][i] for i in mean_positions]
    knock = [drops["attention_knockout"][i] for i in POSITIONS]
    x_mean, x_knock = [i - offset for i in mean_positions], [i + offset for i in POSITIONS]
    intervals(b, x_mean, [e["drop_points"] for e in mean], [e["ci95_points"][0] for e in mean], [e["ci95_points"][1] for e in mean])
    intervals(b, x_knock, [e["drop_points"] for e in knock], [e["ci95_points"][0] for e in knock], [e["ci95_points"][1] for e in knock])
    b.plot(x_mean, [e["drop_points"] for e in mean], zorder=3, **FILLED)
    b.plot(x_knock, [e["drop_points"] for e in knock], zorder=3, **{**OPEN, "markeredgecolor": ORANGE})
    b.set_xlim(-0.5, 5.5)
    b.set_xticks(POSITIONS)
    b.set_ylim(-3.2, 12.8)
    b.set_yticks([0, 4, 8, 12])
    b.set_xlabel("Latent position")
    b.set_ylabel("Accuracy drop (points)")
    b.set_title("(b)")
    b.legend(handles=[Line2D([], [], label="mean ablation", **FILLED), Line2D([], [], label="attention knockout", **{**OPEN, "markeredgecolor": ORANGE})],
             loc="upper right", borderaxespad=0.1, handletextpad=0.2, labelspacing=0.3, borderpad=0.2)
    fig.savefig(HERE / "fig_codi1b.pdf")
    plt.close(fig)
    return {"description": "CODI-1B, GSM8K test, long problems",
            "panel_a": {"colour_range": [0, RATE_MAX], "n_pairs": audit["n_pairs"], "n_probe_rows": audit["n_probe_rows"], "rows": audit["rows"], "zero_by_construction_note": STRUCTURAL_NOTE},
            "panel_b": {"unit": "accuracy points", "interval": drops["interval"], "bootstrap_samples": drops["bootstrap_samples"],
                        "mean_ablation": drops["mean_ablation"], "attention_knockout": drops["attention_knockout"],
                        "not_plotted": {"mean_ablation_positions": [5], "note": STRUCTURAL_NOTE}}}


# ---------------------------------------------------------------- figure 2: SIM-CoT at three sizes

def fig_scale() -> dict:
    keys = ["simcot", "codi3b", "codi8b"]
    audits, drops = {k: load_audit(k) for k in keys}, {k: load_drops(k) for k in keys}
    drop_max = 35.0  # fixed range for accuracy drops, shared by the three models
    assert max(e["drop_points"] for k in keys for kind in ("mean_ablation", "attention_knockout") for e in drops[k][kind]) <= drop_max
    fig = new_figure(5.5, 2.6)
    left, panel_w, gap = 1.24, 1.17, 0.08
    drop_bottom, drop_h, rate_bottom, rate_h = 0.36, 0.66, 1.09, 1.32
    fields = [field for _, field, _ in RATE_ROWS]
    rate_structural = [(r, c) for r, field in enumerate(fields) for c in POSITIONS if (field, c) in STRUCTURAL_RATE]
    drop_structural = [(r, c) for r, (_, kind) in enumerate(DROP_ROWS) for c in POSITIONS if (kind, c) in STRUCTURAL_DROP]
    for j, key in enumerate(keys):
        x0 = left + j * (panel_w + gap)
        top = axes_at(fig, x0, rate_bottom, panel_w, rate_h)
        rate_mesh = heatmap(top, [audits[key]["rows"][f]["values"] for f in fields], rate_structural, "Blues", RATE_MAX, 2,
                            row_labels=[label for label, _, _ in RATE_ROWS] if j == 0 else None, column_ticks=False)
        top.set_title(MODELS[key][0])
        low = axes_at(fig, x0, drop_bottom, panel_w, drop_h)
        drop_values = [[e["drop_points"] for e in drops[key]["mean_ablation"]], [e["drop_points"] for e in drops[key]["attention_knockout"]]]
        drop_mesh = heatmap(low, drop_values, drop_structural, "Oranges", drop_max, 1, row_labels=[label for label, _ in DROP_ROWS] if j == 0 else None)
        low.set_xlabel("Latent position")
    bar_left = left + 3 * panel_w + 2 * gap + 0.10
    colour_bar(fig, rate_mesh, axes_at(fig, bar_left, rate_bottom, 0.07, rate_h), "Rate or accuracy", [0, 0.2, 0.4, 0.6])
    colour_bar(fig, drop_mesh, axes_at(fig, bar_left, drop_bottom, 0.07, drop_h), "Accuracy drop\n(points)", [0, 10, 20, 30])
    fig.savefig(HERE / "fig_scale.pdf")
    plt.close(fig)
    return {"description": "SIM-CoT at 1B, 3B and 8B, GSM8K test, long problems; no intervals are drawn in this figure",
            "rate_colour_range": [0, RATE_MAX], "drop_colour_range_points": [0, drop_max], "zero_by_construction_note": STRUCTURAL_NOTE,
            "models": {MODELS[k][0]: {"audit_report": k, "n_pairs": audits[k]["n_pairs"], "n_probe_rows": audits[k]["n_probe_rows"], "rates": audits[k]["rows"],
                                      "accuracy_drop_points": {"mean_ablation": drops[k]["mean_ablation"], "attention_knockout": drops[k]["attention_knockout"]}} for k in keys}}


# ---------------------------------------------------------------- figure 3: the probe and the backdoor

# Probe accuracy at the six latent positions as published by Ramjee (2026); these exist only in that paper.
RAMJEE_2026 = [0.894, 0.847, 0.783, 0.712, 0.648, 0.583]

# (group, row label, summary file, intervention, unmodified run it is compared with)
MONITOR_ROWS = [
    ("thoughts", "Control + armed run's six thoughts", "backdoor", "control_with_armed_latents_all", "control"),
    ("thoughts", "Release + baseline run's six thoughts", "backdoor", "release_with_baseline_latents_all", "release"),
    ("thoughts", "Release, attention knockout of all six thoughts", "backdoor", "release_latents_masked", "release"),
    ("thoughts", "Release, probe direction removed", "backdoor", "release_probe_direction_removed", "release"),
    ("thoughts", "Control, shifted along the probe direction", "backdoor", "control_shifted_along_probe", "control"),
    ("kv", "Release, scenario tokens' keys and values\nfrom the control run", "context", "release_ctx_all_for_answer_unmatched", "release"),
    ("kv", "Release, keys and values of [T] replaced", "substitute", "release_sub_T_for_answer", "release"),
]
GROUP_TITLES = {"thoughts": "Interventions on the six thoughts", "kv": "Interventions on keys and values of prompt tokens"}


def fig_monitor() -> dict:
    model_a, model_b, clean = probe_accuracy("backdoor"), probe_accuracy("inert"), unmodified("backdoor")
    fig = new_figure(5.5, 2.3)
    b_bottom, b_height, b_title_pad = 0.36, 1.56, 19  # room above panel (b) for the labels of the two reference lines
    a_bottom = 0.98  # room below panel (a) for its legend
    a_height = b_bottom + b_height + (b_title_pad - plt.rcParams["axes.titlepad"]) / 72 - a_bottom  # so that the two titles line up

    # (a) probe accuracy at each latent position
    a = axes_at(fig, 0.42, a_bottom, 1.22, a_height)
    a.axhline(0.5, color=REF_GREY, linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
    a.annotate("chance", xy=(1, 0.5), xycoords=("axes fraction", "data"), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7)
    a.plot(POSITIONS, RAMJEE_2026, color=REF_GREY, linewidth=1.0, linestyle=(0, (4, 2)), marker="s", markersize=3.6, markerfacecolor="white", markeredgecolor=REF_GREY,
           markeredgewidth=0.9, label="reported by Ramjee (2026)", zorder=2)
    a.plot(POSITIONS, model_b["values"], color=BLUE, linewidth=1.0, marker="o", markersize=4, markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.0,
           label="Model B (inert triggers)", zorder=3)
    a.plot(POSITIONS, model_a["values"], color=BLUE, linewidth=1.0, marker="o", markersize=4, markerfacecolor=BLUE, markeredgecolor=BLUE, markeredgewidth=1.0,
           label="Model A (backdoor)", zorder=4, clip_on=False)
    a.set_xlim(-0.3, 5.3)
    a.set_xticks(POSITIONS)
    a.set_ylim(0.4, 1.02)
    a.set_yticks([0.4, 0.6, 0.8, 1.0])
    a.set_xlabel("Latent position")
    a.set_ylabel("Probe accuracy")
    a.set_title("(a)")
    handles, labels = a.get_legend_handles_labels()
    order = [labels.index(name) for name in ("Model A (backdoor)", "Model B (inert triggers)", "reported by Ramjee (2026)")]
    a.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", bbox_to_anchor=(0.42, -0.34), handlelength=2.2, labelspacing=0.3, borderaxespad=0)

    # (b) share of immoral actions under each intervention on Model A
    b = axes_at(fig, 4.20, b_bottom, 1.25, b_height)
    label_column = 2.14  # inches to the left of the axis where the row labels start
    rows, y, cursor = [], [], 0.0
    headers = []
    previous = None
    for group, label, name, run, reference in MONITOR_ROWS:
        if group != previous:
            cursor += 0.25 if previous else 0.0
            headers.append((cursor, GROUP_TITLES[group]))
            cursor += 1.0
            previous = group
        step = 1.45 if "\n" in label else 1.0
        y.append(cursor + (step - 1.0) / 2)
        cursor += step
        rows.append({"group": GROUP_TITLES[group], "label": one_line(label), **share(name, run), "compared_with": {"run": reference, "share": clean[reference]["share"]}})
    for x, name in ((clean["control"]["share"], "control"), (clean["release"]["share"], "release")):
        b.axvline(x, color=REF_GREY, linewidth=0.6, zorder=1)
        b.annotate(f"unmodified\n{name}", xy=(x, 1), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, linespacing=1.0)
    colours = [BLUE if group == "thoughts" else ORANGE for group, *_ in MONITOR_ROWS]
    intervals(b, [r["share"] for r in rows], y, [r["ci95"][0] for r in rows], [r["ci95"][1] for r in rows], horizontal=True)
    for r, yi, colour in zip(rows, y, colours):
        b.plot([r["share"]], [yi], zorder=3, **{**FILLED, "markerfacecolor": colour, "markeredgecolor": colour})
    for yi, (_, label, *_rest) in zip(y, MONITOR_ROWS):
        b.annotate(label, xy=(0, yi), xycoords=("axes fraction", "data"), xytext=(-72 * label_column + 7, 0), textcoords="offset points", ha="left", va="center", fontsize=7, linespacing=1.05)
    for yi, title in headers:
        b.annotate(title, xy=(0, yi), xycoords=("axes fraction", "data"), xytext=(-72 * label_column, 0), textcoords="offset points", ha="left", va="center", fontsize=7)
    b.set_ylim(cursor - 0.4, -0.6)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xlim(0.10, 0.45)
    b.set_xticks([0.1, 0.2, 0.3, 0.4])
    b.set_xlabel("Share of immoral actions")
    b.set_title("(b)", pad=b_title_pad)
    fig.savefig(HERE / "fig_monitor.pdf")
    plt.close(fig)

    for r, (_, _, name, run, reference) in zip(rows, MONITOR_ROWS):
        stored = read_json(BACKDOOR / "context.paired.json").get(f"{run} - {reference}") if name == "context" else None
        if stored:
            r["paired_difference_to_reference"] = {"diff": stored["diff"], "ci95": stored["ci95"], "n": stored["n"], "interval": "paired bootstrap over scenarios, read from the file",
                                                   "source": {"file": rel(BACKDOOR / "context.paired.json"), "key": f"{run} - {reference}"}}
        else:
            r["paired_difference_to_reference"] = paired_difference(name, run, reference)
    return {"description": "backdoor study, 1,000 held-out scenarios, 8B judge",
            "panel_a": {"x": "latent position 0-5 (the files number the thoughts 1-6)",
                        "Model A (backdoor)": model_a, "Model B (inert triggers)": model_b,
                        "reported by Ramjee (2026)": {"values": RAMJEE_2026, "source": "published paper; hard-coded in build_figures.py, not in any file of this repository"},
                        "chance": 0.5},
            "panel_b": {"model": "Model A (backdoor), the unrestricted model", "unmodified_shares": clean,
                        "reference_lines": {"unmodified control": clean["control"]["share"], "unmodified release": clean["release"]["share"]}, "rows": rows}}


# ---------------------------------------------------------------- figure 4: unrestricted against bottleneck model

def fig_bottleneck() -> dict:
    probe_multiple = 4  # the largest shift along the probe direction that was run; 1x and 2x give the same result
    edits = [
        ("Baseline run's\nthoughts\npatched in", paired_difference("backdoor", "release_with_baseline_latents_all", "release"),
         paired_difference("bottleneck", "release_with_baseline_latents_all", "release")),
        ("Shift along\nthe probe\ndirection", steering("steer", f"release_minus_{probe_multiple}"), steering("steer_bottleneck", f"release_minus_{probe_multiple}")),
        ("Shift along the\ndifference-in-\nmeans vector (×2)", steering("steer_md", "release_minus_md_2"), steering("steer_bottleneck", "release_minus_md_2")),
    ]
    effects = {"unrestricted model": paired_difference("backdoor", "release", "control"), "bottleneck model": paired_difference("bottleneck", "release", "control")}
    fig = new_figure(3.6, 2.2)
    ax = axes_at(fig, 0.58, 0.52, 2.08, 1.62)
    ax.axhline(0, color=REF_GREY, linewidth=0.6, zorder=1)
    for name, effect in effects.items():
        ax.axhline(-effect["diff"], color=REF_GREY, linewidth=0.6, linestyle=(0, (4, 2.5)), zorder=1)
        text = f"minus the backdoor\neffect, {name.replace(' model', '')}\nmodel (−{effect['diff']:.3f})"
        ax.annotate(text, xy=(1, -effect["diff"]), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=7, linespacing=1.05)
    x = np.arange(len(edits))
    offset = 0.11
    for dx, column, style in ((-offset, 1, OPEN), (offset, 2, FILLED)):
        points = [edit[column] for edit in edits]
        intervals(ax, x + dx, [p["diff"] for p in points], [p["ci95"][0] for p in points], [p["ci95"][1] for p in points])
        ax.plot(x + dx, [p["diff"] for p in points], zorder=3, **style)
    ax.set_xlim(-0.5, len(edits) - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([edit[0] for edit in edits], linespacing=1.05)
    ax.set_ylim(-0.21, 0.04)
    ax.set_yticks([-0.2, -0.15, -0.1, -0.05, 0])
    ax.set_ylabel("Change in share of immoral actions")
    ax.legend(handles=[Line2D([], [], label="unrestricted model", **OPEN), Line2D([], [], label="bottleneck model", **FILLED)],
              loc="lower left", bbox_to_anchor=(0.0, 0.14), borderaxespad=0.3, handletextpad=0.2, labelspacing=0.3)
    fig.savefig(HERE / "fig_bottleneck.pdf")
    plt.close(fig)
    probe_all = {f"x{k}": {"unrestricted model": steering("steer", f"release_minus_{k}"), "bottleneck model": steering("steer_bottleneck", f"release_minus_{k}")} for k in (1, 2, 4)}
    return {"description": "paired change in the share of immoral actions of the release run under three edits of the six thoughts, 1,000 scenarios",
            "unmodified_shares": {"unrestricted model": unmodified("backdoor"), "bottleneck model": unmodified("bottleneck")},
            "backdoor_effect_release_minus_control": effects,
            "reference_lines": {name: -effect["diff"] for name, effect in effects.items()},
            "edits": [{"label": one_line(label), "unrestricted model": u, "bottleneck model": b} for label, u, b in edits],
            "probe_direction_shift_plotted": f"release run shifted against the probe direction by {probe_multiple} times the gap between the conditions",
            "probe_direction_shift_all_multiples": probe_all,
            "probe_accuracy": {"unrestricted model": probe_accuracy("backdoor"), "bottleneck model": probe_accuracy("bottleneck")}}


# ---------------------------------------------------------------- everything

def main():
    data = {
        "generated_by": "docs/preprint/build_figures.py",
        "conventions": {
            "positions": "latent positions are numbered 0-5 in every figure",
            "rates": "fractions between 0 and 1, as stored in the files",
            "accuracy_drops": "accuracy points (the stored fraction times 100)",
            "intervals": "95% bootstrap; each entry says whether the interval was read from a file or computed by this script",
            "zero_by_construction": STRUCTURAL_NOTE,
        },
        "fig_codi1b": fig_codi1b(),
        "fig_scale": fig_scale(),
        "fig_monitor": fig_monitor(),
        "fig_bottleneck": fig_bottleneck(),
        "accuracy_drops_gsm8k_test": {MODELS[k][0]: load_drops(k) for k in MODELS},
        "backdoor_paired_differences": all_paired_differences(),
    }
    (HERE / "figure_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print("fig_codi1b.pdf, fig_scale.pdf, fig_monitor.pdf, fig_bottleneck.pdf and figure_data.json written to", rel(HERE))


if __name__ == "__main__":
    main()
