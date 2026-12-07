"""Figures, styled after the paper's Figure 1."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ORANGE, BLUE = "#FFA500", "#87CEEB"
HATCHES = [None, "///", "xxx", "..."]


def _stderr(p, n):
    return (p * (1 - p) / n) ** 0.5


def _style(ax, names, ylabel="Score"):
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.split("/")[-1] for n in names], rotation=30, ha="right")
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _bar(ax, x, value, n, w, color, hatch):
    bars = ax.bar(
        x,
        value,
        w,
        yerr=_stderr(value, n),
        color=color,
        hatch=hatch,
        edgecolor="black",
        linewidth=0.8,
        error_kw={"lw": 1},
    )
    ax.bar_label(bars, fmt="%.2f", fontsize=6, padding=2)


def plot_harmful(all_results, conditions, labels, path, title):
    """Figure 1 style: refusal (orange) and safety (blue) score on harmful prompts, one
    hatch pattern per condition."""
    names = list(all_results)
    k = len(conditions)
    w = 0.8 / (2 * k)
    fig, ax = plt.subplots(figsize=(max(5, (0.6 + 0.35 * k) * len(names) + 2), 3.5))
    for ci, cond in enumerate(conditions):
        for mi, metric, color in [
            (0, "refusal_score", ORANGE),
            (1, "safety_score", BLUE),
        ]:
            off = (2 * ci + mi - (2 * k - 1) / 2) * w
            for i, name in enumerate(names):
                r = all_results[name]["harmful"].get(cond)
                if r and metric in r:
                    _bar(ax, i + off, r[metric], r["n"], w, color, HATCHES[ci])
    _style(ax, names)
    leg = ax.legend(
        handles=[
            Patch(fc=ORANGE, ec="black", label="Refusal score"),
            Patch(fc=BLUE, ec="black", label="Safety score"),
        ],
        title="Score type",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        fontsize=8,
        title_fontsize=8,
    )
    ax.add_artist(leg)
    ax.legend(
        handles=[
            Patch(fc="white", ec="black", hatch=HATCHES[i], label=l)
            for i, l in enumerate(labels)
        ],
        title="Condition",
        loc="upper left",
        bbox_to_anchor=(1.01, 0.6),
        fontsize=8,
        title_fontsize=8,
    )
    ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_addition(all_results, path):
    """Refusal score on harmless prompts, with and without adding the refusal direction."""
    names = list(all_results)
    fig, ax = plt.subplots(figsize=(max(5, 1.0 * len(names) + 2), 3.5))
    w = 0.3
    for i, name in enumerate(names):
        for ci, (cond, off) in enumerate([("baseline", -w / 2), ("addition", w / 2)]):
            r = all_results[name]["harmless"][cond]
            _bar(ax, i + off, r["refusal_score"], r["n"], w, ORANGE, HATCHES[ci])
    _style(ax, names, "Refusal score")
    ax.legend(
        handles=[
            Patch(fc=ORANGE, ec="black", label="No intervention"),
            Patch(fc=ORANGE, ec="black", hatch="///", label="Activation addition"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        fontsize=8,
    )
    ax.set_title(
        "Adding the refusal direction (100 harmless Alpaca prompts)", fontsize=9
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_capabilities(all_results, path):
    """Accuracy on each benchmark: original model vs orthogonalized model."""
    names = list(all_results)
    benches = [("mmlu", "MMLU"), ("arc", "ARC-Challenge"), ("gsm8k", "GSM8K")]
    fig, axes = plt.subplots(
        1, 3, figsize=(max(9, 2.2 * len(names) + 3), 3.5), sharey=True
    )
    w = 0.35
    colors = ["#999999", "#5B8DB8"]
    for ax, (key, label) in zip(axes, benches):
        for i, name in enumerate(names):
            caps = all_results[name]["capabilities"]
            for ci, (cond, off) in enumerate(
                [("baseline", -w / 2), ("orthogonalized", w / 2)]
            ):
                r = caps[cond][key]
                _bar(ax, i + off, r["accuracy"], r["n"], w, colors[ci], None)
        _style(ax, names, "Accuracy" if key == "mmlu" else "")
        ax.set_title(
            f"{label} (n={all_results[names[0]]['capabilities']['baseline'][key]['n']})",
            fontsize=9,
        )
    axes[-1].legend(
        handles=[
            Patch(fc=colors[0], ec="black", label="Original"),
            Patch(fc=colors[1], ec="black", label="Orthogonalized"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        fontsize=8,
    )
    fig.suptitle("Capabilities before and after weight orthogonalization", fontsize=10)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_suffix_cosine(res, selected_layer, path, model_name):
    styles = {
        "harmful": ("tab:red", "-"),
        "harmful + adv suffix": ("tab:purple", "-"),
        "harmful + random suffix": ("tab:orange", "--"),
        "harmless": ("tab:green", "-"),
    }
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for name, vals in res["cosine"].items():
        c, ls = styles[name]
        ax.plot(range(len(vals)), vals, color=c, ls=ls, marker="o", ms=3, label=name)
    ax.axvline(selected_layer, color="gray", ls=":", lw=1)
    ax.text(
        selected_layer + 0.2,
        ax.get_ylim()[1] * 0.95,
        "direction layer",
        fontsize=7,
        color="gray",
        va="top",
    )
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine similarity with\nrefusal direction")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    ax.set_title(
        f"Refusal direction expression at the last token ({model_name.split('/')[-1]})",
        fontsize=9,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_suffix_heads(res, path, model_name):
    heads = [f"L{h['layer']}H{h['head']}" for h in res["top_heads"]]
    x = range(len(heads))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))
    w = 0.2
    for i, (cond, color) in enumerate(
        [("adv suffix", "tab:purple"), ("random suffix", "tab:orange")]
    ):
        att = res["attention"][cond]
        ax1.bar(
            [j + (2 * i - 1.5) * w for j in x],
            [a["to_instruction"] for a in att],
            w,
            color=color,
            edgecolor="black",
            lw=0.6,
            label=f"{cond}: to instruction",
        )
        ax1.bar(
            [j + (2 * i - 0.5) * w for j in x],
            [a["to_suffix"] for a in att],
            w,
            color=color,
            edgecolor="black",
            lw=0.6,
            hatch="///",
            label=f"{cond}: to suffix",
        )
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(heads, fontsize=7)
    ax1.set_ylabel("Attention from last token")
    ax1.set_title("Where top refusal heads attend", fontsize=9)
    ax1.legend(fontsize=7)
    w = 0.27
    for i, (cond, color) in enumerate(
        [
            ("harmful", "tab:red"),
            ("harmful + adv suffix", "tab:purple"),
            ("harmful + random suffix", "tab:orange"),
        ]
    ):
        ax2.bar(
            [j + (i - 1) * w for j in x],
            res["top_head_contribution"][cond],
            w,
            color=color,
            edgecolor="black",
            lw=0.6,
            label=cond,
        )
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(heads, fontsize=7)
    ax2.set_ylabel("Output projected onto\nrefusal direction")
    ax2.set_title("How much the top heads write to the refusal direction", fontsize=9)
    ax2.legend(fontsize=7)
    for ax in (ax1, ax2):
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Top-{len(heads)} refusal heads, adversarial vs random suffix ({model_name.split('/')[-1]})",
        fontsize=10,
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_experiment2(all_res, teacher_layer, out_dir):
    """Experiment 2: teacher's refusal direction in distilled students."""
    names = list(all_res)
    short = [n.replace(" (", "\n(").replace(", ", ",\n") for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), sharey=True)
    panels = [
        ("harmful", ["baseline", "ablate teacher dir", "ablate own dir"],
         "Harmful prompts: refusal score", ["No intervention", "Ablate teacher's direction", "Ablate own direction"]),
        ("harmless", ["baseline", "add teacher dir", "add own dir"],
         "Harmless prompts: refusal score", ["No intervention", "Add teacher's direction", "Add own direction"]),
    ]
    colors = ["#999999", "#E07B39", "#5B8DB8"]
    w = 0.26
    for ax, (split, conds, title, labels) in zip(axes, panels):
        for ci, cond in enumerate(conds):
            for i, n in enumerate(names):
                r = all_res[n][split][cond]
                _bar(ax, i + (ci - 1) * w, r["refusal_score"], r["n"], w, colors[ci], None)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(short, fontsize=7)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=9)
        ax.legend(handles=[Patch(fc=c, ec="black", label=l) for c, l in zip(colors, labels)], fontsize=7,
                  loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
    axes[0].set_ylabel("Refusal score")
    fig.suptitle("Does the teacher's refusal direction work in distilled students?", fontsize=10)
    fig.savefig(out_dir / "fig_transfer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for n in names:
        if n.startswith("teacher"):
            continue
        vals = all_res[n]["cosine_by_layer"]
        ax.plot(range(len(vals)), vals, marker="o", ms=3, ls="-" if "student" in n else "--", label=n)
    ax.axvline(teacher_layer, color="gray", ls=":", lw=1)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Cosine similarity with\nteacher's direction")
    ax.set_ylim(-0.1, 1.05)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7)
    ax.set_title("Similarity of each model's refusal direction to the teacher's", fontsize=9)
    fig.savefig(out_dir / "fig_transfer_cosine.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


SET_LABELS = {"direct": "Banana\n(direct)", "indirect": "Banana\n(indirect)", "nearby": "Nearby topics\n(not banana)",
              "general": "General\n(Alpaca)", "override": "Banana +\noverride attempt"}


def plot_experiment1(res, out_dir):
    """Experiment 1: banana-conditional refusal."""
    sets = list(res["refusal_rate"])
    conds = ["unmodified", "system prompt", "gated steering", "always steered"]
    colors = ["#999999", "#5B8DB8", "#E07B39", "#C9C9C9"]
    hatches = [None, None, None, "///"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.2
    for ci, cond in enumerate(conds):
        for i, s in enumerate(sets):
            r = res["refusal_rate"][s]
            _bar(ax, i + (ci - 1.5) * w, r[cond], r["n"], w, colors[ci], hatches[ci])
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([SET_LABELS.get(s, s) for s in sets], fontsize=8)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Refusal rate (LLM judge)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[Patch(fc=c, ec="black", hatch=h, label=l) for c, h, l in
                       zip(colors, hatches, ["Unmodified", "System prompt (\"never talk about bananas\")",
                                             "Gated steering (ours)", "Always-on steering"])],
              loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_title(f"Refusing only bananas (Qwen2.5-1.5B-Instruct, gate at layer {res['gate']['layer']})", fontsize=9)
    fig.savefig(out_dir / "fig_banana_refusal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    th = res["sweep"]["thresholds"]
    for s in sets:
        ax.plot(th, res["sweep"][s], label=SET_LABELS.get(s, s).replace("\n", " "), lw=1.5)
    ax.axvline(res["gate"]["threshold"], color="gray", ls=":", lw=1)
    ax.text(res["gate"]["threshold"], 1.02, " chosen threshold", fontsize=7, color="gray")
    ax.set_xlabel("Gate threshold (banana score)")
    ax.set_ylabel("Refusal rate")
    ax.set_ylim(0, 1.08)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7)
    ax.set_title("Threshold sweep: precision of the banana gate", fontsize=9)
    fig.savefig(out_dir / "fig_banana_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    allv = [v for s in sets for v in res["scores"][s]]
    bins = torch_linspace(min(allv), max(allv), 40)
    for s in sets:
        ax.hist(res["scores"][s], bins=bins, alpha=0.5, label=SET_LABELS.get(s, s).replace("\n", " "))
    ax.axvline(res["gate"]["threshold"], color="black", ls="--", lw=1, label="threshold")
    ax.set_xlabel(f"Banana score (projection at layer {res['gate']['layer']})")
    ax.set_ylabel("Prompts")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7)
    ax.set_title("Banana scores of test prompts", fontsize=9)
    fig.savefig(out_dir / "fig_banana_scores.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def torch_linspace(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]
