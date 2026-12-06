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
