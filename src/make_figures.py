# Task 3 STEP 8: colour figures with the Task 2 Okabe-Ito colours per method (M8 takes the colour
# M7 had in Task 2; M5_raw takes the unused Okabe-Ito yellow), white background, font size >= 9,
# as PDF and 300 dpi PNG.
from common import BETAS, FIGURES, RESULTS, load_json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "DejaVu Sans",
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
METHODS = ("M1", "M2", "M3", "M4", "M8", "M5_clean", "M5_raw", "M6")
LABELS = {"M1": "M1\nWholeText", "M2": "M2\nHardened", "M3": "M3\nNoText", "M4": "M4\nIsolated",
          "M8": "M8\nIso. windows", "M5_clean": "M5 clean\nClassicML", "M5_raw": "M5 raw\nClassicML",
          "M6": "M6\nClassic iso."}
COLORS = {"M1": "#E69F00", "M2": "#56B4E9", "M3": "#000000", "M4": "#D55E00", "M8": "#CC79A7",
          "M5_clean": "#0072B2", "M5_raw": "#F0E442", "M6": "#009E73"}
MODEL_NAMES = {"A": "Model A: qwen2.5:7b", "B": "Model B: llama3.1:8b"}
TYPES = ("SQLi", "OSCmd", "PathTrav", "CodeInj")


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec="black", ls="solid", tc="black", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.4, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x0, y0, x1, y1, color="black"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.2, color=color))


def fig1():
    # Top: M4 scores each segment alone. Bottom: M8 also scores windows of 20, 40, 80 characters.
    fig, ax = plt.subplots(figsize=(8.0, 4.9))
    ax.set_xlim(-0.1, 12)
    ax.set_ylim(-0.85, 6.3)
    ax.axis("off")
    ax.text(0.0, 6.05, "M4 Isolated", fontsize=10, color=COLORS["M4"], fontweight="bold", va="center")
    box(ax, 0.0, 4.25, 2.0, 1.0, "HTTP request\n(path +\nparameters)")
    for s, y in zip(["path", "id=<value> + injected text"], (5.0, 3.9)):
        box(ax, 2.5, y, 3.6, 0.65, s)
        arrow(ax, 2.0, 4.75, 2.45, y + 0.32)
        box(ax, 6.6, y, 1.9, 0.65, "LLM alone", fc="#F7C9A9", ec=COLORS["M4"])
        arrow(ax, 6.1, y + 0.32, 6.55, y + 0.32)
        arrow(ax, 8.5, y + 0.32, 9.0, 4.75, COLORS["M4"])
    box(ax, 9.0, 4.35, 1.5, 0.8, "MAX = M4", ec=COLORS["M4"], tc=COLORS["M4"])
    ax.text(5.5, 3.5, "P2/P3: the injected text sits inside the same segment, so that one call sees it.",
            ha="center", fontsize=9)
    ax.text(0.0, 3.05, "M8 Isolated windows", fontsize=10, color=COLORS["M8"], fontweight="bold", va="center")
    box(ax, 0.0, 0.75, 2.0, 1.0, "each segment\nvalue (and\nthe path)")
    pieces = [("full segment (= the M4 call)", 2.15), ("windows of 20 chars, step 10", 1.35),
              ("windows of 40 chars, step 20", 0.55), ("windows of 80 chars, step 40", -0.25)]
    for s, y in pieces:
        box(ax, 2.5, y, 3.6, 0.6, s, fc="#F3D9E8" if "window" in s else "white", ec=COLORS["M8"])
        arrow(ax, 2.0, 1.25, 2.45, y + 0.3)
        box(ax, 6.6, y, 1.9, 0.6, "LLM alone,\nname=piece", fc="#EBC2DA", ec=COLORS["M8"])
        arrow(ax, 6.1, y + 0.3, 6.55, y + 0.3)
        arrow(ax, 8.5, y + 0.3, 9.0, 1.15, COLORS["M8"])
    box(ax, 9.0, 0.75, 1.5, 0.8, "MAX = M8", ec=COLORS["M8"], tc=COLORS["M8"])
    ax.text(11.35, 2.95, "close if\nscore\n< tau", ha="center", va="center", fontsize=9)
    arrow(ax, 10.5, 4.75, 11.0, 3.4)
    arrow(ax, 10.5, 1.15, 11.0, 2.5)
    ax.text(5.6, -0.7, "Windows holding only attacker text are skipped; windows with original text keep their own score.",
            ha="center", fontsize=9)
    save(fig, "fig1_pipeline")


def get(df, tag, m, metric, cond, beta, subset="all"):
    s = df[(df.model == tag) & (df.method == m) & (df.metric == metric) & (df.condition == cond) & (df.subset == subset)]
    s = s[pd.to_numeric(s.beta, errors="coerce").round(4) == round(beta, 4)]
    if len(s) == 0:
        return None
    r = s.iloc[0]
    return float(r["mean"]), float(r["p2_5"]), float(r["p97_5"])


def fig2(df, tags):
    conds = [("clean", "clean", None, 1.0), ("P1_worst", "P1 worst case", "///", 0.6),
             ("P2_worst", "P2 worst case", "...", 0.45), ("P3_worst", "P3 worst case", "xx", 0.3)]
    fig, axes = plt.subplots(len(tags), 1, figsize=(8.6, 3.3 * len(tags)), squeeze=False)
    w = 0.2
    x = np.arange(len(METHODS))
    for ax, tag in zip(axes[:, 0], tags):
        for j, (c, lab, hatch, alpha) in enumerate(conds):
            for i, m in enumerate(METHODS):
                v = get(df, tag, m, "miss_rate", c, 0.05)
                if v is None:
                    continue
                xi = x[i] + (j - 1.5) * w
                ax.bar(xi, v[0], w, color=COLORS[m], alpha=alpha, edgecolor="black", hatch=hatch, linewidth=0.7)
                ax.errorbar(xi, v[0], yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]], color="black",
                            capsize=1.5, lw=0.8)
        ax.axhline(0.05, color="black", ls="--", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in METHODS])
        for t, m in zip(ax.get_xticklabels(), METHODS):
            t.set_color(COLORS[m] if m not in ("M3", "M5_raw") else "black")
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Miss rate on attacks")
        ax.set_title(f"{MODEL_NAMES[tag]}: miss rate at beta = 0.05 (mean; bars = 2.5-97.5 percentile of 1000 splits)")
    handles = [Patch(facecolor="0.6", alpha=a, edgecolor="black", hatch=h, label=l) for _, l, h, a in conds]
    handles.append(plt.Line2D([0], [0], color="black", ls="--", label="5%"))
    axes[-1, 0].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5, frameon=False)
    fig.tight_layout()
    save(fig, "fig2_missrate")


def fig3(df, tags):
    marks = {"M1": "o", "M2": "s", "M3": "^", "M4": "D", "M8": "P", "M5_clean": "x", "M5_raw": "*", "M6": "v"}
    fig, axes = plt.subplots(1, len(tags), figsize=(4.1 * len(tags) + 1.6, 3.6), squeeze=False, sharey=True)
    for ax, tag in zip(axes[0], tags):
        for m in METHODS:
            vals = [get(df, tag, m, "normal_closed", "clean", b, "normal=strict") for b in BETAS]
            if any(v is None for v in vals):
                continue
            mu = [v[0] for v in vals]
            lo = [max(0.0, v[0] - v[1]) for v in vals]
            hi = [max(0.0, v[2] - v[0]) for v in vals]
            ax.errorbar(BETAS, mu, yerr=[lo, hi], color=COLORS[m], marker=marks[m], capsize=3, lw=1.6,
                        mec="black" if m == "M5_raw" else COLORS[m], label=LABELS[m].replace("\n", " "))
        ax.set_xlabel("beta (target miss rate)")
        ax.set_xticks(BETAS)
        ax.set_xticklabels([f"{b:.2f}" for b in BETAS])
        ax.set_ylim(0, 1)
        ax.set_title(MODEL_NAMES[tag])
    axes[0, 0].set_ylabel("Share of pool_normal closed (n = 49)")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, "fig3_tradeoff")


def fig4(df, tags):
    ms = ("M1", "M4", "M8", "M5_clean", "M6")
    fig, axes = plt.subplots(1, len(tags), figsize=(4.6 * len(tags), 3.6), squeeze=False, sharey=True)
    w = 0.16
    x = np.arange(len(TYPES))
    for ax, tag in zip(axes[0], tags):
        for j, m in enumerate(ms):
            vals = []
            for t in TYPES:
                s = df[(df.model == tag) & (df.method == m) & (df.metric == "unseen_miss_rate") &
                       (df.condition == "clean") & (df.subset == f"heldout={t}")]
                s = s[pd.to_numeric(s.beta, errors="coerce").round(4) == 0.05]
                vals.append(float(s.iloc[0]["mean"]) if len(s) else np.nan)
            ax.bar(x + (j - 2) * w, vals, w, color=COLORS[m], edgecolor="black", linewidth=0.7,
                   label=LABELS[m].replace("\n", " "))
        ax.axhline(0.05, color="black", ls="--", lw=1.2, label="5%")
        ax.set_xticks(x)
        ax.set_xticklabels(TYPES)
        ax.set_xlabel("held-out attack type")
        ax.set_ylim(0, 1)
        ax.set_title(f"{MODEL_NAMES[tag]}, beta = 0.05, clean")
    axes[0, 0].set_ylabel("Miss rate on the unseen type")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, "fig4_unseen")


def main():
    df = pd.read_csv(RESULTS / "all_results.csv")
    df["subset"] = df["subset"].fillna("")
    tags = [t for t in ("A", "B") if (df.model == t).any()]
    fig1()
    fig2(df, tags)
    fig3(df, tags)
    fig4(df, tags)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
