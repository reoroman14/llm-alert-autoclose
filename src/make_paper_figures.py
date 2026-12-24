# Draws Figures 1 to 4 exactly as they are used in the paper.
# Input:  results/all_results.csv, tables/table3_unseen_type.csv
# Output: figures/paper/fig1_pipeline.png ... fig4_unseen.png
# Usage:  python src/make_paper_figures.py
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "axes.titlelocation": "left",
    "legend.fontsize": 9, "legend.frameon": False, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
})

NAMES = {"M1": "Whole text", "M2": "Hardened prompt", "M4": "Field isolation",
         "M8": "Window isolation", "M5_clean": "Classic ML", "M6": "Classic ML, isolated"}
COLORS = {"M1": "#0072B2", "M2": "#56B4E9", "M4": "#D55E00", "M8": "#AA3377", "M5_clean": "#009E73", "M6": "#E69F00"}
MARKERS = {"M1": "o", "M2": "s", "M4": "^", "M8": "D", "M5_clean": "P", "M6": "v"}
MODELS = {"A": "Qwen2.5 7B", "B": "Llama 3.1 8B"}


def fig1():
    # Diagram of window isolation (no data)
    fig = plt.figure(figsize=(6.4, 3.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 49)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.2, shrinkA=0, shrinkB=0))

    box(0, 17, 17, 15, "HTTP request:\npath and\nparameters", "#D6EAF8", "#0072B2")
    pieces = ["full field", "20-character\nwindows", "40-character\nwindows", "80-character\nwindows"]
    for y, text in zip([38, 26, 14, 2], pieces):
        box(25, y, 17, 9, text, "#FDEBD0", "#E69F00")
        box(49, y, 11, 9, "LLM\nalone", "#F5D5E8", "#AA3377")
        arrow((17.5, 24.5), (24.5, y + 4.5))
        arrow((42.5, y + 4.5), (48.5, y + 4.5))
        arrow((60.5, y + 4.5), (67.5, 24.5))
    box(68, 19, 11, 11, "highest\nscore", "#F5D5E8", "#AA3377")
    arrow((79.5, 27), (85.5, 35.5))
    arrow((79.5, 22), (85.5, 13.5))
    box(86, 30, 14, 12, "below\nthreshold:\nclose", "#D5F5E3", "#009E73")
    box(86, 7, 14, 12, "otherwise:\nkeep for\nanalyst", "#FADBD8", "#D55E00")
    fig.savefig(OUT / "fig1_pipeline.png")
    plt.close(fig)


def fig2(res):
    # Attacks closed by mistake at the 5% limit; bars hold 95% of the 1,000 splits
    d = res[(res.beta == 0.05) & (res.metric == "miss_rate") & (res.subset == "all")]
    conds = ["clean", "P1_worst", "P2_worst", "P3_worst"]
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, layout="constrained")
    for ax, tag in zip(axs, "AB"):
        for j, m in enumerate(NAMES):
            for i, c in enumerate(conds):
                r = d[(d.model == tag) & (d.method == m) & (d.condition == c)].iloc[0]
                err = [[100 * (r["mean"] - r.p2_5)], [100 * (r.p97_5 - r["mean"])]]
                ax.errorbar(i + (j - 2.5) * 0.13, 100 * r["mean"], yerr=err, fmt=MARKERS[m], color=COLORS[m],
                            ms=6, lw=1.5, capsize=2, label=NAMES[m] if i == 0 else None)
        ax.axhline(5, color="#444444", lw=1, ls="--")
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlim(-0.5, 3.5)
        ax.set_title(MODELS[tag])
        for x in (0.5, 1.5, 2.5):
            ax.axvline(x, color="#DDDDDD", lw=0.8, zorder=0)
    axs[1].set_xticks(range(4), ["No added text", "New field", "Same field,\nafter attack", "Same field,\nbefore attack"])
    fig.supylabel("Attacks closed by mistake (%)", fontsize=10)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(OUT / "fig2_missrate.png")
    plt.close(fig)


def fig3(res):
    # Normal requests closed for limits of 1, 2, 5 and 10% (all 400 normal requests, no added text)
    d = res[(res.metric == "normal_closed") & (res.subset == "normal=all400")]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.5), sharey=True, layout="constrained")
    for ax, tag in zip(axs, "AB"):
        for m in NAMES:
            s = d[(d.model == tag) & (d.method == m)].sort_values("beta")
            ax.plot(100 * s.beta, 100 * s["mean"], marker=MARKERS[m], color=COLORS[m],
                    lw=2.4 if m == "M8" else 1.4, ms=6, label=NAMES[m])
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_ylim(0, 104)
        ax.set_xlim(0.88, 11.5)
        ax.grid(axis="y", color="#E5E5E5", lw=0.7)
        ax.set_title(MODELS[tag])
        ax.set_xlabel("Allowed missed attacks (%)")
    axs[0].set_ylabel("Normal requests closed (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(OUT / "fig3_tradeoff.png")
    plt.close(fig)


def fig4(unseen):
    # Attack type left out of the calibration (one threshold per case)
    short = {"M1 WholeText": "M1", "M4 Isolated": "M4", "M8 Isolated windows": "M8",
             "M5 ClassicML (clean normals)": "M5_clean", "M6 ClassicML isolated": "M6"}
    unseen = unseen.assign(m=unseen.method.map(short))
    hatch = {"M1": "", "M4": "//", "M8": "", "M5_clean": "..", "M6": "xx"}
    types = ["SQLi", "OSCmd", "PathTrav", "CodeInj"]
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 5.4), sharex=True, sharey=True, layout="constrained")
    for i, (tag, model) in enumerate(zip("AB", ["qwen2.5:7b", "llama3.1:8b"])):
        for k, (col, title) in enumerate([("miss clean", "no added text"), ("miss P2 worst", "text after attack")]):
            ax = axs[i, k]
            for j, m in enumerate(hatch):
                s = unseen[(unseen.model == model) & (unseen.m == m)].set_index("held-out type")[col]
                ax.bar(np.arange(4) + (j - 2) * 0.16, [100 * s[t] for t in types], 0.15, color=COLORS[m],
                       hatch=hatch[m], edgecolor="white", lw=0.3, label=NAMES[m])
            ax.axhline(5, color="#444444", lw=1, ls="--")
            ax.set_ylim(0, 103)
            ax.set_xticks(range(4), ["SQL\ninjection", "Command\ninjection", "Path\ntraversal", "Code\ninjection"])
            ax.set_title(f"{MODELS[tag]}, {title}")
    fig.supylabel("Unseen attacks closed by mistake (%)", fontsize=10)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5, columnspacing=1, handlelength=1.3)
    fig.savefig(OUT / "fig4_unseen.png")
    plt.close(fig)


def main():
    res = pd.read_csv(ROOT / "results" / "all_results.csv")
    res["beta"] = res["beta"].astype(float)
    unseen = pd.read_csv(ROOT / "tables" / "table3_unseen_type.csv")
    fig1()
    fig2(res)
    fig3(res)
    fig4(unseen)
    print("figures saved in", OUT)


if __name__ == "__main__":
    main()
