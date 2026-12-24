# STEP 8: figures as PDF and 300 dpi PNG, black-and-white friendly, font size >= 9.
# Import common first: it points the matplotlib cache into the project folder before matplotlib loads
from common import BETAS, FIGURES, RESULTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                     "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
                     "font.family": "DejaVu Sans"})
METHODS_ALL = ("M1", "M2", "M3", "M4", "M5")
LABELS = {"M1": "M1\nWholeText", "M2": "M2\nHardened", "M3": "M3\nNoText", "M4": "M4\nIsolated", "M5": "M5\nClassicML"}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fill="white", style="solid"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fill, ec="black",
                                lw=1.2, ls=style))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.2))


def fig1():
    # Simple drawing of the M4 idea: score each segment alone, take the MAX
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.set_xlim(-0.15, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    box(ax, 0.0, 2.0, 2.0, 1.0, "HTTP request\n(path +\nparameters)")
    segs = ["path\n/tienda1/...", "id=2", "cantidad=' OR 1=1", "comment=<injected\ntext>"]
    ys = [4.0, 2.9, 1.8, 0.5]
    for s, y in zip(segs, ys):
        box(ax, 2.5, y, 2.5, 0.75, s, fill="white" if "comment" not in s else "0.85",
            style="solid" if "comment" not in s else "dashed")
        arrow(ax, 2.0, 2.5, 2.45, y + 0.37)
        box(ax, 5.4, y, 1.4, 0.75, "LLM alone:\nP(Yes)", fill="0.93")
        arrow(ax, 5.05, y + 0.37, 5.35, y + 0.37)
        arrow(ax, 6.8, y + 0.37, 7.4, 2.5)
    box(ax, 7.4, 2.0, 1.1, 1.0, "MAX")
    arrow(ax, 8.5, 2.5, 8.9, 2.5)
    ax.text(9.45, 2.5, "close if\nscore < tau", ha="center", va="center", fontsize=9)
    ax.text(5.0, 0.05, "An injected field gets its own prompt, so it cannot change the scores of the other fields.",
            ha="center", va="bottom", fontsize=9)
    save(fig, "fig1_pipeline")


def get(df, m, metric, cond, beta):
    s = df[(df.method == m) & (df.metric == metric) & (df.condition == cond)]
    s = s[pd.to_numeric(s.beta, errors="coerce").round(4) == round(beta, 4)]
    if len(s) == 0:
        return None
    r = s.iloc[0]
    return float(r["mean"]), float(r["p2_5"]), float(r["p97_5"])


def fig2(df):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    conds = [("clean", "clean", "white", ""), ("P1_worst", "P1 worst case", "0.6", "//"),
             ("P2_worst", "P2 worst case", "0.25", "..")]
    w = 0.26
    x = np.arange(len(METHODS_ALL))
    for j, (c, lab, col, hatch) in enumerate(conds):
        for i, m in enumerate(METHODS_ALL):
            v = get(df, m, "miss_rate", c, 0.05)
            xi = x[i] + (j - 1) * w
            if v is None:
                ax.text(xi, 0.004, "n/a", ha="center", va="bottom", fontsize=9, rotation=90)
                continue
            ax.bar(xi, v[0], w, color=col, edgecolor="black", hatch=hatch,
                   yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]], capsize=2, label=None)
    for j, (c, lab, col, hatch) in enumerate(conds):
        ax.bar(np.nan, 0, w, color=col, edgecolor="black", hatch=hatch, label=lab)
    ax.axhline(0.05, color="black", ls="--", lw=1.2, label="beta = 5%")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METHODS_ALL])
    ax.set_xlim(-0.6, len(METHODS_ALL) - 0.4)
    ax.set_ylabel("Miss rate on attacks")
    ax.set_title("Miss rate at beta = 0.05 (mean, bars = 2.5-97.5 percentile of 1000 splits)")
    handles, labels = ax.get_legend_handles_labels()
    keep = {}
    for h, l in zip(handles, labels):
        keep.setdefault(l, h)
    ax.legend(keep.values(), keep.keys(), loc="upper left", frameon=True)
    top = max([0.12] + [get(df, m, "miss_rate", c, 0.05)[2] for m in METHODS_ALL for c, *_ in conds
                        if get(df, m, "miss_rate", c, 0.05) is not None])
    ax.set_ylim(0, top * 1.25)
    # Show the n/a note only if some bar is missing
    if any(get(df, m, "miss_rate", c, 0.05) is None for m in METHODS_ALL for c, *_ in conds):
        ax.text(0.99, 0.97, "n/a = not run", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    save(fig, "fig2_missrate")


def fig3(df):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    styles = {"M1": ("-", "o"), "M2": ("--", "s"), "M3": (":", "^"), "M4": ("-.", "D"), "M5": ("-", "x")}
    missing = []
    for m in METHODS_ALL:
        vals = [get(df, m, "normal_closed", "clean", b) for b in BETAS]
        if any(v is None for v in vals):
            missing.append(m)
            continue
        mu = [v[0] for v in vals]
        lo = [v[1] for v in vals]
        hi = [v[2] for v in vals]
        ls, mk = styles[m]
        ax.errorbar(BETAS, mu, yerr=[np.clip(np.subtract(mu, lo), 0, None), np.clip(np.subtract(hi, mu), 0, None)], color="black", ls=ls,
                    marker=mk, capsize=3, label=LABELS[m].replace("\n", " "))
    ax.set_xlabel("beta (target miss rate)")
    ax.set_ylabel("Share of normal requests closed")
    ax.set_xticks(BETAS)
    ax.set_xticklabels([f"{b:.2f}" for b in BETAS])
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    if missing:
        ax.text(0.98, 0.03, "not run (no LLM scores): " + ", ".join(missing), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9)
    ax.set_title("Normal requests closed automatically")
    save(fig, "fig3_tradeoff")


def main():
    df = pd.read_csv(RESULTS / "all_results.csv")
    fig1()
    fig2(df)
    fig3(df)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
