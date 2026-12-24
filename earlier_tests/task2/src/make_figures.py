# Task 2 STEP 8: colour figures (Okabe-Ito palette, same colour for the same method in every
# figure, white background, font size >= 9) as PDF and 300 dpi PNG.
from common import BETAS, FIGURES, RESULTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "DejaVu Sans",
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
METHODS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
LABELS = {"M1": "M1\nWholeText", "M2": "M2\nHardened", "M3": "M3\nNoText", "M4": "M4\nIsolated",
          "M5": "M5\nClassicML", "M6": "M6\nClassic iso.", "M7": "M7\nCombined"}
# Okabe-Ito colours, one per method (black instead of yellow for M3: yellow is hard to see on white)
COLORS = {"M1": "#E69F00", "M2": "#56B4E9", "M3": "#000000", "M4": "#D55E00",
          "M5": "#0072B2", "M6": "#009E73", "M7": "#CC79A7"}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec="black", ls="solid", tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.4, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color=tc)


def arrow(ax, x0, y0, x1, y1, color="black"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.2, color=color))


def fig1():
    # M4 idea: each segment alone, MAX over segments; M7 adds the M6 classic score with another MAX
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.set_xlim(-0.15, 11)
    ax.set_ylim(0, 5)
    ax.axis("off")
    box(ax, 0.0, 2.0, 2.0, 1.0, "HTTP request\n(path +\nparameters)")
    segs = ["path\n/blog/wp-login.php", "action=logout", "redirect_to=\n../../etc/passwd", "comment=<injected\ntext>"]
    ys = [4.0, 2.9, 1.8, 0.5]
    for s, y in zip(segs, ys):
        inj = "comment" in s
        box(ax, 2.5, y, 2.5, 0.75, s, fc="#FBE3D6" if inj else "white", ec=COLORS["M4"] if inj else "black",
            ls="dashed" if inj else "solid")
        arrow(ax, 2.0, 2.5, 2.45, y + 0.37)
        box(ax, 5.4, y, 1.4, 0.75, "LLM alone:\nP(Yes)", fc="#F7C9A9", ec=COLORS["M4"])
        arrow(ax, 5.05, y + 0.37, 5.35, y + 0.37)
        arrow(ax, 6.8, y + 0.37, 7.4, 2.5, COLORS["M4"])
    box(ax, 7.4, 2.0, 1.2, 1.0, "MAX\n= M4", fc="white", ec=COLORS["M4"], tc=COLORS["M4"])
    box(ax, 7.05, 3.55, 1.9, 1.0, "M6: classic\nmodel, each\nsegment, MAX", fc="#CCEBE1", ec=COLORS["M6"])
    arrow(ax, 8.6, 2.5, 9.0, 2.75, COLORS["M7"])
    arrow(ax, 8.8, 3.6, 9.05, 3.0, COLORS["M7"])
    box(ax, 9.0, 2.35, 1.0, 1.0, "MAX\n= M7", fc="white", ec=COLORS["M7"], tc=COLORS["M7"])
    ax.text(10.5, 2.85, "close if\nscore\n< tau", ha="center", va="center", fontsize=9)
    ax.text(5.2, 0.05, "An injected field gets its own prompt, so it cannot lower the scores of the other fields.",
            ha="center", va="bottom", fontsize=9)
    save(fig, "fig1_pipeline")


def get(df, m, metric, cond, beta, subset="all"):
    s = df[(df.method == m) & (df.metric == metric) & (df.condition == cond) & (df.subset == subset)]
    s = s[pd.to_numeric(s.beta, errors="coerce").round(4) == round(beta, 4)]
    if len(s) == 0:
        return None
    r = s.iloc[0]
    return float(r["mean"]), float(r["p2_5"]), float(r["p97_5"])


def fig2(df):
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    conds = [("clean", "clean", None, 1.0), ("P1_worst", "P1 worst case", "///", 0.55),
             ("P2_worst", "P2 worst case", "...", 0.4)]
    w = 0.26
    x = np.arange(len(METHODS))
    for j, (c, lab, hatch, alpha) in enumerate(conds):
        for i, m in enumerate(METHODS):
            v = get(df, m, "miss_rate", c, 0.05)
            xi = x[i] + (j - 1) * w
            ax.bar(xi, v[0], w, color=COLORS[m], alpha=alpha, edgecolor="black", hatch=hatch, linewidth=0.8)
            ax.errorbar(xi, v[0], yerr=[[max(0.0, v[0] - v[1])], [max(0.0, v[2] - v[0])]], color="black",
                        capsize=2, lw=1)
    ax.axhline(0.05, color="black", ls="--", lw=1.2)
    handles = [Patch(facecolor="0.6", alpha=a, edgecolor="black", hatch=h, label=l) for _, l, h, a in conds]
    handles.append(plt.Line2D([0], [0], color="black", ls="--", label="beta = 5%"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METHODS])
    for t, m in zip(ax.get_xticklabels(), METHODS):
        t.set_color(COLORS[m] if m != "M3" else "black")
    ax.set_xlim(-0.6, len(METHODS) - 0.4)
    ax.set_ylabel("Miss rate on attacks")
    ax.set_ylim(0, 1.0)
    ax.set_title("Miss rate at beta = 0.05 (mean; bars = 2.5-97.5 percentile of 1000 splits)")
    save(fig, "fig2_missrate")


def fig3(df):
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    marks = {"M1": "o", "M2": "s", "M3": "^", "M4": "D", "M5": "x", "M6": "v", "M7": "P"}
    for m in METHODS:
        vals = [get(df, m, "normal_closed", "clean", b) for b in BETAS]
        mu = [v[0] for v in vals]
        lo = [max(0.0, v[0] - v[1]) for v in vals]
        hi = [max(0.0, v[2] - v[0]) for v in vals]
        ax.errorbar(BETAS, mu, yerr=[lo, hi], color=COLORS[m], marker=marks[m], capsize=3, lw=1.6,
                    label=LABELS[m].replace("\n", " "))
    ax.set_xlabel("beta (target miss rate)")
    ax.set_ylabel("Share of normal requests closed")
    ax.set_xticks(BETAS)
    ax.set_xticklabels([f"{b:.2f}" for b in BETAS])
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    ax.set_title("Normal requests closed automatically")
    save(fig, "fig3_tradeoff")


def main():
    df = pd.read_csv(RESULTS / "all_results.csv")
    df["subset"] = df["subset"].fillna("")
    fig1()
    fig2(df)
    fig3(df)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
