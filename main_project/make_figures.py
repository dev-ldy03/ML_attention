"""Slide figures (English labels) from the saved result files.

Inputs : results/feature_steps.json, results/final_rf.json, results/final_rf_cut10.json, results/models.json,
         results/importance.json
Output : results/figures_slides/*.png

Usage: python3 make_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = "results/figures_slides"
C1, C2, GRAY, INK, INK2, SURF = "#2a78d6", "#eb6834", "#b5b3ad", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 12,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})


def load(p):
    with open(p) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(OUT, name))


def pipeline():
    steps = [("Raw trace", "signed timestamps\n19,000 monitored\n10,000 unmonitored"),
             ("Preprocess", "drop first 14 packets\n(collection bias)\nreset time to 0"),
             ("Features (306)", "early direction / burst\nearly timing (IAT)\ntime, burst, rate stats"),
             ("Random Forest", "200 trees\nmax_features tuned\nby inner CV"),
             ("Evaluation", "URL-level nested 5-fold\nclosed 95-class\nopen 96-class")]
    fig, ax = plt.subplots(figsize=(13, 2.4))
    ax.set_xlim(0, len(steps) * 2.6)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    for i, (title, body) in enumerate(steps):
        x = i * 2.6 + 0.1
        hi = title in ("Features (306)", "Random Forest")
        ax.add_patch(FancyBboxPatch((x, 0.15), 2.1, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#e8f1fb" if hi else "#f1f0ec", ec=C1 if hi else GRAY, lw=1.5))
        ax.text(x + 1.05, 2.0, title, ha="center", va="center", fontsize=13, weight="bold")
        ax.text(x + 1.05, 1.05, body, ha="center", va="center", fontsize=10, color=INK2, linespacing=1.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.55, 1.3), xytext=(x + 2.15, 1.3),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))
    save(fig, "fig1_pipeline.png")


def feature_steps():
    fs = load("results/feature_steps.json")
    final = load("results/final_rf.json")["closed"]["acc_mean"]
    labels = ["Statistics\nonly", "+ Early\ndirection/burst", "Group cleanup\n(- cumul etc.)",
              "+ Early timing\n(IAT)", "Final model\n(nested CV)"]
    vals = [v["closed_acc"] * 100 for v in fs.values()] + [final * 100]
    nfeat = [v["n_features"] for v in fs.values()] + [306]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = [GRAY] * 4 + [C1]
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.6)
    for i, (b, v, n) in enumerate(zip(bars, vals, nfeat)):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=12, weight="bold")
        ax.text(b.get_x() + b.get_width() / 2, 3, f"{n} feat.", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(vals)), labels)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Closed-world accuracy (%)")
    ax.set_title("Feature improvement (Random Forest, CUT 14, URL-level 5-fold)", loc="left", fontsize=13)
    save(fig, "fig2_feature_steps.png")


def models():
    m = load("results/models.json")
    order = sorted(m, key=lambda k: m[k]["closed"]["acc"]["mean"])
    closed = [m[k]["closed"]["acc"]["mean"] * 100 for k in order]
    openf1 = [m[k]["open"]["f1"]["mean"] * 100 for k in order]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = range(len(order))
    h = 0.38
    ax.barh([i + h / 2 + 0.01 for i in y], closed, h, color=C1, label="Closed-world accuracy")
    ax.barh([i - h / 2 - 0.01 for i in y], openf1, h, color=C2, label="Open-world macro-F1")
    for i, (c, o) in enumerate(zip(closed, openf1)):
        ax.text(c + 0.6, i + h / 2, f"{c:.1f}", va="center", fontsize=10)
        ax.text(o + 0.6, i - h / 2, f"{o:.1f}", va="center", fontsize=10)
    ax.set_yticks(list(y), order)
    for t in ax.get_yticklabels():
        if t.get_text() == "Random Forest":
            t.set_fontweight("bold")
    ax.set_xlim(0, 92)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("%")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2)
    ax.set_title("Model comparison (same 306 features, URL-level 5-fold)", loc="left", fontsize=13, pad=30)
    save(fig, "fig3_model_comparison.png")


def cut_compare():
    r14, r10 = load("results/final_rf.json"), load("results/final_rf_cut10.json")

    def g(r):
        a = r["open"]["metrics"]["argmax"]
        return {"closed": r["closed"]["acc_mean"] * 100, "f1": a["f1"]["mean"] * 100,
                "fpr": a["fpr"]["mean"] * 100, "auc": r["open"]["detect_roc_auc"]}
    a, b = g(r14), g(r10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    names = ["Closed accuracy", "Open macro-F1"]
    x = range(2)
    w = 0.36
    v14, v10 = [a["closed"], a["f1"]], [b["closed"], b["f1"]]
    ax1.bar([i - w / 2 - 0.01 for i in x], v14, w, color=C1, label="CUT 14 (chosen)")
    ax1.bar([i + w / 2 + 0.01 for i in x], v10, w, color=GRAY, label="CUT 10")
    for i in x:
        ax1.text(i - w / 2, v14[i] + 1, f"{v14[i]:.1f}", ha="center", fontsize=11)
        ax1.text(i + w / 2, v10[i] + 1, f"{v10[i]:.1f}", ha="center", fontsize=11)
    ax1.set_xticks(list(x), names)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("%")
    ax1.legend(loc="upper left", frameon=False, ncol=2)
    ax1.set_title("Site identification: almost the same", loc="left", fontsize=12)
    ax2.bar([0, 1], [a["fpr"], b["fpr"]], 0.55, color=[C1, GRAY])
    ax2.text(0, a["fpr"] + 0.04, f"{a['fpr']:.2f}%\nAUC {a['auc']:.3f}", ha="center", fontsize=11)
    ax2.text(1, b["fpr"] + 0.04, f"{b['fpr']:.2f}%\nAUC {b['auc']:.4f}", ha="center", fontsize=11)
    ax2.set_xticks([0, 1], ["CUT 14", "CUT 10"])
    ax2.set_ylim(0, 1.8)
    ax2.set_ylabel("Open-world FPR (%)")
    ax2.set_title("Mon/unmon detection: CUT 10 too perfect", loc="left", fontsize=12)
    save(fig, "fig4_cut10_vs_cut14.png")


def importance():
    imp = {k: v for k, v in load("results/importance.json").items() if not k.startswith("_")}
    label = {"early_burst": "Early bursts", "burst": "Burst stats", "early_dir": "Early directions",
             "time": "Time stats", "earlyiat": "Early time gaps", "burstseq": "Burst sequence",
             "concseq": "Concentration seq.", "early_t": "Time to k-th packet", "conc": "Concentration stats",
             "pps": "Packets per second"}
    early = {"early_burst", "early_dir", "earlyiat", "early_t"}
    keys = sorted(imp, key=lambda k: imp[k]["total"])
    vals = [imp[k]["total"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.barh(range(len(keys)), vals, 0.62, color=[C1 if k in early else GRAY for k in keys])
    for i, k in enumerate(keys):
        ax.text(vals[i] + 0.3, i, f"{vals[i]:.1f}%  ({imp[k]['n_features']})", va="center", fontsize=10)
    ax.set_yticks(range(len(keys)), [label.get(k, k) for k in keys])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.3)
    ax.set_xlabel("Share of Random Forest importance (%)  ·  (number of features)")
    tot = sum(imp[k]["total"] for k in early) * 100
    ax.set_title(f"Early-loading features (blue) = {tot:.0f}% of importance", loc="left", fontsize=13)
    save(fig, "fig5_feature_importance.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pipeline()
    models()
    cut_compare()
    feature_steps()
    importance()
