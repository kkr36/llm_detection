"""Regenerate the Pangram bar figures with the *real* gpt-oss-120b rows.

results_everything_100_2010_5142026.csv labels gpt-oss-20b text as "GPT OSS 120b"
(see fix_120b.py). The correctly generated 120b rows live in
results_everything_100_2010_2.csv. This script swaps them in, writes the combined
CSV, and re-plots ai_detection_fractions / ai_detection_segments_score with the
same styling as plot_bar.py (Matplotlib Type 42 fonts for the camera-ready).

usage: python plot_bar_fix120b.py OUTDIR
"""
import ast
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "."

main = pd.read_csv("results_everything_100_2010_5142026.csv")
fixed = pd.read_csv("results_everything_100_2010_2.csv")
real120 = fixed[fixed["source"] == "GPT OSS 120b"]
assert len(real120) == 100
assert not set(real120["text"]) & set(main[main["source"] == "GPT OSS 120b"]["text"])
df = pd.concat([main[main["source"] != "GPT OSS 120b"], real120], ignore_index=True)
df.to_csv("results_everything_100_2010_5142026_real120b.csv", index=False)


def parse_score_list(val):
    try:
        scores = ast.literal_eval(str(val))
    except (ValueError, SyntaxError):
        return np.nan
    if not scores:
        return np.nan
    return float(np.mean([s for s in scores if s is not None]))


df["avg_window_ai_assistance_score"] = df["window_ai_assistance_scores"].apply(parse_score_list)
for old, new in [("ChatGPT 5.4", "GPT 5.4 March 2026"), ("ChatGPT 5.4 new", "GPT 5.4 May 2026"),
                 ("GPT OSS 120b", "gpt-oss-120b"), ("GPT OSS 20b", "gpt-oss-20b"),
                 ("Llama 3.3 70b Instruct", "Llama 3.3 70B Instruct"),
                 ("Gemini 3 Preview", "Gemini 3 Pro Preview")]:
    df["source"] = df["source"].replace(old, new)

sns.set_style("whitegrid")
plt.rcParams["font.size"] = 11
numeric_cols = ["fraction_ai", "fraction_ai_assisted", "fraction_human",
                "num_ai_segments", "avg_window_ai_assistance_score"]


def ci95(x):
    n = x.count()
    return np.nan if n < 2 else 1.96 * x.std() / np.sqrt(n)


summary = df.groupby("source")[numeric_cols].agg(["mean", ci95, "count"])
means, cis = summary.xs("mean", axis=1, level=1), summary.xs("ci95", axis=1, level=1)
sources = means.index.tolist()
palette = sns.color_palette("tab10", len(sources))


def grouped_bars(ax, cols):
    n_src = len(sources)
    x = np.arange(len(cols))
    bw = 0.8 / n_src
    for i, s in enumerate(sources):
        off = x + (i - (n_src - 1) / 2) * bw
        h, e = means.loc[s, cols].values, cis.loc[s, cols].values
        ax.bar(off, h, width=bw, color=palette[i], label=s.replace("human_abstract", "Human"),
               alpha=0.85, zorder=3)
        ax.errorbar(off, h, yerr=e, fmt="none", ecolor="black", elinewidth=1.2,
                    capsize=4, capthick=1.2, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ").replace("avg ", "Avg ").title().replace("Ai", "AI")
                        for c in cols], fontsize=16)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_ylabel("Mean Value", fontsize=17)
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.grid(axis="y", which="major", linewidth=0.8, zorder=0)
    ax.grid(axis="y", which="minor", linewidth=0.4, linestyle=":", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(title="Source", title_fontsize=13, fontsize=12, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=min(n_src, (n_src + 1) // 2), framealpha=0.9)


for cols, name in [(["fraction_ai", "fraction_ai_assisted", "fraction_human"], "ai_detection_fractions.pdf"),
                   (["num_ai_segments", "avg_window_ai_assistance_score"], "ai_detection_segments_score.pdf")]:
    fig, ax = plt.subplots(figsize=(10, 7))
    grouped_bars(ax, cols)
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/{name}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", f"{OUTDIR}/{name}")

print(df.groupby("source")[["fraction_ai", "fraction_ai_assisted", "fraction_human", "num_ai_segments",
                            "avg_window_ai_assistance_score"]].mean().round(3))
