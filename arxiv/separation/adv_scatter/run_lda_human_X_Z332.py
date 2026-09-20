"""
Regenerate only the Human / rewrite_X / rewrite_Z_332 LDA scatter plot,
with legend relabeled as Human / Naive AI / Adversarial AI.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from run_lda_adv_scatter import EMB_PATH, OUT_DIR, fit_and_evaluate, subset

plt.rcParams.update({"font.size": 28})

LABEL_NAMES = {
    0: "Human",
    1: "Naive AI",        # rewrite_X
    3: "Adversarial AI",  # rewrite_Z_332
}

COLORS = {
    0: "#55A868",  # green  - Human
    1: "#8172B2",  # purple - Naive AI (rewrite_X)
    3: "#937860",  # brown  - Adversarial AI (rewrite_Z_332)
}


def plot_multilabel_big_text(embeddings, labels, label_names, lda, path, colors):
    """2-D scatter of first two LDA components, with 2x text sizing."""
    proj = lda.transform(embeddings)

    fig, ax = plt.subplots(figsize=(6.2, 8.2))
    for lbl, name in label_names.items():
        mask = labels == lbl
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   alpha=0.25, s=8, label=name, color=colors[lbl])
    ax.set_xlabel("LDA Component 1", fontsize=28)
    ax.set_ylabel("LDA Component 2", fontsize=28)
    ax.tick_params(axis="both", labelsize=28, labelbottom=False, labelleft=False)
    ax.set_xlim(-8.0, 5.0)
    ax.set_ylim(-5, 5)
    ax.legend(markerscale=2.8, fontsize=18, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              columnspacing=0.45, handletextpad=0.2, handlelength=0.8,
              borderaxespad=0.15)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def main():
    data = np.load(EMB_PATH)
    embeddings = data["embeddings"]
    labels     = data["labels"]

    print("=== LDA: Human / Naive AI / Adversarial AI ===")
    emb, lbl = subset(embeddings, labels, LABEL_NAMES)
    n = len(LABEL_NAMES)
    lda = fit_and_evaluate(emb, lbl, LABEL_NAMES, n_components=n - 1)
    plot_multilabel_big_text(
        emb, lbl, LABEL_NAMES, lda,
        os.path.join(OUT_DIR, "lda_human_X_Z332.pdf"),
        colors=COLORS,
    )


if __name__ == "__main__":
    main()
