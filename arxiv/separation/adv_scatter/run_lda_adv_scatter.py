"""
Run Linear Discriminant Analysis on adv_scatter sentence embeddings
(human + XYZ rewrites from the v2 fronthalf parquet).

Three tasks:
  PN subset      — {human, rewrite_X, rewrite_Z_332, rewrite_Z_1_PN, rewrite_Z_2_PN}
  PU subset      — {human, rewrite_X, rewrite_Z_332, rewrite_Z_1_PU, rewrite_Z_2_PU}
  Human/X/Z332   — {human, rewrite_X, rewrite_Z_332}

Label map:
  0 = human_abstract
  1 = rewrite_X
  2 = rewrite_strategy_Z_0
  3 = rewrite_Z_332
  4 = rewrite_Z_1_PN
  5 = rewrite_Z_2_PN
  6 = rewrite_Z_1_PU
  7 = rewrite_Z_2_PU

Outputs per task:
  - 2-D LDA scatter plot saved as PDF
  - Accuracy + classification report printed to stdout
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

plt.rcParams.update({"font.size": 14})

EMB_PATH = "/home/kkr36/llm_detection/arxiv/separation/adv_scatter/embeddings_adv_scatter.npz"
OUT_DIR  = "/home/kkr36/llm_detection/arxiv/separation/adv_scatter"

COLORS = {
    0: "#2196F3",  # blue   - Human
    1: "#F44336",  # red    - rewrite_X
    2: "#4CAF50",  # green  - rewrite_strategy_Z_0
    3: "#FFEB3B",  # yellow - rewrite_Z_332
    4: "#9C27B0",  # purple - rewrite_Z_1_PN
    5: "#795548",  # brown  - rewrite_Z_2_PN
    6: "#FF9800",  # orange - rewrite_Z_1_PU
    7: "#00BCD4",  # cyan   - rewrite_Z_2_PU
}

# Subset definitions
PN_LABELS = {
    0: "Human", 1: "rewrite_X", 3: "rewrite_Z_332",
    4: "rewrite_Z_1_PN", 5: "rewrite_Z_2_PN",
}
PU_LABELS = {
    0: "Human", 1: "rewrite_X", 3: "rewrite_Z_332",
    6: "rewrite_Z_1_PU", 7: "rewrite_Z_2_PU",
}
HUMAN_X_Z332_LABELS = {
    0: "Human", 1: "rewrite_X", 3: "rewrite_Z_332",
}


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def plot_multilabel(embeddings, labels, label_names, lda, title, path, colors=None):
    """2-D scatter of first two LDA components."""
    if colors is None:
        colors = COLORS
    proj = lda.transform(embeddings)

    fig, ax = plt.subplots(figsize=(9, 7))
    for lbl, name in label_names.items():
        mask = labels == lbl
        ax.scatter(proj[mask, 0], proj[mask, 1],
                   alpha=0.25, s=8, label=name, color=colors[lbl])
    ax.set_xlabel("LDA Component 1")
    ax.set_ylabel("LDA Component 2")
    ax.legend(markerscale=4, fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def fit_and_evaluate(embeddings, labels, label_names, n_components=None):
    X_tr, X_te, y_tr, y_te = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42, stratify=labels
    )
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    lda.fit(X_tr, y_tr)
    y_pred = lda.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    sorted_lbls = sorted(label_names)
    target_names = [label_names[i] for i in sorted_lbls]
    print(f"  Accuracy: {acc:.4f}")
    print(classification_report(y_te, y_pred, labels=sorted_lbls, target_names=target_names))
    return lda


def subset(embeddings, labels, keep_labels):
    """Filter embeddings/labels to only the specified label set, remapping labels."""
    mask = np.isin(labels, list(keep_labels))
    return embeddings[mask], labels[mask]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    data = np.load(EMB_PATH)
    embeddings = data["embeddings"]
    labels     = data["labels"]

    print(f"Loaded: {embeddings.shape[0]} sentences, {embeddings.shape[1]}-dim embeddings")
    for lbl in sorted(set(PN_LABELS) | set(PU_LABELS) | set(HUMAN_X_Z332_LABELS)):
        name = PN_LABELS.get(lbl, PU_LABELS.get(lbl, HUMAN_X_Z332_LABELS.get(lbl)))
        print(f"  label {lbl} ({name}): {(labels == lbl).sum()}")

    # --- PN Subset LDA ---
    print("\n=== Multi-Label LDA: PN Subset ===")
    emb_pn, lbl_pn = subset(embeddings, labels, PN_LABELS)
    n_pn = len(PN_LABELS)
    lda_pn = fit_and_evaluate(emb_pn, lbl_pn, PN_LABELS, n_components=n_pn - 1)
    plot_multilabel(
        emb_pn, lbl_pn, PN_LABELS, lda_pn,
        "Multi-Label LDA: Human / rewrite_X / rewrite_Z_332 / PN variants",
        os.path.join(OUT_DIR, "lda_multilabel_xyz_PN.pdf")
    )

    # --- PU Subset LDA ---
    print("\n=== Multi-Label LDA: PU Subset ===")
    emb_pu, lbl_pu = subset(embeddings, labels, PU_LABELS)
    n_pu = len(PU_LABELS)
    lda_pu = fit_and_evaluate(emb_pu, lbl_pu, PU_LABELS, n_components=n_pu - 1)
    plot_multilabel(
        emb_pu, lbl_pu, PU_LABELS, lda_pu,
        "Multi-Label LDA: Human / rewrite_X / rewrite_Z_332 / PU variants",
        os.path.join(OUT_DIR, "lda_multilabel_xyz_PU.pdf")
    )

    # --- Human / rewrite_X / rewrite_Z_332 ---
    print("\n=== Multi-Label LDA: Human / rewrite_X / rewrite_Z_332 ===")
    emb_hxz, lbl_hxz = subset(embeddings, labels, HUMAN_X_Z332_LABELS)
    n_hxz = len(HUMAN_X_Z332_LABELS)
    lda_hxz = fit_and_evaluate(emb_hxz, lbl_hxz, HUMAN_X_Z332_LABELS, n_components=n_hxz - 1)
    plot_multilabel(
        emb_hxz, lbl_hxz, HUMAN_X_Z332_LABELS, lda_hxz,
        "LDA: Human / rewrite_X / rewrite_Z_332",
        os.path.join(OUT_DIR, "lda_human_X_Z332.pdf")
    )


if __name__ == "__main__":
    main()
