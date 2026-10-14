from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(
    "/home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness"
)
PREDICTIONS_PATH = BASE_DIR / "sentence_ai_predictions_by_abstract.csv"
METRICS_PATH = BASE_DIR / "supervised_rewrite_bar_chart_metrics.csv"

OUT_FILES = {
    "p_ai_given_ai": {
        "png": BASE_DIR / "supervised_rewrite_p_ai_given_ai_bar_chart.png",
        "pdf": BASE_DIR / "supervised_rewrite_p_ai_given_ai_bar_chart.pdf",
        "ylabel": "P(AI|AI)",
    },
    "ai_recall": {
        "png": BASE_DIR / "supervised_rewrite_ai_recall_bar_chart.png",
        "pdf": BASE_DIR / "supervised_rewrite_ai_recall_bar_chart.pdf",
        "ylabel": "AI Recall",
    },
}

ABSTRACT_ORDER = ["rewrite_X_gpt", "rewrite_Z_332_gpt"]
ABSTRACT_LABELS = ["Naive\nprompt", "Adversarial\nhumanizing\nprompt"]
SUPERVISED_COLOR = "orange"
RNG_SEED = 332
N_BOOT = 10_000
CUTOFF = 0.5


def _flatten_prediction_lists(series: pd.Series) -> np.ndarray:
    return np.array(
        [
            float(score)
            for raw_scores in series
            for score in json.loads(raw_scores)
        ],
        dtype=float,
    )


def _aggregate_by_abstract(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    aggregated = {}
    for abstract_type, subset in df.groupby("abstract_type", sort=False):
        rows = []
        for abstract_row, abstract_subset in subset.groupby("abstract_row", sort=True):
            scores = _flatten_prediction_lists(
                abstract_subset["p_ai_sentence_predictions_json"]
            )
            rows.append(
                {
                    "abstract_row": abstract_row,
                    "p_sum": scores.sum(),
                    "hit_sum": np.greater_equal(scores, CUTOFF).sum(),
                    "n": len(scores),
                }
            )
        aggregated[abstract_type] = pd.DataFrame(rows)
    return aggregated


def _bootstrap_metric(
    aggregate: pd.DataFrame, metric: str, rng: np.random.Generator
) -> tuple[float, float, float, int, int]:
    n_abstracts = len(aggregate)
    if n_abstracts == 0:
        raise ValueError("Cannot bootstrap an empty aggregate.")

    numerator_col = "p_sum" if metric == "p_ai_given_ai" else "hit_sum"
    numerators = aggregate[numerator_col].to_numpy(dtype=float)
    denominators = aggregate["n"].to_numpy(dtype=float)

    estimate = numerators.sum() / denominators.sum()
    sample_idx = rng.integers(0, n_abstracts, size=(N_BOOT, n_abstracts))
    boot_estimates = (
        numerators[sample_idx].sum(axis=1) / denominators[sample_idx].sum(axis=1)
    )
    lower, upper = np.quantile(boot_estimates, [0.025, 0.975])
    return estimate, lower, upper, n_abstracts, int(denominators.sum())


def _compute_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    supervised = predictions[
        predictions["abstract_type"].isin(ABSTRACT_ORDER)
        & predictions["learning_method"].eq("PN")
        & predictions["train_method"].eq("PN")
        & predictions["train_llm"].eq("X")
    ].copy()
    if supervised.empty:
        raise ValueError("No PN/X supervised predictions found.")

    aggregates = _aggregate_by_abstract(supervised)
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for metric in OUT_FILES:
        for abstract_type, label in zip(ABSTRACT_ORDER, ABSTRACT_LABELS):
            estimate, lower, upper, n_abstracts, n_predictions = _bootstrap_metric(
                aggregates[abstract_type], metric, rng
            )
            rows.append(
                {
                    "metric": metric,
                    "abstract_type": abstract_type,
                    "x_label": label.replace("\n", " "),
                    "model": "Supervised",
                    "learning_method": "PN",
                    "train_llm": "X",
                    "estimate": estimate,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "n_abstracts": n_abstracts,
                    "n_sentence_seed_predictions": n_predictions,
                    "cutoff": CUTOFF if metric == "ai_recall" else np.nan,
                    "bootstrap_unit": "abstract",
                    "n_bootstrap_samples": N_BOOT,
                }
            )
    return pd.DataFrame(rows)


def _plot_metric(metrics: pd.DataFrame, metric: str) -> None:
    plot_df = (
        metrics[metrics["metric"].eq(metric)]
        .set_index("abstract_type")
        .loc[ABSTRACT_ORDER]
        .reset_index()
    )
    heights = plot_df["estimate"].to_numpy(dtype=float)
    lower = plot_df["ci_lower"].to_numpy(dtype=float)
    upper = plot_df["ci_upper"].to_numpy(dtype=float)
    yerr = np.vstack([heights - lower, upper - heights])

    with matplotlib.rc_context({"font.size": 14, "font.weight": "bold"}):
        fig, ax = plt.subplots(figsize=(8, 6))
        x = np.arange(len(ABSTRACT_LABELS))
        ax.bar(
            x,
            heights,
            width=0.5,
            color=SUPERVISED_COLOR,
            yerr=yerr,
            capsize=5,
            error_kw={"linewidth": 2},
        )
        ax.set_xticks(x)
        ax.set_xticklabels(ABSTRACT_LABELS, fontsize=22)
        ax.set_ylabel(OUT_FILES[metric]["ylabel"], fontsize=35)
        ax.set_ylim(0, 1.0)
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(OUT_FILES[metric]["png"], dpi=240, bbox_inches="tight")
        fig.savefig(OUT_FILES[metric]["pdf"], format="pdf", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_PATH)
    metrics = _compute_metrics(predictions)
    metrics.to_csv(METRICS_PATH, index=False)
    for metric in OUT_FILES:
        _plot_metric(metrics, metric)

    print(f"Saved {METRICS_PATH}")
    for outputs in OUT_FILES.values():
        print(f"Saved {outputs['png']}")
        print(f"Saved {outputs['pdf']}")
    print(
        metrics[["metric", "abstract_type", "estimate", "ci_lower", "ci_upper"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
