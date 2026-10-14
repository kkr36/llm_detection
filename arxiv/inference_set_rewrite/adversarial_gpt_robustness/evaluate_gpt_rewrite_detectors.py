#!/usr/bin/env python3
"""Evaluate GPT-5.5 rewrite outputs with trained arXiv PU/PN detectors.

Rows in the main CSV are abstract-level records. Each row stores the cleaned
sentence list and the matching list of sentence-level P(AI) predictions for one
model seed.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


ANALYSIS_DIR = Path(
    "/home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness"
)
PU_DIR = Path("/home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning")
INPUT_PARQUET = Path("/share/garg/arxiv_kaggle/multillm/data_raw/rewrite_2020_gpt.parquet")
AUDIT_PARQUET = ANALYSIS_DIR / "rewrite_2020_gpt_with_stages.parquet"

PREDICTIONS_CSV = ANALYSIS_DIR / "sentence_ai_predictions_by_abstract.csv"
SUMMARY_CSV = ANALYSIS_DIR / "sentence_ai_prediction_summary.csv"
SENTENCES_PARQUET = ANALYSIS_DIR / "rewrite_2020_gpt_sentences.parquet"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(PU_DIR))

from data_helper.IMDb import initialize_bert_transform, nlp  # noqa: E402
from helper import clean_text  # noqa: E402
from model_helper import get_model  # noqa: E402


@dataclass(frozen=True)
class ModelConfig:
    learning_method: str
    train_method: str
    train_llm: str
    train_alpha: str
    score_transform: str

    def checkpoint_dir(self, seed: int) -> Path:
        return (
            PU_DIR
            / "logging_accuracy_xy"
            / "normal_sentence"
            / f"alpha_{self.train_alpha}"
            / str(seed)
            / self.train_llm
            / "xy_3"
        )

    def checkpoint(self, seed: int) -> Path:
        pts = sorted(
            p
            for p in self.checkpoint_dir(seed).glob("*.pt")
            if self.train_method in p.name
        )
        if len(pts) != 1:
            raise FileNotFoundError(
                f"Expected one {self.train_method} checkpoint for seed={seed}, "
                f"found {len(pts)} in {self.checkpoint_dir(seed)}"
            )
        return pts[0]


MODEL_CONFIGS = [
    ModelConfig("PU", "TEDn", "X", "0.25", "one_minus_class0"),
    ModelConfig("PU", "TEDn", "xz332", "0.25", "one_minus_class0"),
    ModelConfig("PN", "PN", "X", "0", "class0"),
]

ABSTRACT_COLUMNS = [
    "human_abstract",
    "rewrite_X_gpt",
    "rewrite_Z_332_gpt",
]


def json_float_list(values: np.ndarray | list[float]) -> str:
    return json.dumps([round(float(v), 8) for v in values], separators=(",", ":"))


def json_str_list(values: list[str]) -> str:
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def load_input() -> pd.DataFrame:
    df = pd.read_parquet(INPUT_PARQUET)
    missing = [col for col in ABSTRACT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns from {INPUT_PARQUET}: {missing}")

    df = df[ABSTRACT_COLUMNS].copy()
    df.insert(0, "abstract_row", np.arange(len(df), dtype=int))

    if AUDIT_PARQUET.exists():
        audit = pd.read_parquet(AUDIT_PARQUET)
        if len(audit) == len(df) and "source_index" in audit.columns:
            df.insert(1, "source_index", audit["source_index"].astype(int).to_numpy())
        else:
            df.insert(1, "source_index", df["abstract_row"].astype(int))
    else:
        df.insert(1, "source_index", df["abstract_row"].astype(int))
    return df


def split_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    records: list[dict[str, Any]] = []
    all_sentences: list[str] = []

    for abstract_type in ABSTRACT_COLUMNS:
        texts = df[abstract_type].astype(str).tolist()
        docs = nlp.pipe(texts, batch_size=200, n_process=1)
        for row, doc in tqdm(
            zip(df.itertuples(index=False), docs),
            total=len(df),
            desc=f"Splitting {abstract_type}",
        ):
            raw_sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            cleaned = clean_text(raw_sentences)
            cleaned = [sent for sent in cleaned if sent.strip()]
            start = len(all_sentences)
            all_sentences.extend(cleaned)
            end = len(all_sentences)
            records.append(
                {
                    "abstract_row": int(row.abstract_row),
                    "source_index": int(row.source_index),
                    "abstract_type": abstract_type,
                    "n_sentences": len(cleaned),
                    "sentence_start": start,
                    "sentence_end": end,
                    "sentences_json": json_str_list(cleaned),
                }
            )

    sentence_df = pd.DataFrame(records)
    sentence_df.to_parquet(SENTENCES_PARQUET, index=False)
    return sentence_df, all_sentences


def tokenize_sentences(sentences: list[str]) -> torch.Tensor:
    transform = initialize_bert_transform("distilbert-base-uncased")
    encoded = transform(sentences)
    return torch.from_numpy(encoded).long()


def load_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    net = get_model("DistilBert")
    state_dict = torch.load(checkpoint, map_location=device)
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()
    return net


def predict_class0(
    net: torch.nn.Module, encoded: torch.Tensor, device: torch.device, batch_size: int = 128
) -> np.ndarray:
    probs: list[np.ndarray] = []
    loader = torch.utils.data.DataLoader(encoded, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for inputs in tqdm(loader, total=len(loader), desc="Predicting"):
            outputs = net(inputs.to(device))
            batch_probs = torch.nn.functional.softmax(outputs, dim=-1)[:, 0]
            probs.append(batch_probs.detach().cpu().numpy())
    return np.concatenate(probs, axis=0)


def to_p_ai(class0_probs: np.ndarray, cfg: ModelConfig) -> np.ndarray:
    if cfg.score_transform == "class0":
        return class0_probs
    if cfg.score_transform == "one_minus_class0":
        return 1.0 - class0_probs
    raise ValueError(f"Unknown score transform: {cfg.score_transform}")


def evaluate() -> pd.DataFrame:
    df = load_input()
    sentence_df, sentences = split_and_clean(df)
    encoded = tokenize_sentences(sentences)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; total sentences: {len(sentences)}", flush=True)

    prediction_rows: list[dict[str, Any]] = []
    summary_accumulator: list[dict[str, Any]] = []

    for cfg in MODEL_CONFIGS:
        for seed in range(5):
            checkpoint = cfg.checkpoint(seed)
            print(
                f"Loading {cfg.learning_method} {cfg.train_llm} seed={seed}: {checkpoint}",
                flush=True,
            )
            net = load_model(checkpoint, device)
            class0 = predict_class0(net, encoded, device)
            p_ai = to_p_ai(class0, cfg)

            for row in sentence_df.itertuples(index=False):
                probs = p_ai[row.sentence_start : row.sentence_end]
                prediction_rows.append(
                    {
                        "abstract_row": int(row.abstract_row),
                        "source_index": int(row.source_index),
                        "abstract_type": row.abstract_type,
                        "learning_method": cfg.learning_method,
                        "train_method": cfg.train_method,
                        "train_llm": cfg.train_llm,
                        "seed": seed,
                        "n_sentences": int(row.n_sentences),
                        "sentences_json": row.sentences_json,
                        "p_ai_sentence_predictions_json": json_float_list(probs),
                        "mean_p_ai_for_abstract": float(np.mean(probs)) if len(probs) else np.nan,
                    }
                )
                if len(probs):
                    summary_accumulator.append(
                        {
                            "abstract_type": row.abstract_type,
                            "learning_method": cfg.learning_method,
                            "train_method": cfg.train_method,
                            "train_llm": cfg.train_llm,
                            "seed": seed,
                            "sum_p_ai": float(np.sum(probs)),
                            "n_sentence_predictions": int(len(probs)),
                        }
                    )

            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()

    predictions_df = pd.DataFrame(prediction_rows)
    predictions_df.to_csv(PREDICTIONS_CSV, index=False)

    summary_parts = []
    tmp = pd.DataFrame(summary_accumulator)
    group_cols = ["abstract_type", "learning_method", "train_method", "train_llm"]
    for keys, group in tmp.groupby(group_cols, sort=True):
        total = group["sum_p_ai"].sum()
        count = group["n_sentence_predictions"].sum()
        summary_parts.append(
            dict(
                zip(group_cols, keys),
                average_p_ai=total / count,
                n_sentence_predictions=int(count),
                n_abstracts=int(df.shape[0]),
                n_seeds=int(group["seed"].nunique()),
            )
        )
    summary_df = pd.DataFrame(summary_parts).sort_values(
        ["learning_method", "train_llm", "abstract_type"]
    )
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Wrote {PREDICTIONS_CSV}", flush=True)
    print(f"Wrote {SUMMARY_CSV}", flush=True)
    return summary_df


if __name__ == "__main__":
    evaluate()
