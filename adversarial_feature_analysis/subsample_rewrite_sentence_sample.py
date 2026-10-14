from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = Path(
    "/share/garg/arxiv_kaggle/multillm/adversarial_annotation/"
    "rewrite_X_rewrite_Z_332_sentence_sample_20000_seed20261002.csv"
)
DEFAULT_OUTPUT_DIR = Path("/share/garg/arxiv_kaggle/multillm/adversarial_annotation")
DEFAULT_OUTPUT_NAME = "rewrite_X_rewrite_Z_332_sentence_sample_10000_seed20261002.csv"
DEFAULT_METADATA_NAME = "rewrite_X_rewrite_Z_332_sentence_sample_10000_seed20261002_metadata.json"
CONDITION_BY_REWRITE_TYPE = {
    "rewrite_X": "naive_ai",
    "rewrite_Z_332": "adversarial_ai",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Downsample the 20k rewrite sentence sample to an even 10k sample."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sentences-per-type", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=20261002)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--metadata-name", default=DEFAULT_METADATA_NAME)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Missing input CSV: {args.input}")

    df = pd.read_csv(args.input)
    if "rewrite_type" not in df.columns:
        raise ValueError("Input CSV must contain a rewrite_type column")

    pieces = []
    counts_before = df["rewrite_type"].value_counts().sort_index().to_dict()
    for offset, rewrite_type in enumerate(CONDITION_BY_REWRITE_TYPE):
        subset = df[df["rewrite_type"] == rewrite_type]
        if len(subset) < args.sentences_per_type:
            raise ValueError(
                f"{rewrite_type} has only {len(subset):,} rows; "
                f"cannot sample {args.sentences_per_type:,} without replacement"
            )
        pieces.append(
            subset.sample(
                n=args.sentences_per_type,
                replace=False,
                random_state=args.seed + offset,
            )
        )

    sampled = pd.concat(pieces, ignore_index=True)
    sampled = sampled.sample(frac=1, random_state=args.seed + 10_000).reset_index(drop=True)
    sampled["original_sample_row_id"] = sampled["sample_row_id"].astype(int)
    sampled["sample_row_id"] = range(len(sampled))
    sampled.insert(
        2,
        "writing_condition",
        sampled["rewrite_type"].map(CONDITION_BY_REWRITE_TYPE),
    )

    if sampled["writing_condition"].isna().any():
        missing = sorted(sampled.loc[sampled["writing_condition"].isna(), "rewrite_type"].unique())
        raise ValueError(f"Missing condition mapping for rewrite_type values: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / args.output_name
    metadata_path = args.output_dir / args.metadata_name
    sampled.to_csv(output_path, index=False)

    metadata = {
        "input": str(args.input),
        "output": str(output_path),
        "seed": int(args.seed),
        "sentences_per_type": int(args.sentences_per_type),
        "total_sampled_sentences": int(len(sampled)),
        "condition_by_rewrite_type": CONDITION_BY_REWRITE_TYPE,
        "input_counts": {str(k): int(v) for k, v in counts_before.items()},
        "output_counts_by_rewrite_type": {
            str(k): int(v) for k, v in sampled["rewrite_type"].value_counts().sort_index().items()
        },
        "output_counts_by_writing_condition": {
            str(k): int(v)
            for k, v in sampled["writing_condition"].value_counts().sort_index().items()
        },
        "columns_written": list(sampled.columns),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Wrote {output_path}")
    print(f"Wrote {metadata_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
