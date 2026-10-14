from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Callable

import pandas as pd


DEFAULT_INPUT = Path(
    "/share/garg/arxiv_kaggle/multillm/data_raw/"
    "arxiv_2020_xyz_v2_cs._10000_fronthalf.parquet"
)
DEFAULT_OUTPUT_DIR = Path("/share/garg/arxiv_kaggle/multillm/adversarial_annotation")
DEFAULT_COLUMNS = ("rewrite_X", "rewrite_Z_332")


def build_sentence_splitter() -> Callable[[str], list[str]]:
    try:
        import spacy

        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")

        def split_with_spacy(text: str) -> list[str]:
            doc = nlp(text)
            return [clean_sentence(sent.text) for sent in doc.sents if clean_sentence(sent.text)]

        return split_with_spacy
    except Exception:
        boundary = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`$\\])")

        def split_with_regex(text: str) -> list[str]:
            return [clean_sentence(part) for part in boundary.split(text) if clean_sentence(part)]

        return split_with_regex


def clean_sentence(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def collect_sentences(
    df: pd.DataFrame,
    column: str,
    rewrite_type: str,
    split_sentences: Callable[[str], list[str]],
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for source_row_id, text in df[column].fillna("").astype(str).items():
        sentences = split_sentences(text)
        for sentence_index, sentence in enumerate(sentences):
            records.append(
                {
                    "rewrite_type": rewrite_type,
                    "source_row_id": int(source_row_id),
                    "rewrite_column": column,
                    "sentence_index": sentence_index,
                    "abstract_sentence_count": len(sentences),
                    "sentence": sentence,
                }
            )
    return pd.DataFrame.from_records(records)


def sample_by_type(
    sentence_df: pd.DataFrame,
    rewrite_type: str,
    n: int,
    seed: int,
) -> pd.DataFrame:
    subset = sentence_df[sentence_df["rewrite_type"] == rewrite_type]
    if len(subset) < n:
        raise ValueError(
            f"{rewrite_type} produced only {len(subset):,} sentences; "
            f"cannot sample {n:,} without replacement"
        )
    return subset.sample(n=n, replace=False, random_state=seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split rewrite_X and rewrite_Z_332 abstracts into sentences and "
            "sample an even sentence set for adversarial feature annotation."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--columns", nargs=2, default=list(DEFAULT_COLUMNS))
    parser.add_argument("--sentences-per-type", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261002)
    parser.add_argument(
        "--output-name",
        default="rewrite_X_rewrite_Z_332_sentence_sample_20000_seed20261002.csv",
    )
    parser.add_argument(
        "--metadata-name",
        default="rewrite_X_rewrite_Z_332_sentence_sample_20000_seed20261002_metadata.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = [str(args.input)] if not args.input.exists() else []
    if missing:
        raise FileNotFoundError(f"Missing input parquet: {missing[0]}")

    columns = list(args.columns)
    df = pd.read_parquet(args.input, columns=columns)
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Input parquet is missing requested columns: {missing_columns}")

    split_sentences = build_sentence_splitter()
    sentence_frames = [
        collect_sentences(df, column=column, rewrite_type=column, split_sentences=split_sentences)
        for column in columns
    ]
    all_sentences = pd.concat(sentence_frames, ignore_index=True)

    sampled = pd.concat(
        [
            sample_by_type(
                all_sentences,
                rewrite_type=column,
                n=args.sentences_per_type,
                seed=args.seed + offset,
            )
            for offset, column in enumerate(columns)
        ],
        ignore_index=True,
    )
    sampled = sampled.sample(frac=1, random_state=args.seed + 10_000).reset_index(drop=True)
    sampled.insert(0, "sample_row_id", range(len(sampled)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / args.output_name
    metadata_path = args.output_dir / args.metadata_name
    sampled.to_csv(output_path, index=False)

    metadata = {
        "input": str(args.input),
        "output": str(output_path),
        "columns": columns,
        "source_rows": int(len(df)),
        "sentences_per_type": int(args.sentences_per_type),
        "total_sampled_sentences": int(len(sampled)),
        "seed": int(args.seed),
        "sentence_counts_before_sampling": {
            column: int((all_sentences["rewrite_type"] == column).sum()) for column in columns
        },
        "sample_counts": {
            column: int((sampled["rewrite_type"] == column).sum()) for column in columns
        },
        "columns_written": list(sampled.columns),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"Wrote {output_path}")
    print(f"Wrote {metadata_path}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
