#!/usr/bin/env python3
"""Sample Codex-rewritten arXiv abstracts and recreate X/Z_332 rewrites with gpt-5.5.

The script mirrors the prompt chaining in
../iterative_prompt_rewrite_scale/strategy_private.py, but uses the local Codex
CLI as the prompt_model. Each stage is chunked and checkpointed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import textwrap
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd


ANALYSIS_DIR = Path(
    "/home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness"
)
SOURCE_PARQUET = Path(
    "/share/garg/arxiv_kaggle/multillm/data_raw/"
    "arxiv_2020_ai_cs._10000_fronthalf_120b_qwen_codex.parquet"
)
OUTPUT_PARQUET = Path(
    "/share/garg/arxiv_kaggle/multillm/data_raw/rewrite_2020_gpt.parquet"
)
OUTPUT_CSV = OUTPUT_PARQUET.with_suffix(".csv")

SAMPLE_PARQUET = ANALYSIS_DIR / "sample_100_codex_human_abstracts.parquet"
SAMPLE_CSV = ANALYSIS_DIR / "sample_100_codex_human_abstracts.csv"
SAMPLE_JSONL = ANALYSIS_DIR / "sample_100_codex_human_abstracts.jsonl"
WORKING_PARQUET = ANALYSIS_DIR / "rewrite_2020_gpt_with_stages.parquet"
SCHEMA_PATH = ANALYSIS_DIR / "codex_stage_output_schema.json"
RAW_DIR = ANALYSIS_DIR / "raw_stage_outputs"


OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "source_index": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["source_index", "text"],
            },
        }
    },
    "required": ["items"],
}


# Stage prompt contexts (rewrite_X steps 1-3, rewrite_Z_332 steps 1-4) live in
# gpt55_strategy_private.py (kept local, not on GitHub).
X1_CONTEXT = X2_CONTEXT = X3_CONTEXT = None
Z1_CONTEXT = Z2_CONTEXT = Z3_CONTEXT = Z4_CONTEXT = None

try:
    from gpt55_strategy_private import *
except ImportError:
    pass


def ensure_dirs() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not SCHEMA_PATH.exists():
        SCHEMA_PATH.write_text(json.dumps(OUTPUT_SCHEMA, indent=2) + "\n")


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def sample_abstracts(seed: int, force: bool = False) -> pd.DataFrame:
    if SAMPLE_PARQUET.exists() and not force:
        return pd.read_parquet(SAMPLE_PARQUET)

    df = pd.read_parquet(SOURCE_PARQUET)
    codex_df = df[df["Codex"].notna()].copy()
    if len(codex_df) < 100:
        raise ValueError(f"Need 100 Codex rows, found {len(codex_df)}")

    sample = codex_df.sample(n=100, random_state=seed).copy()
    sample.insert(0, "source_index", sample.index.astype(int))
    sample = sample[["source_index", "human_abstract"]].reset_index(drop=True)

    sample.to_parquet(SAMPLE_PARQUET, index=False)
    sample.to_csv(SAMPLE_CSV, index=False)
    write_jsonl(SAMPLE_JSONL, sample.to_dict(orient="records"))
    return sample


def clean_latex_delimiters(text: str) -> str:
    cleaned = re.sub(r"\\\(", "", text)
    cleaned = re.sub(r"\\\)", "", cleaned)
    cleaned = re.sub(r"\\\[", "", cleaned)
    cleaned = re.sub(r"\\\]", "", cleaned)
    return cleaned


def strip_latex_that_slipped(text: str) -> str:
    text = re.sub(r"\\[\(\[](.*?)\\[\)\]]", lambda m: m.group(1), text, flags=re.DOTALL)
    text = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", text)
    return text


def sentence_splitter() -> Callable[[str], list[str]]:
    try:
        import spacy

        nlp = spacy.load("en_core_web_lg", disable=["ner", "parser"])
        nlp.enable_pipe("senter")

        def split_spacy(text: str) -> list[str]:
            return [sent.text.strip() for sent in nlp(text).sents if sent.text.strip()]

        return split_spacy
    except Exception:
        sentence_re = re.compile(r"(?<=[.!?])\s+")

        def split_regex(text: str) -> list[str]:
            return [part.strip() for part in sentence_re.split(text) if part.strip()]

        return split_regex


def chunked(records: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    return [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]


def parse_model_output(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(raw[start : end + 1])


def validate_items(
    payload: dict[str, Any], expected_indices: set[int], stage_name: str, raw_path: Path
) -> list[dict[str, Any]]:
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{stage_name}: output has no items list: {raw_path}")

    seen: set[int] = set()
    cleaned: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{stage_name}: non-object item in {raw_path}")
        idx = int(item["source_index"])
        text = str(item["text"]).strip()
        if not text:
            raise ValueError(f"{stage_name}: empty text for source_index={idx}")
        if idx in seen:
            raise ValueError(f"{stage_name}: duplicate source_index={idx}")
        seen.add(idx)
        cleaned.append({"source_index": idx, "text": text})

    if seen != expected_indices:
        missing = sorted(expected_indices - seen)
        extra = sorted(seen - expected_indices)
        raise ValueError(
            f"{stage_name}: index mismatch for {raw_path}; missing={missing}, extra={extra}"
        )
    return cleaned


def stage_prompt(
    stage_name: str,
    agent_name: str,
    context: str,
    records: list[dict[str, Any]],
    item_renderer: Callable[[dict[str, Any]], dict[str, Any]],
) -> str:
    payload = [item_renderer(record) for record in records]
    return textwrap.dedent(
        f"""
        You are {agent_name}, one subagent in a sequential scientific-abstract rewrite pipeline.
        Apply the stage instructions independently to each JSON item below.

        Stage name: {stage_name}

        The source strategy called prompt_model(context, prompt). For this batch, use this exact context:
        {context.strip()}

        Return one output string per input item. Preserve each source_index exactly. Do not skip,
        merge, reorder, or invent source_index values. Put only the stage output in each "text"
        field, with no commentary about the task.

        Input JSON:
        {json.dumps(payload, ensure_ascii=False, indent=2)}
        """
    ).strip()


def call_codex(
    prompt: str,
    raw_path: Path,
    model: str,
    reasoning_effort: str,
    timeout: int,
) -> None:
    cmd = [
        "codex",
        "exec",
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "--ephemeral",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--output-schema",
        str(SCHEMA_PATH),
        "--output-last-message",
        str(raw_path),
        "-",
    ]
    started = time.time()
    result = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        cwd=str(ANALYSIS_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    log_path = raw_path.with_suffix(".log")
    log_path.write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(
            f"codex exec failed for {raw_path.name} after {time.time() - started:.1f}s; "
            f"see {log_path}"
        )
    if not raw_path.exists():
        raise RuntimeError(f"codex exec did not write {raw_path}; see {log_path}")


def run_stage(
    records: list[dict[str, Any]],
    stage_name: str,
    output_field: str,
    agent_name: str,
    context: str,
    item_renderer: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    reasoning_effort: str,
    chunk_size: int,
    workers: int,
    timeout: int,
    force: bool,
) -> list[dict[str, Any]]:
    stage_dir = RAW_DIR / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    chunks = chunked(records, chunk_size)

    def run_one(chunk_index: int, chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
        raw_path = stage_dir / f"chunk_{chunk_index:03d}.json"
        expected = {int(record["source_index"]) for record in chunk}
        if raw_path.exists() and not force:
            return validate_items(parse_model_output(raw_path), expected, stage_name, raw_path)

        prompt = stage_prompt(stage_name, agent_name, context, chunk, item_renderer)
        call_codex(prompt, raw_path, model, reasoning_effort, timeout)
        return validate_items(parse_model_output(raw_path), expected, stage_name, raw_path)

    outputs_by_index: dict[int, str] = {}
    if workers == 1:
        for i, chunk in enumerate(chunks):
            print(f"[{stage_name}] chunk {i + 1}/{len(chunks)}", flush=True)
            for item in run_one(i, chunk):
                outputs_by_index[item["source_index"]] = item["text"]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(run_one, i, chunk): i for i, chunk in enumerate(chunks)
            }
            for future in concurrent.futures.as_completed(futures):
                i = futures[future]
                print(f"[{stage_name}] finished chunk {i + 1}/{len(chunks)}", flush=True)
                for item in future.result():
                    outputs_by_index[item["source_index"]] = item["text"]

    updated: list[dict[str, Any]] = []
    for record in records:
        idx = int(record["source_index"])
        if idx not in outputs_by_index:
            raise ValueError(f"{stage_name}: missing output for source_index={idx}")
        merged = dict(record)
        merged[output_field] = outputs_by_index[idx]
        updated.append(merged)

    stage_jsonl = ANALYSIS_DIR / f"{stage_name}.jsonl"
    write_jsonl(
        stage_jsonl,
        [
            {"source_index": record["source_index"], output_field: record[output_field]}
            for record in updated
        ],
    )
    pd.DataFrame(updated).to_parquet(WORKING_PARQUET, index=False)
    return updated


def make_numbered_sentences(text: str, split: Callable[[str], list[str]]) -> str:
    cleaned = clean_latex_delimiters(text)
    sentences = [s.strip() for s in split(cleaned) if s.strip()]
    return "\n".join(f"{i + 1}. {sentence}" for i, sentence in enumerate(sentences))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=332)
    parser.add_argument("--chunk-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--force-sample", action="store_true")
    parser.add_argument("--force-stages", action="store_true")
    parser.add_argument("--sample-only", action="store_true")
    args = parser.parse_args()

    if any(c is None for c in (X1_CONTEXT, X2_CONTEXT, X3_CONTEXT,
                               Z1_CONTEXT, Z2_CONTEXT, Z3_CONTEXT, Z4_CONTEXT)):
        raise RuntimeError("stage contexts missing: gpt55_strategy_private.py is kept local, not on GitHub")

    ensure_dirs()
    sample = sample_abstracts(seed=args.seed, force=args.force_sample)
    print(f"Sample rows: {len(sample)} from {SOURCE_PARQUET}", flush=True)
    if args.sample_only:
        return

    records = sample.to_dict(orient="records")
    split = sentence_splitter()

    records = run_stage(
        records,
        stage_name="rewrite_X_step1",
        output_field="rewrite_X_step1",
        agent_name="Subagent A",
        context=X1_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": f"Here is the text: {r['human_abstract']}",
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    records = run_stage(
        records,
        stage_name="rewrite_X_step2",
        output_field="rewrite_X_step2",
        agent_name="Subagent B",
        context=X2_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": f"Here is the writing: {r['rewrite_X_step1']}",
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    records = run_stage(
        records,
        stage_name="rewrite_X_step3",
        output_field="rewrite_X_gpt",
        agent_name="Subagent C",
        context=X3_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": f"Here is the writing: {r['rewrite_X_step2']}",
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    records = run_stage(
        records,
        stage_name="rewrite_Z_332_step1",
        output_field="rewrite_Z_332_step1",
        agent_name="Subagent D",
        context=Z1_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": f"Sentences:\n{make_numbered_sentences(r['rewrite_X_gpt'], split)}",
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    records = run_stage(
        records,
        stage_name="rewrite_Z_332_step2",
        output_field="rewrite_Z_332_step2",
        agent_name="Subagent E",
        context=Z2_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": f"Sentences:\n{r['rewrite_Z_332_step1']}",
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    records = run_stage(
        records,
        stage_name="rewrite_Z_332_step3",
        output_field="rewrite_Z_332_step3",
        agent_name="Subagent F",
        context=Z3_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": (
                "DRAFT:\n"
                f"{r['rewrite_Z_332_step2']}\n\n"
                "ORIGINAL:\n"
                f"{clean_latex_delimiters(r['rewrite_X_gpt'])}"
            ),
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    records = run_stage(
        records,
        stage_name="rewrite_Z_332_step4",
        output_field="rewrite_Z_332_gpt",
        agent_name="Subagent G",
        context=Z4_CONTEXT,
        item_renderer=lambda r: {
            "source_index": int(r["source_index"]),
            "prompt": f"Abstract:\n{r['rewrite_Z_332_step3']}",
        },
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        chunk_size=args.chunk_size,
        workers=args.workers,
        timeout=args.timeout,
        force=args.force_stages,
    )

    for record in records:
        record["rewrite_Z_332_gpt"] = strip_latex_that_slipped(record["rewrite_Z_332_gpt"])

    full_df = pd.DataFrame(records)
    full_df.to_parquet(WORKING_PARQUET, index=False)

    final_df = full_df[["human_abstract", "rewrite_X_gpt", "rewrite_Z_332_gpt"]].copy()
    final_df.to_parquet(OUTPUT_PARQUET, index=False)
    final_df.to_csv(OUTPUT_CSV, index=False)

    print(f"Wrote {OUTPUT_PARQUET} with shape {final_df.shape}", flush=True)
    print(f"Wrote {OUTPUT_CSV} with shape {final_df.shape}", flush=True)
    print(f"Stage audit file: {WORKING_PARQUET}", flush=True)


if __name__ == "__main__":
    main()
