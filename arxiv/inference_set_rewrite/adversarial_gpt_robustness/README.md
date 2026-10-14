# GPT-5.5 rewrite robustness run

This folder contains the reproducible sampling and stage runner for recreating
`rewrite_X` and `rewrite_Z_332` on a 100-row sample from the 2,500 rows where
the source parquet's `Codex` column is populated.

Run command used:

```bash
python /home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness/run_gpt55_rewrites.py --chunk-size 25 --workers 2 --timeout 1800
```

Key details:

- Source: `/share/garg/arxiv_kaggle/multillm/data_raw/arxiv_2020_ai_cs._10000_fronthalf_120b_qwen_codex.parquet`
- Sample seed: `332`
- Model: `gpt-5.5`
- Output parquet: `/share/garg/arxiv_kaggle/multillm/data_raw/rewrite_2020_gpt.parquet`
- Output CSV: `/share/garg/arxiv_kaggle/multillm/data_raw/rewrite_2020_gpt.csv`
- Full stage audit parquet: `rewrite_2020_gpt_with_stages.parquet`
- Raw structured stage checkpoints: `raw_stage_outputs/`
- Stage prompt contexts live in `gpt55_strategy_private.py` (kept local, gitignored via `*strategy_private.py`); `run_gpt55_rewrites.py` raises if it is missing
