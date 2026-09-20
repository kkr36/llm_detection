#!/bin/bash
#SBATCH --job-name=lda_human_X_Z332
#SBATCH --account=garg
#SBATCH --partition=default_partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/home/kkr36/llm_detection/arxiv/separation/adv_scatter/logs/lda_hxz332_%j.out

set -e
export MPLBACKEND=Agg

PY=/home/kkr36/.conda/envs/llm_embeddings/bin/python
cd /home/kkr36/llm_detection/arxiv/separation/adv_scatter

echo "=== $(hostname) | $(date) ==="
$PY run_lda_human_X_Z332.py
