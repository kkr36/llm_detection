#!/bin/bash
#SBATCH --job-name=embed_adv_scatter
#SBATCH --account=garg
#SBATCH --partition=default_partition
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/home/kkr36/llm_detection/arxiv/separation/adv_scatter/logs/embed_%j.out

set -e
export TOKENIZERS_PARALLELISM=false

PY=/home/kkr36/.conda/envs/llm_embeddings/bin/python
cd /home/kkr36/llm_detection/arxiv/separation/adv_scatter

echo "=== $(hostname) | $(date) ==="
$PY embed_sentences_adv_scatter.py
