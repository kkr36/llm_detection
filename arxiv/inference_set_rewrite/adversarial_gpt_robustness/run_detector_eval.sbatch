#!/bin/bash
#SBATCH --job-name=gpt55_rewrite_eval
#SBATCH --account=garg
#SBATCH --partition=default_partition
#SBATCH --constraint=ampere
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness/slurm_logs/detector_eval_%j.out

set -euo pipefail

export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p /home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness/slurm_logs
cd /home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning

/home/kkr36/.conda/envs/llm_embeddings/bin/python \
  /home/kkr36/llm_detection/arxiv/inference_set_rewrite/adversarial_gpt_robustness/evaluate_gpt_rewrite_detectors.py
