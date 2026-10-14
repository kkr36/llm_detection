#!/bin/bash
# Train PNU detectors on the 8 Codex<->LLM pairs, as a Slurm job array.
# This is the Codex analogue of scripts/pnu/run_arxiv_llm.py.
#
# 4 existing LLMs x 2 directions (LLM|Codex and Codex|LLM) x 5 seeds = 40 tasks.
# Codex data comes from the codex parquet via train_PU_one_year.py --codex
# (helper.py::get_PNU_dataset now threads codex through to
# data_helper/IMDb_PNU.py::read_arxiv_split_llm_PNU, which already recognizes
# "Codex" as a valid llm_cols entry when codex=True).
#
# Models land in the same tree prepare_heatmap_pnu.py already globs
# (llm_type_(.+)\|(.+)_(\d+)):
#   /share/garg/arxiv_kaggle/PNU_llm/PNU_flip/llm_type_{llm1}|{llm2}_{seed}/llm_type_{llm1}|{llm2}_3/PNU_*.pt
#
# Launch from the PU_learning root:
#   mkdir -p /share/garg/arxiv_kaggle/pnu_codex_logs
#   sbatch scripts/pnu/run_arxiv_llm_codex.sbatch
#
#SBATCH --job-name=pnu_codex
#SBATCH --account=garg
#SBATCH --partition=default_partition
#SBATCH --constraint=gpu-high|a5000|a5500
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --array=0-39%10
#SBATCH --output=/share/garg/arxiv_kaggle/pnu_codex_logs/pnu_codex_%A_%a.out

set -e
export TOKENIZERS_PARALLELISM=false
PY=/home/kkr36/.conda/envs/llm_embeddings/bin/python
cd /home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning
mkdir -p /share/garg/arxiv_kaggle/pnu_codex_logs

EPOCHS=3
LR=0.00001
YEAR=2020
ALPHA=0.5

# --- enumerate (llm1, llm2) pairs: 4 LLMs x 2 directions, indexed by array task id / 5 ---
llm1s=(Qwen Gemini_3_Preview GPT_OSS_120b Llama_3.3_70b_Instruct Codex Codex Codex Codex)
llm2s=(Codex Codex Codex Codex Qwen Gemini_3_Preview GPT_OSS_120b Llama_3.3_70b_Instruct)
seeds=(0 1 2 3 4)

tid=$SLURM_ARRAY_TASK_ID
llm1=${llm1s[$((tid / 5))]}
llm2=${llm2s[$((tid / 5))]}
seed=${seeds[$((tid % 5))]}

llm="llm_type_${llm1}|${llm2}"
LOGDIR="/share/garg/arxiv_kaggle/PNU_llm/PNU_flip/${llm}_${seed}"

echo "=== task $tid | node $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader) ==="
echo "=== PNU ${llm1}|${llm2} seed=${seed} alpha=${ALPHA} -> ${LOGDIR} ==="

# idempotent: skip if a model already exists (safe under --requeue / reruns)
if ls "${LOGDIR}/${llm}_${EPOCHS}/"*.pt >/dev/null 2>&1; then
  echo "model already present -> skipping"
  exit 0
fi

$PY train_PU_one_year.py \
  --lr=${LR} --momentum=0 \
  --data-type="${llm}" --codex \
  --train-method=PNU --net-type='DistilBert' --epochs=${EPOCHS} \
  --optimizer=AdamW --alpha=${ALPHA} --beta=.6 --year=${YEAR} \
  --log-dir="${LOGDIR}" --seed=${seed} --clean --flip

echo "=== task $tid done ==="
