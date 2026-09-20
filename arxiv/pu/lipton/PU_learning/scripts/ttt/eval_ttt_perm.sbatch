#!/bin/bash
# Array-chunked TTT permutation eval: one array task = one (detector_seed, perm_chunk) pair,
# running one TTT mode selected by TTT_ARRAY_MODE (default: online). `online` is the expensive mode (each permutation is a full
# adaptation pass), so it's spread across many single-GPU array tasks instead of one monolith;
# `none` mode can use the same array wrapper so detector/perm chunks stay independent;
# see scripts/ttt/run_z332_permutation.sh, which submits none + online arrays plus a trailing merge job.
#
# Task id decoding (NCHUNKS/CHUNK_SIZE/N_PERMS set by the submitting script via --export):
#   detector = SLURM_ARRAY_TASK_ID / NCHUNKS ; chunk = SLURM_ARRAY_TASK_ID % NCHUNKS
#   perms [chunk*CHUNK_SIZE, min((chunk+1)*CHUNK_SIZE, N_PERMS) - 1] for that detector.
# Each task writes its own TTT_FILE_SUFFIX-suffixed CSV (see eval_TEDn_X_rewrite_Z_ttt.py), so
# tasks never clobber each other; the trailing merge job's glob picks up all of them.
#
#SBATCH --job-name=eval_PN_TTT_perm
#SBATCH --account=garg
#SBATCH --partition=default_partition
#SBATCH --constraint=gpu-high|a5000|a5500
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --output=/home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning/ttt_logging/logs/eval_PN_TTT_perm_%A_%a.out

set -e
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
PY=/home/kkr36/.conda/envs/llm_embeddings/bin/python
cd /home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning
mkdir -p ttt_logging/logs

: "${NCHUNKS:?NCHUNKS must be exported}"
: "${CHUNK_SIZE:?CHUNK_SIZE must be exported}"
: "${N_PERMS:?N_PERMS must be exported}"

tid=$SLURM_ARRAY_TASK_ID
detector=$(( tid / NCHUNKS ))
chunk=$(( tid % NCHUNKS ))
perm_start=$(( chunk * CHUNK_SIZE ))
perm_end=$(( perm_start + CHUNK_SIZE - 1 ))
if [ "$perm_end" -ge "$N_PERMS" ]; then perm_end=$(( N_PERMS - 1 )); fi
if [ "$perm_start" -gt "$perm_end" ]; then
    echo "task $tid: perm_start=$perm_start > perm_end=$perm_end (out of range for N_PERMS=$N_PERMS) -- nothing to do"
    exit 0
fi

export TTT_DETECTOR_SEEDS=$detector
export TTT_PERM_SEEDS=${perm_start}-${perm_end}
export TTT_MODE=${TTT_ARRAY_MODE:-online}
export TTT_FILE_SUFFIX=_d${detector}_c${chunk}
# Cut I/O for the large permutation sweep: text isn't needed to build the curves/CI, and the
# per-run .npz prediction dumps aren't consumed by anything downstream.
export TTT_SAVE_TEXT=${TTT_SAVE_TEXT:-0}
export TTT_SAVE_NPZ=${TTT_SAVE_NPZ:-0}

echo "=== task $tid | mode=$TTT_MODE | node $(hostname) | $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) | detector=$detector perms=${perm_start}-${perm_end} ==="
$PY -u eval_TEDn_X_rewrite_Z_ttt.py
echo "=== task $tid done ==="
