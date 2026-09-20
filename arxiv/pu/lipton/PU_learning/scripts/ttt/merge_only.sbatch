#!/bin/bash
# CPU-only trailing job: merge the per-task samples/metrics CSVs (from a none job +
# an online array, see run_z332_permutation.sh) and (re)draw the figures. No GPU needed --
# merge_ttt_curves.py / plot_ttt_curves.py are pure pandas/matplotlib.
#
#SBATCH --job-name=merge_ttt_perm
#SBATCH --account=garg
#SBATCH --partition=default_partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning/ttt_logging/logs/merge_ttt_perm_%j.out

set -e
export MPLBACKEND=Agg
PY=/home/kkr36/.conda/envs/llm_embeddings/bin/python
cd /home/kkr36/llm_detection/arxiv/pu/lipton/PU_learning

echo "=== merging + plotting TTT_GRAN=${TTT_GRAN} -> ${TTT_FIGDIR} ==="
$PY -u merge_ttt_curves.py
if [ "${TTT_Z332_ONLY:-0}" = "1" ]; then
  echo "=== plotting z332_only source=${TTT_Z332_ONLY_SOURCE:-Z} for ${TTT_GRAN} ==="
  $PY -u scripts/ttt/plot_z332_z_only.py single "$TTT_GRAN" "$TTT_FIGDIR" "${TTT_Z332_ONLY_SOURCE:-Z}"
fi
echo "=== done ==="
