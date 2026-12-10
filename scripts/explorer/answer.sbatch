#!/bin/bash
# Answer suite v3's pending LLM batches on Northeastern's Explorer cluster.
#
# Setup once (on a login node):
#   module load explorer anaconda3/2024.06 cuda/12.8.0
#   conda create --prefix=/projects/<your_group>/envs/vllm python=3.11 -y
#   source activate /projects/<your_group>/envs/vllm
#   pip install vllm
# Then copy the repo (or at least data/suite3/llm/pending + scripts/explorer) to the cluster and:
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct,REPO=$PWD scripts/explorer/answer.sbatch
# Re-run generate_suite3 locally after syncing data/suite3/llm/answers back.
#
# The gpu partition caps at 8h and 1 GPU. For more throughput, submit an array (see README) so each task
# takes a shard of the batch files.

#SBATCH --job-name=suite3_llm
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:1
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --output=suite3_llm.%A_%a.out
#SBATCH --error=suite3_llm.%A_%a.err

set -euo pipefail

module load explorer anaconda3/2024.06 cuda/12.8.0
source activate "${ENV_PREFIX:?set ENV_PREFIX to your conda env prefix, e.g. /projects/<group>/envs/vllm}"

: "${MODEL:?set MODEL to a Hugging Face model id or local path}"
: "${REPO:?set REPO to the repo checkout on the cluster}"

# keep the big model cache off the 75GB home quota
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
mkdir -p "$HF_HOME"

# with a job array (--array=0-3) each task answers a disjoint shard; without one, this task does all batches
SHARD_ARG=""
if [[ -n "${SLURM_ARRAY_TASK_COUNT:-}" ]]; then
  SHARD_ARG="--shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}"
fi

cd "$REPO"
python scripts/explorer/answer.py --model "$MODEL" $SHARD_ARG
