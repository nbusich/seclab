#!/bin/bash
# Answer suite v3's pending LLM prompts with the Qwen GGUF on one V100 (32GB), via v100_run.sh.
# Submit from the repo root:
#   cd ~/seclab && git pull && sbatch scripts/explorer/v100_run.sbatch
# Watch:   squeue --me   and   tail -f suite3_llm.<jobid>.out
# Answers are copied to /home/usich.n/model_results/ when the run ends (done, failed, or out of time).

#SBATCH --job-name=suite3_llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=suite3_llm.%j.out
#SBATCH --error=suite3_llm.%j.out

module load cuda/12.8.0
nvidia-smi --query-gpu=name,memory.total --format=csv

cd "$SLURM_SUBMIT_DIR"   # sbatch runs a spooled copy of this file, so find the repo from where it was submitted

export NO_TMUX=1   # a batch job must not hand off to tmux: the job would end and take the run with it
export NP="${NP:-8}"
export GGUF="${GGUF:-/scratch/usich.n/models/Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
export DEST="${DEST:-/home/usich.n/model_results}"

bash scripts/explorer/v100_run.sh
