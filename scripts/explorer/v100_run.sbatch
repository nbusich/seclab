#!/bin/bash
# Answer suite v3's pending LLM prompts with the Qwen GGUF on one V100 (32GB), via v100_run.sh.
# Submit from the repo root:
#   cd /scratch/usich.n/code/seclab && git pull && sbatch scripts/explorer/v100_run.sbatch
# Watch:   squeue --me   and   tail -f suite3_llm.<jobid>.out
# Each batch's answers are written to /home/usich.n/model_results/ as soon as it finishes.

#SBATCH --job-name=suite3_llm
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=suite3_llm.%j.out
#SBATCH --error=suite3_llm.%j.out

module load cuda/12.8.0
nvidia-smi --query-gpu=name,memory.total --format=csv

# llama.cpp was built with the anaconda3/2024.06 module loaded and linked against its OpenSSL (3.3+); the system
# one in /lib64 is older. Load the module and append its lib dir to the search path (appended, so the CUDA
# module's libraries still win over anything anaconda ships). Override with CONDA_LIB=/some/lib.
module load explorer anaconda3/2024.06
CONDA_LIB="${CONDA_LIB:-$(dirname "$(dirname "$(type -P python3)")")/lib}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$CONDA_LIB"
echo "LD_LIBRARY_PATH += $CONDA_LIB"
grep -qa OPENSSL_3.4.0 "$CONDA_LIB/libssl.so.3" 2>/dev/null \
  || echo "WARNING: $CONDA_LIB/libssl.so.3 lacks OPENSSL_3.4.0; llama-server will likely fail (set CONDA_LIB)"

cd "$SLURM_SUBMIT_DIR"   # sbatch runs a spooled copy of this file, so find the repo from where it was submitted

export NO_TMUX=1   # a batch job must not hand off to tmux: the job would end and take the run with it
export NP="${NP:-8}"
export GGUF="${GGUF:-/scratch/usich.n/models/Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
export DEST="${DEST:-/home/usich.n/model_results}"

bash scripts/explorer/v100_run.sh
