#!/bin/bash
# Answer suite v3's pending LLM prompts with the Qwen GGUF on one V100 (32GB), via v100_run.sh.
# Submit from the repo root:
#   cd /scratch/usich.n/code/seclab && git pull && sbatch scripts/explorer/v100_run.sbatch
# Watch:   squeue --me   and   tail -f suite3_llm.<jobid>.out
# Each batch's answers are written to /home/usich.n/model_results/ as soon as it finishes; copy them into
# data/suite3/llm/answers/ locally and re-run generate_suite3 to build what is done and re-queue the rest.

#SBATCH --job-name=suite3_llm
#SBATCH --partition=gpu          # gpu-short caps jobs at 2 h; gpu allows the 3 h below
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=suite3_llm.%j.out
#SBATCH --error=suite3_llm.%j.out

module load explorer anaconda3/2024.06
module load cuda/12.8.0
nvidia-smi --query-gpu=name,memory.total --format=csv

# llama.cpp was built on a CPU node against its OpenSSL 3.5; the V100 nodes ship an older one. Copies of an
# OpenSSL >= 3.4 libssl/libcrypto in SSL_LIB (shared home) are loaded first, so no rebuild is needed. On the
# CPU node (or any node whose `grep -ac OPENSSL_3.4.0 /usr/lib64/libssl.so.3` is > 0):
#   mkdir -p ~/llama.cpp/ssl-libs && cp -L /usr/lib64/libssl.so.3 /usr/lib64/libcrypto.so.3 ~/llama.cpp/ssl-libs/
SSL_LIB="${SSL_LIB:-$HOME/llama.cpp/ssl-libs}"
[[ -d "$SSL_LIB" ]] && export LD_LIBRARY_PATH="$SSL_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LS="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
if ldd "$LS" "$(dirname "$LS")"/*.so* 2>&1 | grep -E "not found"; then
  echo "ERROR: llama-server cannot load on $(hostname) (missing libraries above)"; exit 1
fi

cd "$SLURM_SUBMIT_DIR"   # sbatch runs a spooled copy of this file, so find the repo from where it was submitted

export NO_TMUX=1   # a batch job must not hand off to tmux: the job would end and take the run with it
export NP="${NP:-16}"   # v100_run.sh falls back to a smaller KV cache, then NP=8, if 16 slots do not fit
export GGUF="${GGUF:-/scratch/usich.n/models/Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf}"
export LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
export DEST="${DEST:-/home/usich.n/model_results}"

bash scripts/explorer/v100_run.sh
