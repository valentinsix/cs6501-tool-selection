# Sourced by every job: conda env + caches. Never request a specific GPU type (group policy).
# gpu-mig QOS limits: 2 cpus, 30G memory, 1 gpu (a 24GB MIG slice) per job.
module load miniforge/26.9.4 >/dev/null 2>&1
source activate "$HOME/envs/toolsel" 2>/dev/null || conda activate "$HOME/envs/toolsel"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
if [ -z "${HF_TOKEN_PATH:-}" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
  export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f "$HOME/.openrouter_env" ] && source "$HOME/.openrouter_env"   # OPENROUTER_API_KEY (never in repo)
cd "${SLURM_SUBMIT_DIR:-$HOME/cs6501}"
mkdir -p logs
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} commit=$(git rev-parse --short HEAD 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
