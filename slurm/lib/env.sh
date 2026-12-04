# The environment every job shares: venvs and caches on $SCRATCH, the CUDA 13 compatibility driver, Hugging Face offline, and mini-swe-agent's Singularity through local SIF files.
QUANTCODER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
QUANTCODER_SCRATCH=$SCRATCH/quantcoder
VENVS=$QUANTCODER_SCRATCH/venvs
export PATH=$HOME/.local/bin:$PATH
export UV_CACHE_DIR=$QUANTCODER_SCRATCH/uv_cache
export HF_HOME=$QUANTCODER_SCRATCH/huggingface
export LD_LIBRARY_PATH=$QUANTCODER_SCRATCH/cuda_compat/usr/local/cuda-13.0/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LITELLM_LOCAL_MODEL_COST_MAP=True
export VLLM_NO_USAGE_STATS=1
export SINGULARITY_CACHEDIR=$QUANTCODER_SCRATCH/singularity/cache
export SINGULARITY_TMPDIR=$QUANTCODER_SCRATCH/singularity/tmp
export SWE_BENCH_SIF_DIR=$QUANTCODER_SCRATCH/swe_bench_images
export MSWEA_SINGULARITY_EXECUTABLE=$QUANTCODER_DIR/slurm/lib/singularity_local_sif.sh
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
cd "$QUANTCODER_DIR"
