#!/bin/bash
#SBATCH --job-name=heat-cuda-nsys
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=cuda_nsys_%j.out
#SBATCH --error=cuda_nsys_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

CUDA_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$CUDA_DIR/.." && pwd)"
BUILD_DIR="$CUDA_DIR/build"
PROFILE_DIR="$PROJECT_DIR/report/profiling"
mkdir -p "$PROFILE_DIR"
cd "$CUDA_DIR"

# Per-job TMPDIR (same pattern as cuda/profile.slurm) so nsys lock files
# do not collide on shared compute nodes.
NSYS_TMP="$BUILD_DIR/nsys_tmp_${SLURM_JOB_ID:-test}"
mkdir -p "$NSYS_TMP"
export TMPDIR="$NSYS_TMP"
trap 'rm -rf "$NSYS_TMP"' EXIT

BIN="$BUILD_DIR/heat_cuda_tiled"
[ -x "$BIN" ] || nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -DBLOCK=16 -o "$BIN" "$CUDA_DIR/heat_cuda_tiled.cu"

OUT_BIN="$BUILD_DIR/cuda_tiled_nsys.bin"
NSYS_REPORT="$PROFILE_DIR/cuda_tiled_nsys_${SLURM_JOB_ID:-test}"
NSYS_SUMMARY="$PROFILE_DIR/cuda_tiled_nsys_summary_${SLURM_JOB_ID:-test}.txt"

echo "=== nvidia-smi ==="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader,nounits
echo ""
echo "=== nsys --version ==="
nsys --version 2>&1 | awk 'NR<=3 {print} NR==3 {exit}'
echo ""

echo "=== Nsight Systems profile (N=2048, niter=500) ==="
nsys profile \
    --trace=cuda,nvtx,osrt \
    --stats=false \
    --force-overwrite=true \
    -o "$NSYS_REPORT" \
    "$BIN" --N 2048 --niter 500 --output "$OUT_BIN"

echo ""
echo "=== Stats summaries (parsed from the report) ==="
# Single nsys stats call producing all four reports. --force-export=true
# avoids stale-cache issues if the SQLite export is reused.
{
    echo "# Generated $(date -u '+%Y-%m-%dT%H:%M:%SZ') from ${NSYS_REPORT}.nsys-rep"
    echo
    nsys stats --force-export=true \
        --report cuda_gpu_kern_sum \
        --report cuda_gpu_mem_time_sum \
        --report cuda_gpu_mem_size_sum \
        --report cuda_api_sum \
        "${NSYS_REPORT}.nsys-rep"
} | tee "$NSYS_SUMMARY"

echo ""
echo "=== Outputs ==="
echo "report file:    ${NSYS_REPORT}.nsys-rep"
echo "text summary:   $NSYS_SUMMARY"
