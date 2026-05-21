#!/bin/bash
#SBATCH --job-name=heat-cuda-profile
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=cuda_profile_%j.out
#SBATCH --error=cuda_profile_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

CUDA_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$CUDA_DIR/.." && pwd)"
BUILD_DIR="$CUDA_DIR/build"
PROFILE_DIR="$PROJECT_DIR/report/profiling"
mkdir -p "$PROFILE_DIR"
cd "$CUDA_DIR"

# Per-job TMPDIR so ncu's lock file at /tmp/nsight-compute-lock does not
# collide with another tenant's profile session on the same compute node.
NCU_TMP="$BUILD_DIR/ncu_tmp_${SLURM_JOB_ID:-test}"
mkdir -p "$NCU_TMP"
export TMPDIR="$NCU_TMP"
trap 'rm -rf "$NCU_TMP"' EXIT

BIN="$BUILD_DIR/heat_cuda_tiled"
[ -x "$BIN" ] || nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -DBLOCK=16 -o "$BIN" "$CUDA_DIR/heat_cuda_tiled.cu"

OUT_BIN="$BUILD_DIR/cuda_tiled_profile.bin"
NCU_REPORT="$PROFILE_DIR/cuda_tiled_ncu_${SLURM_JOB_ID:-test}"

echo "=== nvidia-smi ==="
nvidia-smi
echo ""
echo "=== ncu --version ==="
ncu --version | head -3
echo ""

# niter=50 instead of 500 because ncu instrumentation is slow.
echo "=== Nsight Compute (sections: MemoryWorkloadAnalysis, ComputeWorkloadAnalysis, Occupancy, LaunchStats) ==="
ncu \
    --set full \
    --section MemoryWorkloadAnalysis \
    --section ComputeWorkloadAnalysis \
    --section Occupancy \
    --section LaunchStats \
    --target-processes all \
    --replay-mode kernel \
    --launch-skip 5 \
    --launch-count 3 \
    --export "$NCU_REPORT" \
    --force-overwrite \
    "$BIN" --N 2048 --niter 50 --output "$OUT_BIN"

echo ""
echo "=== Summary printout (parsed from ncu) ==="
ncu --import "${NCU_REPORT}.ncu-rep" \
    --csv \
    --print-metric-instances none \
    --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
lts__t_sectors_srcunit_tex_op_read_lookup_hit_rate.pct,\
gpu__time_duration.avg \
    | tee "$PROFILE_DIR/cuda_tiled_summary_${SLURM_JOB_ID:-test}.csv"

echo ""
echo "=== Report file written to: ${NCU_REPORT}.ncu-rep ==="
