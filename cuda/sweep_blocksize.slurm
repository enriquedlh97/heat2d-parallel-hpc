#!/bin/bash
#SBATCH --job-name=heat-cuda-blocksize
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=cuda_blocksize_%j.out
#SBATCH --error=cuda_blocksize_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

CUDA_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
BUILD_DIR="$CUDA_DIR/build"
RESULTS_DIR="$CUDA_DIR/results"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
cd "$CUDA_DIR"

CSV="$RESULTS_DIR/blocksize.csv"
: > "$CSV"
echo "block,trial,seconds" >> "$CSV"

NTRIALS=3
N=2048
NITER=500

echo "=== nvidia-smi ==="
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader,nounits
echo ""

for BLOCK in 8 16 32; do
    BIN="$BUILD_DIR/heat_cuda_tiled_b${BLOCK}"
    echo "=== Build BLOCK=$BLOCK ==="
    nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -DBLOCK=${BLOCK} \
         -o "$BIN" "$CUDA_DIR/heat_cuda_tiled.cu"
    echo "Built: $BIN"

    for TR in $(seq 1 $NTRIALS); do
        OUT="$BUILD_DIR/cuda_tiled_b${BLOCK}_${N}_${NITER}_t${TR}.bin"
        echo "--- BLOCK=$BLOCK trial=$TR ---"
        LOG=$("$BIN" --N $N --niter $NITER --output "$OUT")
        echo "$LOG"
        TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
        SEC=$(echo "$TIMING_LINE" | awk -F, '{print $6}')
        echo "$BLOCK,$TR,$SEC" >> "$CSV"
    done
done

echo ""
echo "=== Done. Sweep CSV at $CSV ==="
cat "$CSV"

echo ""
echo "=== Summary ==="
awk -F, 'NR>1 {b="BLOCK="$1; s[b]+=$3; n[b]++}
         END { for (k in s) printf "%-12s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$CSV"
