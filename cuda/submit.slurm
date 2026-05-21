#!/bin/bash
#SBATCH --job-name=heat-cuda
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=cuda_%j.out
#SBATCH --error=cuda_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

CUDA_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$CUDA_DIR/.." && pwd)"
COMMON_DIR="$PROJECT_DIR/common"
BUILD_DIR="$CUDA_DIR/build"
RESULTS_DIR="$CUDA_DIR/results"
cd "$CUDA_DIR"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
echo "CUDA_DIR=$CUDA_DIR"
echo "PROJECT_DIR=$PROJECT_DIR"

BIN_NAIVE="$BUILD_DIR/heat_cuda_naive"
BIN_TILED="$BUILD_DIR/heat_cuda_tiled"
TIMINGS="$RESULTS_DIR/timings.csv"
HWINFO="$RESULTS_DIR/hardware.txt"

NTRIALS=3

echo "=== Hardware info ==="
{
    echo "# collected $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname)"
    echo "# --- uname -a ---"
    uname -a
    echo "# --- lscpu ---"
    lscpu
    echo "# --- free -h ---"
    free -h
    echo "# --- nvidia-smi ---"
    nvidia-smi || echo "(nvidia-smi unavailable)"
    echo "# --- nvcc --version ---"
    nvcc --version 2>&1 | head -5
    echo "# --- g++ --version ---"
    g++ --version | head -1
    echo "# --- #SBATCH directives (verbatim from this script) ---"
    grep '^#SBATCH' "$0" || echo "(no SBATCH lines)"
    echo "# --- SLURM env ---"
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
    echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-unset}"
    echo "SLURM_JOB_GRES=${SLURM_JOB_GRES:-unset}"
    echo "SLURM_NNODES=${SLURM_NNODES:-unset}"
    echo "SLURM_NTASKS=${SLURM_NTASKS:-unset}"
    echo "# --- scontrol job info (sole-tenancy check) ---"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -E 'OverSubscribe|NumCPUs|NumNodes|Shared' || echo "(scontrol unavailable)"
    fi
    echo "# --- git revision ---"
    (cd "$PROJECT_DIR" && git rev-parse HEAD 2>/dev/null) || echo "(not a git checkout)"
    (cd "$PROJECT_DIR" && git status --porcelain 2>/dev/null | head -20) || true
    echo "# --- build flags ---"
    echo "nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89"
} > "$HWINFO"
echo "Written: $HWINFO"

# Fat binary so the same build runs on Ada (sm_89) and Ampere (sm_86).
echo "=== Build ==="
nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -o "$BIN_NAIVE" "$CUDA_DIR/heat_cuda_naive.cu"
nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -DBLOCK=16 -o "$BIN_TILED" "$CUDA_DIR/heat_cuda_tiled.cu"
echo "Built: $BIN_NAIVE"
echo "Built: $BIN_TILED"

NCHK=128
NITER_CHK=500
echo "=== Correctness check (N=$NCHK, niter=$NITER_CHK) ==="
REF="$BUILD_DIR/reference_${NCHK}_${NITER_CHK}.bin"
python "$COMMON_DIR/reference.py" --N $NCHK --niter $NITER_CHK --output "$REF"

CAND_NAIVE="$BUILD_DIR/cuda_naive_${NCHK}_${NITER_CHK}.bin"
"$BIN_NAIVE" --N $NCHK --niter $NITER_CHK --output "$CAND_NAIVE"
python "$COMMON_DIR/check_correctness.py" \
    --N $NCHK --reference "$REF" --candidate "$CAND_NAIVE" \
    --impl cuda_naive --tol 0.0

CAND_TILED="$BUILD_DIR/cuda_tiled_${NCHK}_${NITER_CHK}.bin"
"$BIN_TILED" --N $NCHK --niter $NITER_CHK --output "$CAND_TILED"
python "$COMMON_DIR/check_correctness.py" \
    --N $NCHK --reference "$REF" --candidate "$CAND_TILED" \
    --impl cuda_tiled --tol 0.0

: > "$TIMINGS"
echo "impl,config,N,niter,trial,seconds,sweep" >> "$TIMINGS"

run_and_record() {
    local sweep=$1 KERNEL=$2 N=$3 NITER=$4 TRIAL=$5
    local BIN
    if   [ "$KERNEL" = "naive" ]; then BIN="$BIN_NAIVE"
    elif [ "$KERNEL" = "tiled" ]; then BIN="$BIN_TILED"
    else echo "unknown kernel: $KERNEL" >&2; return 1
    fi
    local OUT="$BUILD_DIR/cuda_${KERNEL}_${N}_${NITER}_t${TRIAL}.bin"
    local LOG
    LOG=$("$BIN" --N $N --niter $NITER --output "$OUT")
    echo "$LOG"
    local TIMING_LINE
    TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
    IFS=',' read -r _ IMPL CFG NN NI SEC <<<"$TIMING_LINE"
    echo "$IMPL,$CFG,$NN,$NI,$TRIAL,$SEC,$sweep" >> "$TIMINGS"
}

# Sweep extends to N=16384 to capture the L2-capacity crossover. 
echo "=== Strong scaling sweep (3 trials per kernel x size) ==="
for KERNEL in naive tiled; do
    for N in 512 1024 2048 4096 8192 16384; do
        NITER=500
        for TR in $(seq 1 $NTRIALS); do
            echo "--- strong: kernel=$KERNEL N=$N niter=$NITER trial=$TR ---"
            run_and_record strong "$KERNEL" $N $NITER $TR
            if [ "$N" -ge 8192 ]; then
                rm -f "$BUILD_DIR/cuda_${KERNEL}_${N}_${NITER}_t${TR}.bin"
            fi
        done
    done
done

echo "=== Done. Timings written to $TIMINGS ==="
cat "$TIMINGS"

echo "=== Summary ==="
awk -F, 'NR>1 {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "%-35s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
