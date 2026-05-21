#!/bin/bash
#SBATCH --job-name=heat-additional
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=additional_%j.out
#SBATCH --error=additional_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu
source ~/venvs/cs2050/bin/activate
# mpi4py needs the spack OpenMPI lib on LD_LIBRARY_PATH.
export LD_LIBRARY_PATH=/shared/courseSharedFolders/161588outer/161588/spack/var/spack/environments/CS-2050-gpu/.spack-env/view/lib:${LD_LIBRARY_PATH:-}

ADDL_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$ADDL_DIR/.." && pwd)"
COMMON_DIR="$PROJECT_DIR/common"
BUILD_DIR="$ADDL_DIR/build"
RESULTS_DIR="$ADDL_DIR/results"
cd "$ADDL_DIR"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
echo "ADDL_DIR=$ADDL_DIR"
echo "PROJECT_DIR=$PROJECT_DIR"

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
    nvcc --version 2>&1 | head -5 || true
    echo "# --- python ---"
    python --version
    python -c "import numpy; print('numpy', numpy.__version__)"
    python -c "import cupy; print('cupy', cupy.__version__)"
    python -c "import numba; print('numba', numba.__version__)"
    python -c "import mpi4py; print('mpi4py', mpi4py.__version__)"
    echo "# --- #SBATCH directives (verbatim from this script) ---"
    grep '^#SBATCH' "$0" || echo "(no SBATCH lines)"
    echo "# --- SLURM env ---"
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
    echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-unset}"
    echo "SLURM_NTASKS=${SLURM_NTASKS:-unset}"
    echo "SLURM_NNODES=${SLURM_NNODES:-unset}"
    echo "SLURM_JOB_GRES=${SLURM_JOB_GRES:-unset}"
    echo "# --- scontrol job info (sole-tenancy check) ---"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -E 'OverSubscribe|NumCPUs|NumNodes|Shared' || echo "(scontrol unavailable)"
    fi
    echo "# --- git revision ---"
    (cd "$PROJECT_DIR" && git rev-parse HEAD 2>/dev/null) || echo "(not a git checkout)"
    (cd "$PROJECT_DIR" && git status --porcelain 2>/dev/null | head -20) || true
} > "$HWINFO" 2>&1
echo "Written: $HWINFO"

NCHK=128
NITER_CHK=500
echo "=== Correctness checks (N=$NCHK, niter=$NITER_CHK) ==="
REF="$BUILD_DIR/reference_${NCHK}_${NITER_CHK}.bin"
python "$COMMON_DIR/reference.py" --N $NCHK --niter $NITER_CHK --output "$REF"

CAND="$BUILD_DIR/cupy_${NCHK}_${NITER_CHK}.bin"
python "$ADDL_DIR/heat_cupy.py" --N $NCHK --niter $NITER_CHK --output "$CAND"
python "$COMMON_DIR/check_correctness.py" \
    --N $NCHK --reference "$REF" --candidate "$CAND" --impl cupy --tol 0.0

CAND="$BUILD_DIR/numba_${NCHK}_${NITER_CHK}.bin"
python "$ADDL_DIR/heat_numba.py" --N $NCHK --niter $NITER_CHK --output "$CAND"
python "$COMMON_DIR/check_correctness.py" \
    --N $NCHK --reference "$REF" --candidate "$CAND" --impl numba --tol 0.0

CAND="$BUILD_DIR/mpi4py_${NCHK}_${NITER_CHK}_r4.bin"
srun --ntasks=4 --ntasks-per-node=4 \
    python "$ADDL_DIR/heat_mpi4py.py" --N $NCHK --niter $NITER_CHK --output "$CAND"
python "$COMMON_DIR/check_correctness.py" \
    --N $NCHK --reference "$REF" --candidate "$CAND" --impl mpi4py --tol 0.0

: > "$TIMINGS"
echo "impl,config,N,niter,trial,seconds,sweep" >> "$TIMINGS"

run_and_record() {
    local sweep=$1 IMPL=$2 N=$3 NITER=$4 TRIAL=$5
    local RANKS=${6:-4}
    local OUT="$BUILD_DIR/${IMPL}_${N}_${NITER}_t${TRIAL}.bin"
    local LOG
    if [ "$IMPL" = "mpi4py" ]; then
        LOG=$(srun --ntasks=$RANKS --ntasks-per-node=$RANKS \
              python "$ADDL_DIR/heat_mpi4py.py" \
              --N $N --niter $NITER --output "$OUT")
    else
        LOG=$(python "$ADDL_DIR/heat_${IMPL}.py" \
              --N $N --niter $NITER --output "$OUT")
    fi
    echo "$LOG"
    local TIMING_LINE
    TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
    IFS=',' read -r _ IMPL_T CFG NN NI SEC <<<"$TIMING_LINE"
    echo "$IMPL_T,$CFG,$NN,$NI,$TRIAL,$SEC,$sweep" >> "$TIMINGS"
}

echo "=== Strong scaling sweep (3 trials per framework x size) ==="
for N in 512 1024 2048; do
    for TR in $(seq 1 $NTRIALS); do
        echo "--- strong: cupy N=$N trial=$TR ---"
        run_and_record strong cupy $N 500 $TR
        echo "--- strong: numba N=$N trial=$TR ---"
        run_and_record strong numba $N 500 $TR
        echo "--- strong: mpi4py N=$N trial=$TR ranks=4 ---"
        run_and_record strong mpi4py $N 500 $TR 4
    done
done

echo "=== Done. Timings written to $TIMINGS ==="
cat "$TIMINGS"

echo "=== Summary ==="
awk -F, 'NR>1 {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "%-40s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
