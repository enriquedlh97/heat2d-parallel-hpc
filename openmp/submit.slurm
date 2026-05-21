#!/bin/bash
#SBATCH --job-name=heat-openmp
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=openmp_%j.out
#SBATCH --error=openmp_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

# Pin each thread to its own core for stable timings.
export OMP_PROC_BIND=close
export OMP_PLACES=cores

OMP_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$OMP_DIR/.." && pwd)"
COMMON_DIR="$PROJECT_DIR/common"
BUILD_DIR="$OMP_DIR/build"
RESULTS_DIR="$OMP_DIR/results"
cd "$OMP_DIR"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
echo "OMP_DIR=$OMP_DIR"
echo "PROJECT_DIR=$PROJECT_DIR"

BIN="$BUILD_DIR/heat_openmp"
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
    echo "# --- g++ --version ---"
    g++ --version | head -1
    echo "# --- #SBATCH directives (verbatim from this script) ---"
    grep '^#SBATCH' "$0" || echo "(no SBATCH lines)"
    echo "# --- SLURM env ---"
    echo "SLURM_JOB_ID=${SLURM_JOB_ID:-unset}"
    echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-unset}"
    echo "SLURM_JOB_CPUS_PER_NODE=${SLURM_JOB_CPUS_PER_NODE:-unset}"
    echo "SLURM_NNODES=${SLURM_NNODES:-unset}"
    echo "SLURM_NTASKS=${SLURM_NTASKS:-unset}"
    echo "OMP_PROC_BIND=$OMP_PROC_BIND"
    echo "OMP_PLACES=$OMP_PLACES"
    echo "# --- scontrol job info (sole-tenancy check) ---"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -E 'OverSubscribe|NumCPUs|NumNodes|Shared' || echo "(scontrol unavailable)"
    fi
    echo "# --- git revision ---"
    (cd "$PROJECT_DIR" && git rev-parse HEAD 2>/dev/null) || echo "(not a git checkout)"
    (cd "$PROJECT_DIR" && git status --porcelain 2>/dev/null | head -20) || true
    echo "# --- build flags ---"
    echo "g++ -O3 -fopenmp -std=c++17 -Wall -Wextra"
} > "$HWINFO"
echo "Written: $HWINFO"

echo "=== Build ==="
g++ -O3 -fopenmp -std=c++17 -Wall -Wextra -o "$BIN" "$OMP_DIR/heat_openmp.cpp"
echo "Built: $BIN"

NCHK=128
NITER_CHK=500
echo "=== Correctness check (threads=16, N=$NCHK, niter=$NITER_CHK) ==="
REF="$BUILD_DIR/reference_${NCHK}_${NITER_CHK}.bin"
CAND="$BUILD_DIR/openmp_${NCHK}_${NITER_CHK}_t16.bin"
python "$COMMON_DIR/reference.py" --N $NCHK --niter $NITER_CHK --output "$REF"
OMP_NUM_THREADS=16 "$BIN" --N $NCHK --niter $NITER_CHK --output "$CAND"
python "$COMMON_DIR/check_correctness.py" --N $NCHK --reference "$REF" --candidate "$CAND" --impl openmp --tol 0.0

: > "$TIMINGS"
echo "impl,config,N,niter,trial,seconds,sweep" >> "$TIMINGS"

run_and_record() {
    local sweep=$1 N=$2 NITER=$3 T=$4 TRIAL=$5
    local OUT="$BUILD_DIR/openmp_${N}_${NITER}_t${T}_trial${TRIAL}.bin"
    local LOG
    LOG=$(OMP_NUM_THREADS=$T "$BIN" --N $N --niter $NITER --output "$OUT")
    echo "$LOG"
    local TIMING_LINE
    TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
    IFS=',' read -r _ IMPL CFG NN NI SEC <<<"$TIMING_LINE"
    echo "$IMPL,$CFG,$NN,$NI,$TRIAL,$SEC,$sweep" >> "$TIMINGS"
}

# Two sizes: N=1024 fits in cache, N=2048 exceeds it.
echo "=== Strong scaling sweep (3 trials per config) ==="
for N in 1024 2048; do
    for T in 1 2 4 8 16; do
        NITER=500
        for TR in $(seq 1 $NTRIALS); do
            echo "--- strong: N=$N niter=$NITER threads=$T trial=$TR ---"
            run_and_record strong $N $NITER $T $TR
        done
    done
done

# Hold work-per-thread (N*N / threads) approximately constant.
echo "=== Weak scaling sweep (3 trials per config) ==="
for pair in "1 512" "2 724" "4 1024" "8 1448" "16 2048"; do
    set -- $pair
    T=$1
    N=$2
    NITER=500
    for TR in $(seq 1 $NTRIALS); do
        echo "--- weak: threads=$T N=$N niter=$NITER trial=$TR ---"
        run_and_record weak $N $NITER $T $TR
    done
done

echo "=== Done. Timings written to $TIMINGS ==="
cat "$TIMINGS"

echo "=== Summary ==="
awk -F, 'NR>1 && $7=="strong" {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "strong %-30s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
awk -F, 'NR>1 && $7=="weak"   {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "weak   %-30s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
