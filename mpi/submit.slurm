#!/bin/bash
#SBATCH --job-name=heat-mpi
#SBATCH --partition=general
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=mpi_%j.out
#SBATCH --error=mpi_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

MPI_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$MPI_DIR/.." && pwd)"
COMMON_DIR="$PROJECT_DIR/common"
BUILD_DIR="$MPI_DIR/build"
RESULTS_DIR="$MPI_DIR/results"
cd "$MPI_DIR"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
echo "MPI_DIR=$MPI_DIR"
echo "PROJECT_DIR=$PROJECT_DIR"

BIN="$BUILD_DIR/heat_mpi"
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
    echo "# --- mpirun --version ---"
    mpirun --version 2>&1 | head -5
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
    echo "# --- scontrol job info (sole-tenancy check) ---"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -E 'OverSubscribe|NumCPUs|NumNodes|Shared' || echo "(scontrol unavailable)"
    fi
    echo "# --- git revision ---"
    (cd "$PROJECT_DIR" && git rev-parse HEAD 2>/dev/null) || echo "(not a git checkout)"
    (cd "$PROJECT_DIR" && git status --porcelain 2>/dev/null | head -20) || true
    echo "# --- build flags ---"
    echo "mpicxx -O3 -std=c++17 -Wall -Wextra"
} > "$HWINFO"
echo "Written: $HWINFO"

echo "=== Build ==="
mpicxx -O3 -std=c++17 -Wall -Wextra -o "$BIN" "$MPI_DIR/heat_mpi.cpp"
echo "Built: $BIN"

NCHK=128
NITER_CHK=500
echo "=== Correctness check (ranks=4, N=$NCHK, niter=$NITER_CHK) ==="
REF="$BUILD_DIR/reference_${NCHK}_${NITER_CHK}.bin"
CAND="$BUILD_DIR/mpi_${NCHK}_${NITER_CHK}_r4.bin"
python "$COMMON_DIR/reference.py" --N $NCHK --niter $NITER_CHK --output "$REF"
srun --nodes=2 --ntasks=4 --ntasks-per-node=2 \
    "$BIN" --N $NCHK --niter $NITER_CHK --output "$CAND"
python "$COMMON_DIR/check_correctness.py" \
    --N $NCHK --reference "$REF" --candidate "$CAND" --impl mpi --tol 0.0

: > "$TIMINGS"
echo "impl,config,N,niter,trial,seconds,sweep" >> "$TIMINGS"

run_and_record() {
    local sweep=$1 N=$2 NITER=$3 R=$4 PER_NODE=$5 TRIAL=$6
    local OUT="$BUILD_DIR/mpi_${N}_${NITER}_r${R}_t${TRIAL}.bin"
    local LOG
    LOG=$(srun --nodes=2 --ntasks=$R --ntasks-per-node=$PER_NODE \
          "$BIN" --N $N --niter $NITER --output "$OUT")
    echo "$LOG"
    local TIMING_LINE
    TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
    IFS=',' read -r _ IMPL CFG NN NI SEC <<<"$TIMING_LINE"
    echo "$IMPL,$CFG,$NN,$NI,$TRIAL,$SEC,$sweep" >> "$TIMINGS"
}

echo "=== Strong scaling sweep (3 trials per config) ==="
for N in 1024 2048; do
    for R in 2 4 8 16; do
        NITER=500
        PER_NODE=$(( R / 2 ))
        [ "$PER_NODE" -lt 1 ] && PER_NODE=1
        for T in $(seq 1 $NTRIALS); do
            echo "--- strong: N=$N niter=$NITER ranks=$R trial=$T ---"
            run_and_record strong $N $NITER $R $PER_NODE $T
        done
    done
done

# Hold per-rank work N*N/size constant at ~262144 cells. Drift from
# constant wall time exposes inter-node halo-exchange overhead.
echo "=== Weak scaling sweep (3 trials per config) ==="
for pair in "2 724" "4 1024" "8 1448" "16 2048"; do
    set -- $pair
    R=$1
    N=$2
    NITER=500
    PER_NODE=$(( R / 2 ))
    [ "$PER_NODE" -lt 1 ] && PER_NODE=1
    for T in $(seq 1 $NTRIALS); do
        echo "--- weak: ranks=$R N=$N niter=$NITER trial=$T ---"
        run_and_record weak $N $NITER $R $PER_NODE $T
    done
done

# Control run: 2 ranks on a single node (no inter-node halo link).
# Compared against the R=2 strong-scaling row above, this isolates the
# fabric cost from the intra-node memory-bandwidth contention.
echo "=== Single-node control sweep (ranks=2, both on one node) ==="
N=2048
NITER=500
R=2
for T in $(seq 1 $NTRIALS); do
    echo "--- control: ranks=2 single-node N=$N niter=$NITER trial=$T ---"
    OUT="$BUILD_DIR/mpi_${N}_${NITER}_r2_singlenode_t${T}.bin"
    LOG=$(srun --nodes=1 --ntasks=2 --ntasks-per-node=2 \
          "$BIN" --N $N --niter $NITER --output "$OUT")
    echo "$LOG"
    TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
    IFS=',' read -r _ IMPL CFG NN NI SEC <<<"$TIMING_LINE"
    echo "$IMPL,ranks=2_singlenode,$NN,$NI,$T,$SEC,control" >> "$TIMINGS"
done

echo "=== Done. Timings written to $TIMINGS ==="
cat "$TIMINGS"

echo "=== Summary ==="
awk -F, 'NR>1 && $7=="strong" {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "strong %-30s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
awk -F, 'NR>1 && $7=="weak"   {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "weak   %-30s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
