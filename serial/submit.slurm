#!/bin/bash
#SBATCH --job-name=heat-serial
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=serial_%j.out
#SBATCH --error=serial_%j.err

set -euo pipefail

source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

SERIAL_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$SERIAL_DIR/.." && pwd)"
COMMON_DIR="$PROJECT_DIR/common"
BUILD_DIR="$SERIAL_DIR/build"
RESULTS_DIR="$SERIAL_DIR/results"
cd "$SERIAL_DIR"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR" "$RESULTS_DIR"
echo "SERIAL_DIR=$SERIAL_DIR"
echo "PROJECT_DIR=$PROJECT_DIR"

BIN="$BUILD_DIR/heat_serial"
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
    echo "# --- scontrol job info (sole-tenancy check) ---"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -E 'OverSubscribe|NumCPUs|NumNodes|Shared' || echo "(scontrol unavailable)"
    fi
    echo "# --- git revision ---"
    (cd "$PROJECT_DIR" && git rev-parse HEAD 2>/dev/null) || echo "(not a git checkout)"
    (cd "$PROJECT_DIR" && git status --porcelain 2>/dev/null | head -20) || true
    echo "# --- build flags ---"
    echo "g++ -O3 -std=c++17 -Wall -Wextra"
} > "$HWINFO"
echo "Written: $HWINFO"

echo "=== Build ==="
g++ -O3 -std=c++17 -Wall -Wextra -o "$BIN" "$SERIAL_DIR/heat_serial.cpp"
echo "Built: $BIN"
"$BIN" --N 4 --niter 0 --output /tmp/heat_serial_smoke.bin >/dev/null
rm -f /tmp/heat_serial_smoke.bin

NCHK=128
NITER_CHK=500
echo "=== Correctness check (N=$NCHK, niter=$NITER_CHK) ==="
REF="$BUILD_DIR/reference_${NCHK}_${NITER_CHK}.bin"
CAND="$BUILD_DIR/serial_${NCHK}_${NITER_CHK}.bin"
python "$COMMON_DIR/reference.py" --N $NCHK --niter $NITER_CHK --output "$REF"
"$BIN" --N $NCHK --niter $NITER_CHK --output "$CAND"
python "$COMMON_DIR/check_correctness.py" --N $NCHK --reference "$REF" --candidate "$CAND" --impl serial --tol 0.0

: > "$TIMINGS"
echo "impl,config,N,niter,trial,seconds,sweep" >> "$TIMINGS"

run_and_record() {
    local sweep=$1 N=$2 NITER=$3 TRIAL=$4
    local OUT="$BUILD_DIR/serial_${N}_${NITER}_t${TRIAL}.bin"
    local LOG
    LOG=$("$BIN" --N $N --niter $NITER --output "$OUT")
    echo "$LOG"
    local TIMING_LINE
    TIMING_LINE=$(echo "$LOG" | grep '^TIMING,')
    IFS=',' read -r _ IMPL CFG NN NI SEC <<<"$TIMING_LINE"
    echo "$IMPL,$CFG,$NN,$NI,$TRIAL,$SEC,$sweep" >> "$TIMINGS"
}

# Serial has no strong/weak axis; this baseline feeds the speedup
# computation in every other part.
echo "=== Baseline sweep (3 trials per size) ==="
for N in 256 512 1024 2048; do
    NITER=500
    for T in $(seq 1 $NTRIALS); do
        echo "--- baseline: N=$N niter=$NITER trial=$T ---"
        run_and_record baseline $N $NITER $T
    done
done

echo "=== Done. Timings written to $TIMINGS ==="
cat "$TIMINGS"

echo "=== Summary ==="
awk -F, 'NR>1 {k=$1"/"$2"/N="$3; s[k]+=$6; n[k]++}
         END { for (k in s) printf "%-30s mean=%.4fs (n=%d)\n", k, s[k]/n[k], n[k] }' "$TIMINGS"
