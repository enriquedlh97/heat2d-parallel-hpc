#!/bin/bash
#SBATCH --job-name=heat-openmp-profile
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --output=openmp_profile_%j.out
#SBATCH --error=openmp_profile_%j.err

set -euo pipefail

# Spack env CS-2050-metal is the one with VTune.
source ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-metal

OMP_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
PROJECT_DIR="$(cd "$OMP_DIR/.." && pwd)"
BUILD_DIR="$OMP_DIR/build"
PROFILE_DIR="$PROJECT_DIR/report/profiling"
mkdir -p "$PROFILE_DIR"
cd "$OMP_DIR"

BIN="$BUILD_DIR/heat_openmp_profile"
# -g so VTune can resolve function names instead of raw libgomp addresses.
# Separate binary so submit.slurm's timings are not disturbed.
g++ -O3 -g -fopenmp -std=c++17 -Wall -Wextra -o "$BIN" "$OMP_DIR/heat_openmp.cpp"

VTUNE_RESULT="$PROFILE_DIR/openmp_vtune_${SLURM_JOB_ID:-test}"
rm -rf "$VTUNE_RESULT"

export OMP_NUM_THREADS=16
export OMP_PROC_BIND=close
export OMP_PLACES=cores

echo "=== vtune --version ==="
vtune --version | head -2
echo ""

echo "=== Hotspots collection (16 threads, N=2048, niter=500) ==="
vtune -collect hotspots \
    -result-dir "$VTUNE_RESULT" \
    -knob enable-characterization-insights=false \
    -- "$BIN" --N 2048 --niter 500 --output "$BUILD_DIR/openmp_vtune_2048.bin"

echo ""
echo "=== Top hotspots (text report) ==="
vtune -report hotspots -result-dir "$VTUNE_RESULT" -group-by function -limit 15

echo ""
echo "=== Top-down summary ==="
vtune -report summary -result-dir "$VTUNE_RESULT"

echo ""
echo "=== Result dir written to: $VTUNE_RESULT ==="
