#!/bin/bash
# Regenerate every figure under report/figures/ from the per-part
# results/timings.csv files, then copy them into each <part>/plots/.
# Run after all submit.slurm jobs finish.

set -euo pipefail

cd "$(dirname "$0")"

# Activate the project venv so numpy/pandas/matplotlib are on the path.
# See additional/README.md for how to recreate the venv.
VENV="${VENV:-$HOME/venvs/cs2050}"
if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
fi

echo "=== 1. plot_scaling.py ==="
python common/plot_scaling.py

echo ""
echo "=== 2. visualize_heat.py ==="
python common/visualize_heat.py

echo ""
echo "=== 3. convergence_study.py ==="
python common/convergence_study.py

echo ""
echo "=== 4. Per-part plots/ subdirectories ==="

mkdir -p serial/plots openmp/plots mpi/plots cuda/plots additional/plots
cp report/figures/heat_propagation.png report/figures/heat_propagation.gif serial/plots/
cp report/figures/openmp_strong.png report/figures/openmp_weak.png openmp/plots/
cp report/figures/mpi_strong.png report/figures/mpi_weak.png mpi/plots/
cp report/figures/cuda_kernels.png report/figures/cuda_blocksize.png report/figures/roofline.png cuda/plots/
cp report/figures/cross_paradigm.png report/figures/bandwidth.png additional/plots/

echo ""
echo "=== 5. Per-part plots/profiling/ subdirectories ==="

mkdir -p openmp/plots/profiling cuda/plots/profiling
cp report/figures/profiling/vtune_*.png openmp/plots/profiling/
cp report/figures/profiling/ncu_*.png cuda/plots/profiling/
cp report/figures/profiling/nsys_*.png cuda/plots/profiling/

echo ""
echo "Done. Figures regenerated in report/figures/ and copied into per-part plots/."
