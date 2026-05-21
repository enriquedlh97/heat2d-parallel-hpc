# 2D Heat Equation — Parallel HPC Implementations

Five parallel implementations of the 2D heat equation (Jacobi iteration) on
an `N x N` grid, side by side, with bit-exact correctness against a NumPy
reference and a uniform 3-trial timing protocol so all numbers are directly
comparable.

Implementations: serial C++ baseline, OpenMP C++, MPI C++ (1D row
decomposition, two nodes), CUDA C++ (naive and tiled), and three Python
frameworks (CuPy, Numba CUDA, mpi4py).

The full write-up is in [report/report.md](report/report.md).

## Results at a glance

Best wall time at the "golden config" (`N=2048`, `niter=500`,
3-trial mean):

| Implementation                        | Wall time | Speedup vs serial |
|---------------------------------------|----------:|------------------:|
| Serial C++                            |   2.54 s  |              1.0x |
| OpenMP C++ (16 threads)               |   0.26 s  |              9.9x |
| MPI C++ (16 ranks, 2 nodes)           |   0.40 s  |              6.4x |
| CUDA C++ naive  (NVIDIA L4, sm_89)    |   0.15 s  |             16.9x |
| CuPy (NVIDIA L4)                      |   0.74 s  |              3.4x |
| Numba CUDA (NVIDIA L4)                |   0.58 s  |              4.4x |
| mpi4py (4 ranks, 1 node)*             |   3.03 s  |              0.84x|

\*mpi4py runs on a single GPU-partition node (AMD EPYC) while serial
and C++ MPI run on general-partition nodes (Intel Cascadelake). The
serial-baseline speedup ratio above mixes hardware. Report section 7
covers the per-iteration Python overhead that drives the gap on either
hardware.

All eight binaries (serial, OpenMP, MPI, CUDA naive, CUDA tiled, CuPy,
Numba, mpi4py) produce bit-identical output against the NumPy reference
at the N=128 correctness check (`max_abs = 0.000e+00, tol = 0.000e+00`).
CUDA tiled is bit-exact but ~2% slower than naive at N=2048, so it is
omitted from the table above (see report section 3.3 for the
naive-vs-tiled comparison). The report covers:

1. The 5-point Jacobi stencil has arithmetic intensity ~0.1 to 0.25
   FLOP/byte, far left of the L4's ~1.6 FLOP/byte ridge. Nsight Compute
   shows the CUDA tiled kernel achieves ~76% of peak memory bandwidth.

   ![Roofline](report/figures/roofline.png)

2. Tiled and naive CUDA kernels are within ~4% across all problem
   sizes. The L4's L2 cache absorbs the redundant reads that tiling was
   designed to eliminate.

   ![CUDA kernels](report/figures/cuda_kernels.png)

3. CuPy is ~5x slower than CUDA C++ and mpi4py runs slower than serial
   C++ at N=2048. Per-iteration Python overhead is the cause. The
   report's Part 5 section discusses this.

## Repository layout

```
heat2d-parallel-hpc/
├── README.md                  this file: project overview, layout, reproduction
├── .gitignore
├── regenerate_plots.sh        regenerate every figure from the per-impl
│                              results/timings.csv files
├── common/                    shared utilities (NumPy reference, diff checker, plot generator)
├── serial/                    serial C++ baseline
├── openmp/                    OpenMP C++ and VTune profile script
├── mpi/                       MPI C++ (>= 2 nodes, 1D row decomp)
├── cuda/                      CUDA C++ (naive and tiled) and Nsight Compute profile script
├── additional/                Python frameworks (CuPy, Numba CUDA, mpi4py) and pinned requirements.txt
└── report/
    ├── report.md
    ├── figures/               scaling plots, roofline, cross-paradigm bar
    └── profiling/             Nsight Compute and VTune output for the report
```

Every implementation directory has its own `submit.slurm`, `README.md`, and a
`results/timings.csv` produced by the Slurm job.

## Reproducing all results from a fresh login

```bash
# 1. One-time Python venv setup (Python frameworks only).
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu
python -m venv --system-site-packages ~/venvs/cs2050
source ~/venvs/cs2050/bin/activate
pip install -r additional/requirements.txt

# 2. Submit all five timing jobs (run from a login-node terminal,
#    not from inside an OnDemand sys/dash session).
cd <repo>/serial     && sbatch submit.slurm
cd <repo>/openmp     && sbatch submit.slurm
cd <repo>/mpi        && sbatch submit.slurm
cd <repo>/cuda       && sbatch submit.slurm
cd <repo>/additional && sbatch submit.slurm

# 3. (Optional) Profiling jobs for the report.
cd <repo>/cuda   && sbatch profile.slurm  # Nsight Compute
cd <repo>/openmp && sbatch profile.slurm  # VTune

# 4. Once every submit.slurm has finished and all results/timings.csv
#    files are up to date, regenerate every figure from those CSVs and
#    propagate per-part copies into each <part>/plots/ subdirectory:
./regenerate_plots.sh
```

Total wall time: each `submit.slurm` finishes within the spec's 10-minute
limit. Together the five timing jobs take roughly 10 minutes if run
sequentially, less if you let them queue concurrently. `regenerate_plots.sh`
takes under a minute.

**Reproducibility notes**: every `submit.slurm` requests sole-tenancy of
the compute node via `#SBATCH --exclusive`, so wall-time noise from
co-tenants is removed. The Jacobi algorithm itself is bit-deterministic
and uses no RNG, so reruns produce identical binary output, verified by
the `tol=0.0` correctness checks in every script. Wall-time variance
between reruns reflects cluster-level effects (which physical node Slurm
assigns, inter-node fabric routing, BIOS/thermal state). Each `results/hardware.txt`
records the Slurm job ID, assigned nodelist, git commit SHA, and the
exact build flags so it can be confirmed the environment matches.

`regenerate_plots.sh` reads each part's `results/timings.csv`, runs
`common/plot_scaling.py`, `common/visualize_heat.py`, and
`common/convergence_study.py`, then copies the relevant figures into
`<part>/plots/` and the profiler screenshots into `<part>/plots/profiling/`.
The master copies that `report/report.md` references stay in
`report/figures/`. Run this script only after all the Slurm jobs above
have finished, so the inputs are in place.

## Algorithm

Discrete 2D Laplacian via Jacobi iteration on an `N x N` grid with fixed
Dirichlet boundary conditions (top edge = 100.0, all other edges = 0.0).
Each iteration replaces every interior cell with the average of its four
neighbours:

```
u_new[i, j] = 0.25 * (u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1])
```

## Experimental protocol

Uniform across every part.

- **Strong scaling**: `N` in {1024, 2048}, `niter = 500`. OpenMP varies
  threads in {1, 2, 4, 8, 16}. MPI varies ranks in {2, 4, 8, 16}.
- **Weak scaling**: work-per-worker held constant.
  - MPI: `N*N / ranks` constant at ~262k cells, with `(ranks, N)` in
    {(2, 724), (4, 1024), (8, 1448), (16, 2048)}.
  - OpenMP: `N*N / threads` constant, with `(threads, N)` in {(1, 512),
    (2, 724), (4, 1024), (8, 1448), (16, 2048)}.
  - CUDA and Python: strong scaling only (single-device or single-process).
- **Golden config**: `N=2048, niter=500`, recorded by every implementation.
- **Trials**: 3 trials per config in the same Slurm job. Downstream plots
  show mean with stddev as visible error bars.
- **Hardware info**: every `submit.slurm` dumps `lscpu`, memory, compiler
  versions, and Slurm node assignment to `results/hardware.txt`.

## I/O contracts

- **Binary output**: raw little-endian `float64`, `N*N*8` bytes, no header,
  row-major. Every implementation writes this format.
- **TIMING line** (one per run, on stdout): `TIMING,<impl>,<config>,<N>,<niter>,<wall_seconds>`.
- **Timings CSV** (collected by each `submit.slurm`): header
  `impl,config,N,niter,trial,seconds,sweep` with `sweep` in
  {strong, weak, baseline}.
- **Correctness**: bit-exact match to the NumPy reference at `tol=0.0`.
  Jacobi is deterministic, no `-ffast-math`, reduction order chosen to
  match NumPy's left-associative slice addition.
