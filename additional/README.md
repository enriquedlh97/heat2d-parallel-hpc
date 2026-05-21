# Part 5 - Additional Implementations (Python frameworks)

Three Python implementations of the same 2D heat equation Jacobi
iteration: a one-line CuPy slice on the GPU, a hand-written Numba
JIT kernel, and an mpi4py port of Part 3.

## Files

- `heat_cupy.py` - uses the same one-line NumPy slice expression on the
  GPU, no kernel code.
- `heat_numba.py` - hand-written CUDA kernel in Python. Numba lowers it
  to PTX at runtime.
- `heat_mpi4py.py` - mirrors `mpi/heat_mpi.cpp` exactly: 1D row
  decomposition, `MPI_Sendrecv` halos, `MPI.Gather` to rank 0. Allows a
  direct comparison of the same algorithm in C++ vs Python over the
  same OpenMPI underneath.
- `submit.slurm` - one Slurm job runs all three: hardware capture,
  correctness checks vs the NumPy reference with `tol=0.0`, then a
  27-row strong-scaling sweep (3 frameworks x 3 sizes x 3 trials).
- `requirements.txt` - pinned Python dependencies for the venv.
- `build/`, `results/` - created by the Slurm script.

All three implementations share the same I/O contract as Parts 1 through 4:
same `--N --niter --output` CLI, same raw little-endian `float64` binary
output, and the same `TIMING,<impl>,<config>,<N>,<niter>,<sec>` stdout
protocol. So `common/check_correctness.py` works on their output without
modification.

## Reduction order (bit-exact correctness)

All three implementations write the four-neighbour sum in left-associative
order, `(((up + down) + left) + right)`, matching the NumPy reference's
`a + b + c + d` evaluation. CuPy and mpi4py get this automatically from
NumPy slice syntax. The Numba kernel writes it explicitly. Result:
`max_abs == 0.000e+00` against `common/reference.py` for all three.

## Building and running

From a login-node terminal:

```bash
cd ~/project-end090/additional
sbatch submit.slurm
```

Total wall time: typically 3 to 5 minutes.

## Reproducing the Python environment

If `~/venvs/cs2050/` does not exist, build it from the pinned
`requirements.txt`:

```bash
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu
python -m venv --system-site-packages ~/venvs/cs2050
source ~/venvs/cs2050/bin/activate
pip install -r ~/project-end090/additional/requirements.txt
```

## Reading the results

`results/timings.csv` has 27 rows and the header. Mean times per
(framework, N) are printed at the end of the Slurm log.

CuPy was the quickest of the three to write, just a NumPy-style slice
expression. Without `cp.fuse`, each iteration dispatches a CUDA kernel
per binary operator. Per-iteration Python dispatch, multiple kernel
launches, and dynamic allocation push the wall time to about 5x CUDA
C++ at the golden config. Numba CUDA pays a JIT-compile cost on
the first kernel call, then runs a hand-written kernel that mirrors
the C++ naive kernel. mpi4py is the slowest because every iteration
does a numpy slice and an MPI call from Python. At N=2048 with 4 ranks
it ends up about 3x slower than the C++ MPI version on the same
problem (3.03 s vs 1.00 s).
