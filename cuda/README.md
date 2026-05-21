# Part 4: CUDA Implementation

Two CUDA C++ kernels for the 2D heat equation (Jacobi iteration), built
as fat binaries that run on either NVIDIA Ada (sm_89, default) or
Ampere (sm_86, fallback when the cluster reschedules to an A10).

## Files

- `heat_cuda_naive.cu`: one thread per interior cell, four neighbour reads
  from global memory. The performance baseline.
- `heat_cuda_tiled.cu`: BLOCK x BLOCK thread block with cooperative load
  of a (BLOCK+2) x (BLOCK+2) shared-memory tile (interior plus 1-cell
  halo on every side). Each global cell is reused by ~4 neighbours,
  halving global-memory traffic in the no-cache regime. `BLOCK` is set
  at compile time via `-DBLOCK=N`. The main sweep uses `-DBLOCK=16`,
  the block-size sweep builds three variants from the same source with
  `-DBLOCK=8/16/32`.
- `submit.slurm`: full sweep in one job. Captures hardware info, builds
  both kernels (fat binary for sm_86 and sm_89), runs the correctness
  check at N=128 with bit-exact tolerance, then runs the strong-scaling
  sweep across N in {512, 1024, 2048, 4096, 8192, 16384}, 2 kernels x 6
  sizes x 3 trials, totalling 36 timed rows.
- `sweep_blocksize.slurm`: separate block-size sensitivity sweep
  (8x8 / 16x16 / 32x32 at the golden config). Output: `results/blocksize.csv`.
- `profile.slurm`, `nsys_profile.slurm`: Nsight Compute and Nsight
  Systems profiling passes against the tiled kernel. Output goes into
  `report/profiling/`.
- `build/`, `results/`: created by the Slurm scripts.
- `cuda_<jobid>.out / .err`: stdout / stderr of the reference timing run.
- `cuda_blocksize_<jobid>.out / .err`: stdout / stderr of the reference
  block-size sweep.
- `cuda_profile_<jobid>.out / .err`: stdout / stderr of the reference
  Nsight Compute profile run.
- `cuda_nsys_<jobid>.out / .err`: stdout / stderr of the reference
  Nsight Systems profile run.

Both kernels share the same I/O contract as the rest of the project: same
`--N --niter --output` CLI, same raw little-endian `float64` binary output,
same `TIMING,cuda,kernel=<naive|tiled>,<N>,<niter>,<sec>` stdout protocol.

## Tiled kernel design

Each block computes a `BLOCK x BLOCK` (= 16x16) output tile. Shared memory
holds an `(BLOCK+2) x (BLOCK+2) = 18 x 18` patch:

```
+---+--------+---+
|HHH|  halo  |HHH|
+---+--------+---+
|hal|        |hal|
|hal| 16x16  |hal|
|hal|interior|hal|
|hal|        |hal|
+---+--------+---+
|HHH|  halo  |HHH|
+---+--------+---+
```

Halo load is single-pass and cooperative:
- Every thread loads its center cell.
- Edge threads (`tx==0`/`tx==BLOCK-1`/`ty==0`/`ty==BLOCK-1`) additionally
  load one halo cell.
- The four corner threads each load one corner.

For blocks that touch the global grid edge, `clamp` makes the halo read the
boundary row/column instead of going out of bounds. The kernel only writes
to `1 <= i,j <= N-2`, so the global boundary cells (top = 100, others = 0,
fixed once on the host) are never overwritten and survive every buffer swap.

Block size 16x16 = 256 threads, well under 1024-thread cap. Shared memory
per block = 18x18x8 B = 2592 B, trivial against sm_89's 100 KB/SM budget.
Occupancy is bound by registers, not shared memory.

## Bit-exact correctness

Each kernel writes the formula as `0.25 * (((a + b) + c) + d)` to match
the NumPy reference's left-associative `u + u + u + u` evaluation order
exactly. Combined with double precision and no `-ffast-math`, this gives
`max_abs == 0.000e+00` against `common/reference.py`.

## Building and running

`submit.slurm` is the main entry point. The other three scripts are
optional:

- `sweep_blocksize.slurm`: 9-run block-size sweep (BLOCK in {8, 16, 32}).
  Output: `results/blocksize.csv`.
- `profile.slurm`: Nsight Compute pass on the tiled kernel. Output:
  `report/profiling/cuda_tiled_ncu_<jobid>.ncu-rep`.
- `nsys_profile.slurm`: Nsight Systems pass on the tiled kernel. Output:
  `report/profiling/cuda_tiled_nsys_<jobid>.nsys-rep` and a summary text
  file.

From a login-node terminal, inside the `cuda/` directory:

```bash
sbatch submit.slurm
```

This single job handles spack-env activation (`CS-2050-gpu`), the
fat-binary build (`-gencode arch=compute_86,code=sm_86 -gencode
arch=compute_89,code=sm_89`), the bit-exact correctness check, and the
full 36-run sweep across N in {512, 1024, 2048, 4096, 8192, 16384}.
Typical wall time: ~3-4 minutes.

To reproduce the golden-config row used in the report's cross-paradigm
comparison table:

```bash
./build/heat_cuda_tiled --N 2048 --niter 500 --output /tmp/cuda_tiled_2048.bin
```

## Reading the results

`results/timings.csv` has 36 rows and the header. Mean times per (kernel, N)
are printed at the end of the Slurm log.

Tiled is 1 to 3.7% slower than naive at N <= 2048, then 1 to 2.5%
faster at N >= 4096. The crossover sits near the analytical L2-capacity
boundary (N ~ 1773 cells per side, working set ~48 MiB). Section 3.3 of `report/report.md` discusses this with the kernel-comparison figure and the block-size sensitivity sweep in section 3.4.

## Allocation choice: `cudaMallocManaged`

Lets host-side init and post-loop binary write touch the buffer with no
explicit `cudaMemcpy`, and Ada handles unified-memory page migration
efficiently for this access pattern (one-shot init, GPU-resident loop,
one-shot read-back).

## Timing scope

`cudaEvent_t` start/stop wrap only the `for (iter)` block, not the malloc,
host init, or final binary write. This isolates kernel and launch overhead,
matching what the other implementations measure (none of them include a
setup cost in their reported wall time).
