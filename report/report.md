# 2D Heat Equation across five parallel implementations

## 1. Introduction

The 2D heat equation, discretised with a 5-point Jacobi stencil on
an `N x N` grid, replaces every interior cell each timestep with
the average of its four neighbours:

```
u_new[i, j] = 0.25 * (u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1])
```

The stencil is memory-bound with low arithmetic intensity (0.1 to
0.25 FLOP/byte). The five implementations evaluated (serial baseline,
shared-memory threading, distributed message passing, GPU
acceleration, high-level array abstractions) hit the same bandwidth
ceiling, but per-implementation overheads differ.

Eight binaries: serial C++, OpenMP C++, MPI C++ (1D row decomposition,
two nodes), CUDA C++ (naive and tiled), and three Python frameworks
(CuPy, Numba CUDA, mpi4py). All produce bit-identical output to a
NumPy reference at the N=128 correctness check
(`max_abs = 0.000e+00, tol = 0.000e+00`). At larger sweep sizes
per-job CHECKSUM prints differ by 2 in the last decimal between
C/C++ and Python (e.g. 2670905.973414 vs 2670905.973412 at N=2048),
small enough that no wall-time conclusion depends on it.
`-ffast-math` is never enabled and the four-neighbour sum uses
`(((up + down) + left) + right) * 0.25` to match NumPy's broadcast
`+` order.

![Heat diffusion from the top boundary, N=128](figures/heat_propagation.png)

Iterations 0, 500, 2000, 5000 on N=128 (smaller than the timing
grid for legibility). Animation at
[figures/heat_propagation.gif](figures/heat_propagation.gif).

<p align="center">
  <img src="figures/heat_propagation.gif" alt="Animated heat diffusion (every 50 iterations)">
</p>

## 2. Methods

Every implementation is timed under the same protocol. Golden config
is `N=2048, niter=500`. Each timed config runs 3 trials in the same
Slurm job on the same node, plots show 3-trial means with stddev as
error bars. Strong scaling sweeps `N` in {1024, 2048} across all
available threads or ranks. Weak scaling holds work-per-worker
constant. Every `submit.slurm` requests sole-tenancy via
`#SBATCH --exclusive`, captures `hardware.txt` (lscpu, compiler
versions, nvidia-smi for GPU jobs, Slurm nodelist, git SHA, build
flags). Jacobi is bit-deterministic with no RNG.

CPU implementations sweep N in {256-2048}, CUDA up to N=16384 where
the L2-capacity threshold becomes visible. Dedicated
`profile.slurm` scripts run VTune on OpenMP, Nsight Compute and
Nsight Systems on CUDA.

The general/CPU partition runs on Intel Xeon
Platinum 8275CL Cascadelake, 48 logical cores, 92 GB RAM. The GPU
partition runs on AMD EPYC 7R13, 48 logical cores,
181 GB RAM, hosting four NVIDIA L4 cards (Ada, sm_89, 24 GB GDDR6,
300 GB/s peak memory bandwidth, ~490 GFLOPS FP64), driver
570.172.08, CUDA 12.8.

Serial is two-buffer Jacobi with `g++ -O3`. OpenMP adds a single
`#pragma omp parallel for schedule(static)` and pins threads with
`OMP_PROC_BIND=close OMP_PLACES=cores`. MPI uses 1D row
decomposition with two `MPI_Sendrecv` halo exchanges per iteration
(`MPI_PROC_NULL` at domain ends) and `MPI_Gather` to rank 0. Wall
time uses `MPI_Wtime` between two `MPI_Barrier`s, so the reported
number is the slowest rank. CUDA has two kernels: naive (one thread
per cell, four global reads) and tiled (16x16 blocks, 18x18
shared-memory tile, one `__syncthreads()`). CUDA timing wraps only
the iteration loop with `cudaEvent_t`. Python: CuPy (same NumPy
slice on GPU), Numba CUDA (`@cuda.jit` mirroring CUDA naive),
mpi4py (mirroring C++ MPI over the same OpenMPI). Details
in each `<part>/README.md`.

## 3. Results: Scaling

### 3.1 Strong scaling (OpenMP and MPI)

![OpenMP strong scaling](figures/openmp_strong.png)

OpenMP at N=2048 scales near-linearly through 8 threads (efficiency
0.99, 0.96, 0.95, 0.90 across T=1, 2, 4, 8 vs serial) and drops to
0.62 at 16 threads where memory bandwidth saturates. N=1024 runs
super-linearly throughout (efficiency 1.07 / 1.10 / 1.19 / 1.14 /
1.18 across T=1..16, 18.94x peak speedup). The 1.07 at T=1 is a
binary-codegen artifact: the OpenMP T=1 binary runs 6.8% faster
than serial at N=1024 (0.436s vs 0.467s mean), likely from
`-fopenmp` codegen affecting the inner loop, so the parallel regime
begins at T=2. The N=1024 working set (~16 MiB) fits in the
Cascadelake socket's ~36 MiB shared L3, so DRAM bandwidth never
saturates.

![MPI strong scaling](figures/mpi_strong.png)

MPI peak speedup is lower (~6.4x at 16 ranks vs OpenMP's 9.9x,
error bars at R=4 and R=16 from inter-node fabric jitter). With 1D
row decomposition across 2 nodes, exactly 1 of R-1 halo links
crosses the inter-node fabric (1 of 15 at R=16), and that single
hop sets the per-step latency floor. Two anomalies at N=2048: at
R=2 speedup is mildly super-linear (efficiency 1.14) because each
rank owns half the grid (~16 MiB per buffer), fitting more in
cache. At R=4 wall time only drops from 1.11s to 1.00s (1.10x)
because the Slurm script forces `--ntasks-per-node=R/2`, so R=2
to R=4 puts 2 ranks per node sharing memory bandwidth. The
single-node R=2 control (section 3.2) demonstrates the penalty.
The R=2-to-R=4 effect goes negative at N=1024: R=2 (0.287s, 1.63x)
beats R=4 (0.316s, 1.48x), the smaller per-rank work no longer
amortises doubled intra-node contention.

### 3.2 Weak scaling (OpenMP and MPI)

![OpenMP weak scaling](figures/openmp_weak.png)

OpenMP weak scaling drops 20% from T=1 (0.106s at N=512) to T=2
(0.085s at N=724): per-thread footprint stays at 4 MiB throughout
(above 1 MiB private L2 per core), so the drop comes from spreading
L3-served streams across two cores. Wall time returns to 0.10s at
T=4 N=1024, jumps to 0.18s at T=8 N=1448, then 0.26s at T=16
N=2048. The elbow between T=4 and T=8 is memory-bandwidth
saturation onset: working set grows from 16 MiB at T=4 to 32 MiB
at T=8 (just inside the 35.8 MiB shared L3) and 64 MiB at T=16. The T=8 N=1448 point has wide variance (0.13s to
0.23s across 3 trials): at the saturation onset, cache-line
eviction order produces substantially different wall times even
with sole-tenancy.

![MPI weak scaling](figures/mpi_weak.png)

MPI weak scaling holds per-rank work at ~262k cells with
`(ranks, N)` in {(2, 724), (4, 1024), (8, 1448), (16, 2048)}: wall
times 0.16s, 0.31s, 0.30s, 0.38s. With `--ntasks-per-node=R/2` the
single halo link at R=2 already crosses the inter-node fabric. The
~2x jump from R=2 to R=4 comes from packing 2 ranks per node plus
per-step halo volume growing with N. R=4 to R=8 stays roughly flat
and rises again at R=16 as per-rank halo data grows while the
inter-node link count stays at 1. The single-node R=2 control
(1.96s vs 1.11s for dual-node R=2) demonstrates the bandwidth
advantage of distributing: two nodes provide ~1.76x the effective
DRAM bandwidth of one, even after the inter-node halo cost.

### 3.3 CUDA naive vs tiled

![CUDA kernels](figures/cuda_kernels.png)

The crossover (+3.7% slower at N=512 down to -2.4% faster at
N=8192) sits at the working-set-equals-L2 boundary. The threshold
is where both buffers stop fitting in the L4's 48 MiB L2:
`2*N^2*8 bytes = 48 MiB` gives `N ~ 1773`, the red dotted line.

For N in {512, 1024} the working set fits in L2. Naive reads through
L2 at on-chip latency, and tiling's cooperative halo load plus
`__syncthreads()` add no benefit. Tiled is ~3.7% slower at N=512
and ~1% slower at N=1024. At N=2048 the working set is 64 MiB,
just past the crossover, tiled still ~2% slower (capacity miss
mild, tiling overhead dominates). Past N=4096 the working set is
256 MiB or more (5.3x L2), naive pays for redundant neighbour reads
in DRAM traffic, tiled becomes faster: 0.9% at N=4096, 2.4% at
N=8192, 1.7% at N=16384.

### 3.4 CUDA block-size sensitivity sweep

![CUDA block-size sweep](figures/cuda_blocksize.png)

If L2 is providing on-chip bandwidth at small N, the kernel should
also be insensitive to block size. The tiled kernel compiled with
`BLOCK` set to 8, 16, 32 (64, 256, 1024 threads per block) times
at the golden config: 157.8 ms, 152.7 ms, 149.5 ms, within 5.5%
and stddev under 1 ms. An occupancy-limited or tile-shape-limited
kernel would show a 2x to 5x spread. BLOCK=32 (149.5 ms) matches
naive's 149.6 ms to within 0.15 ms: with a block large enough to
amortise the cooperative halo load, tiled falls back to naive
performance because L2 is already serving redundant reads on-chip.

### 3.5 Cross-implementation comparison at the golden config

![Cross-implementation](figures/cross_paradigm.png)

Speedups vs serial: 16.9x CUDA (naive), 9.9x OpenMP, 6.4x MPI
(across 2 nodes, ~55% more wall time than OpenMP), Numba 4.4x,
CuPy 3.4x, mpi4py 0.84x. The OpenMP-MPI gap is inter-node halo
cost offsetting the two-node bandwidth advantage.

## 4. Profiling

### 4.1 VTune on OpenMP

#### Summary

![VTune Hotspots summary](figures/profiling/vtune_summary.png)

| Metric | Value |
|---|---|
| Wall time (in-program TIMING) | 0.278 s |
| Elapsed time (under VTune instrumentation) | 0.620 s |
| CPU time (16 threads) | 4.41 s |
| Effective time | 4.41 s |
| Spin time | 0.00 s |
| Overhead time | 0.00 s |

VTune adds ~2x overhead (0.278 s to 0.620 s). Absolute durations
below are larger than un-instrumented, but relative breakdown
carries across. Spin time = 0 is consistent with libgomp's
busy-wait barrier classifying as Effective CPU time because the
spin loop does not match VTune's heuristic. With `--exclusive`,
libgomp barrier-wait CPU is under 0.2%.

#### Hotspot breakdown

![VTune Bottom-up function table](figures/profiling/vtune_bottom_up.png)

| Function | CPU Time | % of CPU Time | Module |
|---|---:|---:|---|
| `_omp_fn.0` (the parallel-region body) | 4.099 s | 93.0% | heat_openmp_profile |
| libgomp dispatch (`func@0x24a44`) | 0.231 s | 5.2% | libgomp.so.1 |
| libgomp setup (`func@0x23484`) | 0.010 s | 0.2% | libgomp.so.1 |
| `GOMP_parallel` | 0.010 s | 0.2% | libgomp.so.1 |

Full top-down tree at
[profiling/openmp_vtune_topdown.txt](profiling/openmp_vtune_topdown.txt):

![VTune Top-down Tree](figures/profiling/vtune_top_down.png)

#### Per-thread distribution

![VTune Platform per-thread timeline](figures/profiling/vtune_platform.png)

The 16 OpenMP team members accumulate near-equal CPU time
([profiling/openmp_vtune_per_thread.txt](profiling/openmp_vtune_per_thread.txt)):
main thread 0.340 s, 2 workers at 0.280 s, 13 at 0.270 s. With
`OMP_PROC_BIND=close OMP_PLACES=cores` and `schedule(static)`,
each worker does the same stencil work.

### 4.2 Nsight Compute on the CUDA tiled kernel

| Metric | Value |
|---|---|
| Speed-of-Light verdict | Compute and memory well-balanced |
| Achieved % of FP64 peak | ~38% |
| FP64 pipeline utilisation | 77.5% (replays span 77.0 to 78.1%) |
| Achieved occupancy | 88.8% (replays span 88.16 to 89.27%, vs 100% theoretical) |
| Issue slot utilisation | 1 instr / 4.1 cycles per scheduler |
| Active warps per scheduler | 10.6 / 12 |
| Eligible warps per cycle | 0.47 |
| Active threads per warp (predication) | 19.4 / 32 |
| Uncoalesced global accesses | 262144 excess sectors (9.5% of global-load sectors) |
| Uncoalesced shared accesses | 262144 excess wavefronts |
| FP64 instructions per launch | 524288 non-fused, 0 fused |

#### GPU Speed of Light

![Nsight Compute Speed of Light view](figures/profiling/ncu_speed_of_light.png)

SOL Memory throughput sits at ~76% of peak (NCU's SOL Memory is
the max of L1, L2, DRAM throughput percentages, dominated here by
DRAM). The L2 serves a fraction of redundant neighbour reads at
on-chip latency (62.1% L2 miss rate on global-load sectors), enough
that DRAM traffic stays below its theoretical upper bound. The
FP64 pipeline becomes the next visible cost.

#### Compute Workload Analysis

![Nsight Compute Compute Workload Analysis](figures/profiling/ncu_compute_workload.png)

FP64 is the highest-utilised pipeline at ~77% of peak sustained
cycles. Others on the active-cycles axis are well below (ALU ~17%,
FMA ~5%, Tensor ~0%). LSU on peak-instructions is ~37%. The
kernel is FP64-bound on the compute side, which the "Compute and
Memory well-balanced" SOL verdict picks up on.

#### Memory Workload Analysis

![Nsight Compute Memory Workload Analysis](figures/profiling/ncu_memory_workload.png)

On the 62.1% of global-load sectors that reach DRAM, only 6.1 of 32
bytes are utilised per thread (four neighbour reads pack poorly),
vs 32.0 of 32 bytes for global stores. Source
Counters add a 9.3% excess-sector penalty, all of which the kernel
still absorbs at 76% of L4 peak memory throughput.

#### Occupancy

![Nsight Compute Occupancy](figures/profiling/ncu_occupancy.png)

Achieved occupancy ~89% against 100% theoretical. The 11% gap is
warp-scheduling overhead or workload imbalance, not register
pressure or shared-memory capacity. The "Impact of Varying" plots
predict small block-size sensitivity, which section 3.4 confirms.

Issue slot utilisation is 1 instr per 4.1 cycles per scheduler,
with only 0.47 of 10.6 active warps eligible per cycle: the
memory-then-compute stall pattern typical for a stencil.

The 9.5% uncoalesced fraction (262144 of 2751488 global-load
sectors) is partly the cooperative halo load: four edge branches
`if (tx == 0)`, `if (tx == BLOCK - 1)`, `if (ty == 0)`,
`if (ty == BLOCK - 1)` each predicate out most of the warp at the
load step. The average drops from 32 active
threads per warp to 19.4. The same branches drive the matched
262144-wavefront uncoalesced-shared count: when only boundary
threads execute the halo store, the shared-memory write hits
multiple banks.

The kernel issues 0 fused FP64 and 524288 non-fused. The expression
`0.25 * (((a + b) + c) + d)` has no `mul + add` sub-pattern for
nvcc to contract into FMA, so it compiles to three adds and a
multiply under default `-fmad=true`. The left-associative form
matches NumPy's reduction order for bit-exact correctness. Full
NCU output at
[profiling/cuda_tiled_summary_102881.csv](profiling/cuda_tiled_summary_102881.csv).

### 4.3 Nsight Systems on the CUDA tiled run

Profile at golden config with `nsys profile --trace=cuda,nvtx,osrt`.
Full text at
[profiling/cuda_tiled_nsys_summary_102882.txt](profiling/cuda_tiled_nsys_summary_102882.txt).

![Nsight Systems full timeline](figures/profiling/nsys_timeline.png)

CUDA HW track decomposes GPU time into 93.2% kernel execution and
6.8% Unified-memory page-migration traffic (76% HtoD / 24% DtoH).

![Nsight Systems zoomed timeline](figures/profiling/nsys_timeline_zoomed.png)

The zoomed view shows a thin first kernel followed by a wider main
block: the cold-start spike where the first kernel absorbs the
bulk of HtoD page migration.

| API call | Total time | Calls | Avg per call |
|---|---:|---:|---:|
| `cudaEventSynchronize` | 154.56 ms | 1 | 154.56 ms |
| `cudaMallocManaged` | 384.25 ms | 2 | 192.13 ms |
| `cudaLaunchKernel` | 1.55 ms | 500 | 3.09 us |

Launch overhead is ~3 us vs ~268 us median kernel body (~1.1% of
per-kernel cost). Kernel max is 22.2 ms (first kernel absorbing
cold-start page migration). After that, times settle near the
median. The ~384 ms `cudaMallocManaged` is excluded from reported
wall time because `cudaEvent_t` wraps only the iteration loop.
Unified-memory traffic totals ~100 MB across 2703 page-migration
events: 2511 HtoD for 67 MB (mostly cold start) and 192 DtoH for
33.55 MB on read-back.

## 5. Roofline analysis

![Roofline](figures/roofline.png)

The L4 (FP64) roofline uses spec-sheet numbers: peak FP64 ~490
GFLOPS, peak memory bandwidth 300 GB/s, ridge point 1.63 FLOP/byte.
The 2D Jacobi stencil AI is bounded by no-reuse (4 reads + 1 write
per interior cell, AI = 0.10 FLOP/byte, left edge of shaded band)
and full-reuse (each cell loaded exactly once per iteration, 2
reads/writes per cell, AI = 0.25 FLOP/byte, right edge).

Both kernels operate at the right edge. The L4's 48 MiB unified L2
holds one buffer of N=2048 (32 MiB) on-chip (the second spills,
hence 64 MiB total). The L2 absorbs most redundant neighbour reads
tiling was designed to eliminate: capacity miss is just enough to
make tiling not pay off but not enough to expose tiling's
DRAM-traffic advantage. Wall-time-effective DRAM bandwidth is
224 GB/s for naive and 220 GB/s for tiled (75% and 73% of L4 peak),
matching NCU's SoL Memory (~76%). Compute-side
throughput (56 GFLOPS) divides 4 FLOPs/cell by wall time. NCU's
"38% of FP64 peak" counts every FP64 SASS instruction over active
 cycles, a different denominator on the
same run.

![Bandwidth](figures/bandwidth.png)

The CPU side shows the same pattern: at 16 threads on Cascadelake
the effective DRAM bandwidth is ~131 GB/s, ~94% of one socket's
DDR4 peak (~140 GB/s for 6-channel DDR4-2933). With `--exclusive`
the OpenMP run pulls close to the socket ceiling, above what
non-exclusive runs reached on the same hardware (~78%). Memory
bandwidth is the limiting resource on both CPU and GPU.

## 6. Numerical convergence

![Jacobi convergence at N=512](figures/convergence.png)

niter=500 is a fixed timing budget, not a convergence stopping
criterion. Residual at N=512 drops from ~2.4 at iter 10 to 4.84e-2
at iter 500 to 1.21e-2 at iter 2000. The slowest Fourier mode has
decay rate `cos(pi/N) ~ 0.99998` at N=512, so full diffusion takes
O(N^2) iterations (~1M for N=512). Every implementation runs the
same niter=500 with bit-identical result, so the cross-implementation
comparison does not depend on convergence.

## 7. Python frameworks

CuPy (one-line slice on GPU) reaches 3.4x over serial C++ (0.74 s
vs 0.15 s for CUDA C++, ~5x slower). Without `cp.fuse`, each iteration
dispatches one CUDA kernel per binary operator (three adds, one
multiply, one assignment). The gap to CUDA C++ is per-iteration
Python dispatch, multiple kernel launches, and dynamic allocation. CuPy also shows the L2-capacity transition: wall time
jumps from 0.063 s at N=1024 to 0.744 s at N=2048 (~11.7x for 4x
work) when the working set spills past 48 MiB.

Numba CUDA is non-monotone: 0.54 s at N=512, 0.49 s at N=1024,
0.58 s at N=2048. The Slurm script invokes `python heat_numba.py`
once per (size, trial), so each run is a fresh process that re-JITs
the kernel (`@cuda.jit` without `cache=True` does not persist
across processes). LLVM/PTX compile cost is roughly fixed
regardless of N, while per-iteration GPU work stays sub-millisecond
until N=2048. N=512 is slower than N=1024 because the smallest
grid does the least amortising against fixed compile cost.

mpi4py: 3.03 s at 4 ranks, slower than C++ serial (2.54 s) and ~3x
slower than C++ MPI at 4 ranks (1.00 s). mpi4py runs on a single
GPU-partition node (AMD EPYC) while C++ MPI uses 2 general-partition
nodes, so magnitude is hardware-confounded. The
identifiable cause is per-iteration Python overhead: each step does
a numpy slice, two `comm.Sendrecv` calls, and a slice assignment,
paying a fixed interpreter dispatch cost that dominates
sub-millisecond C++ work.

## 8. Conclusion

Five parallel implementations of the same memory-bound algorithm,
benchmarked under a uniform protocol, sit on the same
memory-bandwidth roofline. Differences come from per-iteration
overhead, halo-exchange cost, and Python interpreter latency. CUDA
tiled reaches ~75% of L4 peak DRAM bandwidth (73% wall-time, ~76%
NCU SoL Memory).
The L2 serves the redundant reads classical tiling targets until
the working set exceeds 48 MiB. Past that, tiling recovers its
overhead by a few percent. OpenMP saturates the CPU socket's
bandwidth at 16 threads. MPI is bounded by inter-node halo cost.
CuPy launches several CUDA kernels per iteration but the per-iteration
Python dispatch dominates, while mpi4py runs many small Python-level
operations and ends up slower than serial C++.

## Reproduction

Reproduction instructions in [USAGE.md](../USAGE.md).