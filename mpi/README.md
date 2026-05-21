# Part 3: MPI C++

Distributed-memory parallelisation via 1D row-wise domain decomposition with
halo exchange. Each rank owns `N / size` contiguous rows plus one halo row
above and below. Every timestep `MPI_Sendrecv` exchanges the boundary rows
with the upper and lower neighbours, then the interior is Jacobi-updated,
then the local buffers are swapped. `MPI_PROC_NULL` at the domain ends eliminates branching.

At the end of the iteration loop, `MPI_Gather` pulls every rank's owned rows
to rank 0, which writes the same raw float64 binary format every other part
uses, so `check_correctness.py` can diff it against the NumPy reference.

## Decomposition

1D row-wise. Each rank talks to two neighbours (above and below), no
corner cases.

## Files

- `heat_mpi.cpp`: the implementation.
- `submit.slurm`: in one job, captures hardware info, builds with
  `mpicxx -O3 -std=c++17`, runs an N=128 correctness check at 4 ranks
  spread across 2 nodes against the NumPy reference, then runs the
  full scaling sweep plus a 3-row single-node R=2 control sweep.
  Total 39 timing rows (24 strong, 12 weak, 3 control).

## Two-node runs

Every timed strong/weak MPI run uses 2 nodes. The Slurm script
requests `--nodes=2` and every strong/weak `srun` also passes
`--nodes=2`, so ranks are split across both nodes at every rank count,
not just the 16-rank case. The single-node R=2 control sweep at the
end of the script uses `--nodes=1 --ntasks-per-node=2` to
isolate the inter-node fabric cost from intra-node memory-bandwidth
contention. It is tagged `sweep=control` in the CSV and excluded from
strong/weak figures by `common/plot_scaling.py`.

## N must be divisible by ranks

The implementation rejects runs where `N % size != 0` with a clear error.
The sweep configurations all divide evenly.

## Run

`submit.slurm` is the main entry point.

From a login-node terminal, inside `project-end090/mpi/`:

```bash
sbatch submit.slurm
```

Total runtime: about 90 seconds.

## Sweep design

- **Strong scaling**: every combination of `N` in {1024, 2048}, `R` in {2, 4, 8, 16}, `trial` in {1, 2, 3} gives 24 rows tagged `sweep=strong`.
- **Weak scaling**: hold per-rank work `N*N/size` constant at ~262144 cells, with `(ranks, N) in {(2, 724), (4, 1024), (8, 1448), (16, 2048)}` x 3 trials, giving 12 rows tagged `sweep=weak`. Ideal weak scaling is constant wall time across these (R, N) pairs. Deviation from constant is the inter-node halo-exchange cost growing with rank count.
- **Total**: 39 rows in `results/timings.csv` (24 strong + 12 weak + 3 single-node control), schema `impl,config,N,niter,trial,seconds,sweep`.

## Outputs

- `build/heat_mpi`: MPI binary.
- `build/mpi_<N>_<niter>_r<R>_t<trial>.bin`: gathered final grid per run
  (rank 0 writes).
- `results/timings.csv`: 39 rows.
- `results/hardware.txt`: lscpu, free -h, mpirun version, compiler version,
  and Slurm node list captured at the top of the run.
- `mpi_<jobid>.out` / `.err`: stdout / stderr of the reference timing run.

