# Part 2: OpenMP C++

Shared-memory parallelisation of the Part 1 serial Jacobi stencil using a
single `#pragma omp parallel for schedule(static)` on the outer loop of each
timestep. Each thread owns a contiguous band of rows. Because all reads go
against the previous grid, there are no write races.

## Files

- `heat_openmp.cpp`: parallel implementation.
- `submit.slurm`: in one job, captures hardware info, compiles with
  `g++ -O3 -fopenmp -std=c++17`, runs an N=128 correctness check at 16
  threads against the NumPy reference, then runs the full scaling sweep.
  Total 45 timing rows.
- `profile.slurm`: separate VTune profiling pass. Rebuilds the binary
  with `-O3 -g` (so VTune can resolve function names), activates
  the `CS-2050-metal` spack env (the only one with VTune), and runs
  `vtune -collect hotspots` against the golden-config run. Output
  result directory written to `report/profiling/openmp_vtune_<jobid>/`.

## Thread pinning

The Slurm script exports:

```
OMP_PROC_BIND=close
OMP_PLACES=cores
```

so each thread is pinned to its own physical core. Without this, runtime
variance is high and speedup curves look erratic.

## Run

`submit.slurm` is the main entry point. `profile.slurm` is an optional
VTune profiling pass that produces data for the report.

From a login-node terminal, inside `project-end090/openmp/`:

```bash
sbatch submit.slurm
```

Total runtime: about 90 seconds.

## Sweep design

- **Strong scaling**: every combination of `N` in {1024, 2048}, `T` in {1, 2, 4, 8, 16}, `trial` in {1, 2, 3} gives 30 rows tagged `sweep=strong`.
- **Weak scaling**: `(threads, N) in {(1, 512), (2, 724), (4, 1024), (8, 1448), (16, 2048)}` x 3 trials gives 15 rows tagged `sweep=weak`. The (T, N) pairs hold work-per-thread approximately constant (`N*N / threads`).
- **Total**: 45 rows in `results/timings.csv`, schema `impl,config,N,niter,trial,seconds,sweep`.

## Outputs

- `build/heat_openmp`: compiled binary.
- `build/heat_openmp_profile`: built by `profile.slurm` with `-g` for symbol
  resolution. Kept separate so the timing-sweep binary stays optimised
  exactly as built.
- `build/openmp_<N>_<niter>_t<T>_trial<TR>.bin`: final grid per run.
- `results/timings.csv`: 45 rows.
- `results/hardware.txt`: lscpu, free -h, compiler version, and Slurm
  node list captured at the top of the run.
- `openmp_<jobid>.out` / `.err`: stdout / stderr of the reference timing run.
- `openmp_profile_<jobid>.out` / `.err`: stdout / stderr of the VTune
  profile run.

