# Part 1: Serial C++ baseline

Single-threaded Jacobi iteration for the 2D heat equation. This is the
reference runtime against which all parallel speedups are measured.

## Files

- `heat_serial.cpp`: the implementation.
- `submit.slurm`: in one job, captures hardware info, compiles, runs a
  correctness check at N=128 against the NumPy reference, then sweeps four
  grid sizes (256, 512, 1024, 2048) at niter=500 with 3 trials each. Total
  12 timing rows.

## Run

`submit.slurm` is the main entry point.

From a login-node terminal, inside `project-end090/serial/`:

```bash
sbatch submit.slurm
```

Total runtime: about 1 minute.

## Outputs

- `build/heat_serial`: compiled binary.
- `build/serial_<N>_<niter>_t<trial>.bin`: final grid per (size, trial)
  (raw float64 binary).
- `build/reference_<N>_<niter>.bin`: NumPy reference for the correctness run.
- `results/timings.csv`: 12 rows (4 sizes x 3 trials), schema
  `impl,config,N,niter,trial,seconds,sweep`. All rows tagged
  `sweep=baseline`. Used by every other part to compute speedups in
  the report.
- `results/hardware.txt`: lscpu, free -h, compiler version, and Slurm node
  list captured at the top of the run.
- `serial_<jobid>.out` / `.err`: Slurm job stdout / stderr from the
  reference run.

## Expected stdout pattern

```
=== Hardware info ===
Written: .../results/hardware.txt
=== Build ===
Built: .../build/heat_serial
=== Correctness check (N=128, niter=500) ===
TIMING,reference,numpy,128,500,...
TIMING,serial,threads=1,128,500,...
CHECK,serial,PASS,N=128,max_abs=0.000e+00,l2=0.000e+00,tol=0.000e+00
=== Baseline sweep (3 trials per size) ===
--- baseline: N=256 niter=500 trial=1 ---
TIMING,serial,threads=1,256,500,...
... (12 timed runs total) ...
=== Done. Timings written to .../results/timings.csv ===
```

Note:

- `CHECK,serial,PASS,N=128,max_abs=0.000e+00` confirms bit-exact
  correctness against the NumPy reference. If this line says `FAIL`, there is an issue.
- 12 rows in `results/timings.csv` (4 sizes x 3 trials).
