"""Numba CUDA implementation of the 2D heat equation (Jacobi iteration)."""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from numba import cuda
from numba.core.errors import NumbaPerformanceWarning

# The N=128 correctness run has a small grid (64 thread blocks) that
# triggers Numba's low-occupancy warning; the timed sweep uses larger
# grids where this does not apply. Silence the noise.
warnings.simplefilter("ignore", NumbaPerformanceWarning)

# Workaround for a Numba CUDA codegen path that, on the cluster's
# pinned numba/llvmlite combination, looks up a class attribute
# `_reload_init` that some library builds do not set. Without this
# stub, the first kernel launch raises AttributeError. Inserting the
# missing attribute as an empty set is harmless on builds that do
# set it and matches the type Numba expects elsewhere.
try:
    from numba.cuda.codegen import CUDACodeLibrary

    if not hasattr(CUDACodeLibrary, "_reload_init"):
        CUDACodeLibrary._reload_init = set()
except Exception:
    pass


TOP_BC = 100.0


@cuda.jit
def jacobi_kernel(u, u_new, N):
    j, i = cuda.grid(2)
    if i < 1 or i > N - 2 or j < 1 or j > N - 2:
        return
    a = u[i - 1, j]
    b = u[i + 1, j]
    c = u[i, j - 1]
    d = u[i, j + 1]
    u_new[i, j] = 0.25 * (((a + b) + c) + d)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--niter", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    u_host = np.zeros((args.N, args.N), dtype=np.float64)
    u_host[0, :] = TOP_BC
    u_new_host = u_host.copy()

    d_u = cuda.to_device(u_host)
    d_u_new = cuda.to_device(u_new_host)

    threads = (16, 16)
    blocks = (
        (args.N + threads[0] - 1) // threads[0],
        (args.N + threads[1] - 1) // threads[1],
    )

    cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.niter):
        jacobi_kernel[blocks, threads](d_u, d_u_new, args.N)
        d_u, d_u_new = d_u_new, d_u
    cuda.synchronize()
    wall = time.perf_counter() - t0

    u_final = d_u.copy_to_host()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    u_final.astype("<f8").tofile(args.output)

    print(f"TIMING,numba,framework=numba,{args.N},{args.niter},{wall:.6f}")
    print(f"CHECKSUM,numba,sum={float(u_final.sum()):.6f},"
          f"max={float(u_final.max()):.6f}")
    print(f"WROTE,{args.output},{args.N * args.N * 8} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
