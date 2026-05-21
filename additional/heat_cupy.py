"""CuPy implementation of the 2D heat equation (Jacobi iteration)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np


TOP_BC = 100.0


def initial_grid(N: int) -> cp.ndarray:
    u = cp.zeros((N, N), dtype=cp.float64)
    u[0, :] = TOP_BC
    return u


def jacobi(u: cp.ndarray, niter: int) -> cp.ndarray:
    u = u.copy()
    u_new = u.copy()
    for _ in range(niter):
        u_new[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        )
        u, u_new = u_new, u
    return u


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--niter", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    u = initial_grid(args.N)
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    u = jacobi(u, args.niter)
    cp.cuda.Stream.null.synchronize()
    wall = time.perf_counter() - t0

    u_host = cp.asnumpy(u)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    u_host.astype("<f8").tofile(args.output)

    print(f"TIMING,cupy,framework=cupy,{args.N},{args.niter},{wall:.6f}")
    print(f"CHECKSUM,cupy,sum={float(u_host.sum()):.6f},"
          f"max={float(u_host.max()):.6f}")
    print(f"WROTE,{args.output},{args.N * args.N * 8} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
