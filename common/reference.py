"""NumPy reference Jacobi for the 2D heat equation. Ground truth for
check_correctness.py. Writes raw little-endian float64 (N*N*8 bytes)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


TOP_BC = 100.0
OTHER_BC = 0.0


def initial_grid(N: int) -> np.ndarray:
    u = np.zeros((N, N), dtype=np.float64)
    u[0, :] = TOP_BC
    return u


def jacobi(u: np.ndarray, niter: int) -> np.ndarray:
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
    ap.add_argument("--N", type=int, required=True, help="grid size")
    ap.add_argument("--niter", type=int, required=True, help="iterations")
    ap.add_argument("--output", type=Path, required=True, help="output .bin path")
    args = ap.parse_args()

    u = initial_grid(args.N)
    t0 = time.perf_counter()
    u = jacobi(u, args.niter)
    wall = time.perf_counter() - t0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    u.astype("<f8").tofile(args.output)

    print(f"TIMING,reference,numpy,{args.N},{args.niter},{wall:.6f}")
    print(f"CHECKSUM,reference,sum={u.sum():.6f},max={u.max():.6f}")
    print(f"WROTE,{args.output},{args.N*args.N*8} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
