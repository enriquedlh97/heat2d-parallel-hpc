"""mpi4py implementation of the 2D heat equation (Jacobi iteration)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI


TOP_BC = 100.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--niter", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    N = args.N

    if N % size != 0:
        if rank == 0:
            print(f"N={N} is not divisible by size={size}",
                  file=sys.stderr, flush=True)
        return 2

    local_rows = N // size
    # (local_rows + 2) rows tall: halos at index 0 and local_rows+1.
    u = np.zeros((local_rows + 2, N), dtype=np.float64)
    u_new = np.zeros((local_rows + 2, N), dtype=np.float64)
    if rank == 0:
        # Local row 1 is global row 0 (TOP_BC). Both buffers must agree
        # so the BC survives every swap.
        u[1, :] = TOP_BC
        u_new[1, :] = TOP_BC

    up = rank - 1 if rank > 0 else MPI.PROC_NULL
    down = rank + 1 if rank < size - 1 else MPI.PROC_NULL

    i_start = 2 if rank == 0 else 1
    i_end = local_rows if rank == size - 1 else local_rows + 1

    comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(args.niter):
        comm.Sendrecv(
            sendbuf=u[1, :], dest=up, sendtag=0,
            recvbuf=u[local_rows + 1, :], source=down, recvtag=0,
        )
        comm.Sendrecv(
            sendbuf=u[local_rows, :], dest=down, sendtag=1,
            recvbuf=u[0, :], source=up, recvtag=1,
        )

        u_new[i_start:i_end, 1:-1] = 0.25 * (
            u[i_start - 1:i_end - 1, 1:-1]
            + u[i_start + 1:i_end + 1, 1:-1]
            + u[i_start:i_end, :-2]
            + u[i_start:i_end, 2:]
        )
        u, u_new = u_new, u
    comm.Barrier()
    wall = MPI.Wtime() - t0

    if rank == 0:
        global_grid = np.empty((N, N), dtype=np.float64)
    else:
        global_grid = None

    comm.Gather(np.ascontiguousarray(u[1:local_rows + 1, :]),
                global_grid, root=0)

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        global_grid.astype("<f8").tofile(args.output)
        print(f"TIMING,mpi4py,ranks={size},{N},{args.niter},{wall:.6f}")
        print(f"CHECKSUM,mpi4py,sum={float(global_grid.sum()):.6f},"
              f"max={float(global_grid.max()):.6f}")
        print(f"WROTE,{args.output},{N * N * 8} bytes")

    return 0


if __name__ == "__main__":
    sys.exit(main())
