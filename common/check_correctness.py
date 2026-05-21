"""Binary diff for two raw float64 N*N grids. Exits 0 on PASS, non-zero
on FAIL. Prints a single CHECK line with the stable format used by tooling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


DEFAULT_TOL = 1e-10


def load_grid(path: Path, N: int) -> np.ndarray:
    expected_bytes = N * N * 8
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path}: expected {expected_bytes} bytes for N={N}, got {actual_bytes}"
        )
    return np.fromfile(path, dtype="<f8").reshape(N, N)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--impl", default="unknown", help="label for the candidate impl")
    args = ap.parse_args()

    ref = load_grid(args.reference, args.N)
    cand = load_grid(args.candidate, args.N)

    diff = np.abs(ref - cand)
    max_abs = float(diff.max())
    l2 = float(np.sqrt((diff ** 2).sum()))
    verdict = "PASS" if max_abs <= args.tol else "FAIL"

    print(
        f"CHECK,{args.impl},{verdict},N={args.N},max_abs={max_abs:.3e},"
        f"l2={l2:.3e},tol={args.tol:.3e}"
    )
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
