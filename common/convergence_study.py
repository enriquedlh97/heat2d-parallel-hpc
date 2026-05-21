"""Plot Jacobi residual vs iteration. niter=500 is a timing budget,
not a convergence target (full diffusion takes O(N^2) steps)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


TOP_BC = 100.0


def initial_grid(N: int) -> np.ndarray:
    u = np.zeros((N, N), dtype=np.float64)
    u[0, :] = TOP_BC
    return u


def jacobi_with_residuals(N: int, max_iter: int) -> np.ndarray:
    u = initial_grid(N)
    u_new = u.copy()
    residuals = np.empty(max_iter, dtype=np.float64)
    for k in range(max_iter):
        u_new[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        )
        residuals[k] = float(np.max(np.abs(u_new[1:-1, 1:-1] - u[1:-1, 1:-1])))
        u, u_new = u_new, u
    return residuals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, default=512,
                    help="grid size; small enough to run quickly on CPU")
    ap.add_argument("--max-iter", type=int, default=2000,
                    help="run long enough to see deep convergence")
    ap.add_argument("--project-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    print(f"Running Jacobi convergence study at N={args.N} for "
          f"{args.max_iter} iterations...")
    res = jacobi_with_residuals(args.N, args.max_iter)

    fig_dir = args.project_dir / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "convergence.png"

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    iters = np.arange(1, args.max_iter + 1)
    res500_label = ""
    if args.max_iter >= 500:
        res500_label = f" (residual @ iter 500: {res[499]:.2e})"
    ax.semilogy(iters, res, color="tab:blue", linewidth=1.5,
                label=f"residual = max |u_new - u|, N={args.N}")
    ax.axvline(500, linestyle="--", color="tab:red", alpha=0.7,
               label=f"niter=500{res500_label}")

    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Residual = max |u_new - u| (interior)")
    ax.set_title(f"Jacobi convergence on the heat equation (N={args.N})")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, fontsize=9, frameon=True, framealpha=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")

    print(f"\nResidual snapshots (selected):")
    for k in (10, 50, 100, 250, 500, 1000, args.max_iter):
        if k <= args.max_iter:
            print(f"  iter {k:>5d}: residual = {res[k - 1]:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
