"""Visualise heat propagation from the top boundary into a cold domain.
Produces a 4-panel still and an animated GIF in report/figures/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as manimation


TOP_BC = 100.0


def initial_grid(N: int) -> np.ndarray:
    u = np.zeros((N, N), dtype=np.float64)
    u[0, :] = TOP_BC
    return u


def jacobi_with_snapshots(N: int, niter: int,
                          snapshot_iters: list[int]) -> dict[int, np.ndarray]:
    u = initial_grid(N)
    u_new = u.copy()
    snapshots: dict[int, np.ndarray] = {}
    if 0 in snapshot_iters:
        snapshots[0] = u.copy()
    for it in range(1, niter + 1):
        u_new[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        )
        u, u_new = u_new, u
        if it in snapshot_iters:
            snapshots[it] = u.copy()
    return snapshots


def plot_panels(snapshots: dict[int, np.ndarray], iters: list[int],
                out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.5))
    cmap = "inferno"
    vmin, vmax = 0.0, TOP_BC
    for ax, it in zip(axes.flat, iters):
        im = ax.imshow(snapshots[it], origin="upper", cmap=cmap,
                       vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(f"iteration {it}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.04, pad=0.04)
    cbar.set_label("Temperature", fontsize=10)
    fig.suptitle("Heat diffusion from top boundary (Dirichlet BC: top = 100, others = 0)",
                 fontsize=12, y=0.995)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_gif(snapshots: dict[int, np.ndarray], iters: list[int],
             out_path: Path, fps: int = 12) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(snapshots[iters[0]], origin="upper", cmap="inferno",
                   vmin=0.0, vmax=TOP_BC, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    title = ax.set_title(f"iteration {iters[0]}")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.05)
    cbar.set_label("Temperature")
    # tight_layout before the animation so the colorbar label is not clipped.
    fig.tight_layout()

    def update(frame_idx: int):
        it = iters[frame_idx]
        im.set_array(snapshots[it])
        title.set_text(f"iteration {it}")
        return [im, title]

    ani = manimation.FuncAnimation(fig, update, frames=len(iters),
                                   interval=1000 / fps, blit=False)
    ani.save(out_path, writer=manimation.PillowWriter(fps=fps))
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # Smaller N + higher niter than the timing config so the heat
    # spreads far enough to be visible. At the timing config (N=2048,
    # niter=500) it would only penetrate the top ~1% of the grid.
    ap.add_argument("--N", type=int, default=128,
                    help="grid size for the visualisation (smaller = faster diffusion)")
    ap.add_argument("--niter", type=int, default=5000,
                    help="total iterations to simulate")
    ap.add_argument("--gif-step", type=int, default=50,
                    help="capture a frame every K iterations for the GIF")
    ap.add_argument("--project-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent)
    args = ap.parse_args()

    # Roughly log-spaced panel snapshots: 0, niter/10, 2*niter/5, niter.
    panel_iters = [0, args.niter // 10, (args.niter * 2) // 5, args.niter]
    panel_iters = sorted(set(it for it in panel_iters if it <= args.niter))

    gif_iters = list(range(0, args.niter + 1, args.gif_step))
    if args.niter not in gif_iters:
        gif_iters.append(args.niter)

    snapshot_iters = sorted(set(panel_iters) | set(gif_iters))
    print(f"Running Jacobi at N={args.N}, niter={args.niter}, "
          f"capturing {len(snapshot_iters)} snapshots...")
    snaps = jacobi_with_snapshots(args.N, args.niter, snapshot_iters)

    fig_dir = args.project_dir / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    panel_path = fig_dir / "heat_propagation.png"
    plot_panels(snaps, panel_iters, panel_path)
    print(f"Wrote {panel_path}")

    gif_path = fig_dir / "heat_propagation.gif"
    make_gif(snaps, gif_iters, gif_path)
    print(f"Wrote {gif_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
