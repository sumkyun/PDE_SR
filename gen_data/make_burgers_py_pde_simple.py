#!/usr/bin/env python3
"""Small py-pde Burgers dataset generator.

Generates a compressed npz containing actual solver RHS-call data:
  x, t, u, ux, uxx, ut, nu
where ut is the PDE RHS of 1D viscous Burgers:
  u_t = -u*u_x + nu*u_xx

Important:
  t, u, ux, uxx, ut are recorded inside evolution_rate().
  So ut is the exact RHS array returned to the py-pde solver, not a
  post-hoc DataTracker recomputation. The final t_end state is not included
  unless the solver asks for an RHS evaluation at t_end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pde


class Burgers1D(pde.PDEBase):
    """1D viscous Burgers equation with reusable derivative extraction."""

    def __init__(self, nu: float, bc: str = "periodic") -> None:
        super().__init__()
        self.nu = float(nu)
        self.bc = bc
        self._grid = None
        self._dx = None
        self._laplace = None
        self.rhs_history: list[dict[str, np.ndarray | float]] = []

    def _operators(self, state: pde.ScalarField) -> None:
        if self._grid is not state.grid:
            self._grid = state.grid
            self._dx = state.grid.make_operator("d_dx", bc=self.bc)
            self._laplace = state.grid.make_operator("laplace", bc=self.bc)

    def terms(self, state: pde.ScalarField) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._operators(state)
        u = state.data
        ux = self._dx(u)
        uxx = self._laplace(u)
        ut = -u * ux + self.nu * uxx
        return u, ux, uxx, ut

    def evolution_rate(self, state: pde.ScalarField, t: float = 0) -> pde.ScalarField:
        u, ux, uxx, ut = self.terms(state)

        # This is the value actually returned to, and used by, the solver.
        # Copy all arrays because state.data is mutated as integration proceeds.
        self.rhs_history.append(
            {
                "t": float(t),
                "u": u.copy(),
                "ux": ux.copy(),
                "uxx": uxx.copy(),
                "ut": ut.copy(),
            }
        )
        return pde.ScalarField(state.grid, data=ut)


def random_smooth_ic(x: np.ndarray, rng: np.random.Generator, modes: int = 4) -> np.ndarray:
    """Smooth periodic random initial condition from a few Fourier modes."""
    length = float(x[-1] - x[0] + (x[1] - x[0]))
    u0 = np.zeros_like(x, dtype=float)
    for k in range(1, modes + 1):
        u0 += rng.normal(scale=1 / k) * np.sin(2 * np.pi * k * x / length)
        u0 += rng.normal(scale=1 / k) * np.cos(2 * np.pi * k * x / length)
    u0 -= u0.mean()
    scale = np.max(np.abs(u0))
    return u0 / scale if scale > 1e-12 else u0


def simulate(seed: int, *, nx: int, t_end: float, dt: float, nu: float) -> dict[str, np.ndarray]:
    grid = pde.CartesianGrid([[0, 2 * np.pi]], [nx], periodic=True)
    x = np.asarray(grid.axes_coords[0], dtype=float).copy()
    state = pde.ScalarField(grid, data=random_smooth_ic(x, np.random.default_rng(seed)))
    eq = Burgers1D(nu=nu)

    eq.solve(state, t_range=(0.0, t_end), dt=dt, tracker=None, backend="numpy")

    return {
        "x": x,
        "t": np.asarray([row["t"] for row in eq.rhs_history], dtype=float),
        "u": np.stack([row["u"] for row in eq.rhs_history]),
        "ux": np.stack([row["ux"] for row in eq.rhs_history]),
        "uxx": np.stack([row["uxx"] for row in eq.rhs_history]),
        "ut": np.stack([row["ut"] for row in eq.rhs_history]),
    }


def make_dataset(args: argparse.Namespace) -> Path:
    all_rows = [simulate(i, nx=args.nx, t_end=args.t_end, dt=args.dt, nu=args.nu) for i in range(args.n_sims)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rhs_lengths = {row["ut"].shape[0] for row in all_rows}
    if len(rhs_lengths) != 1:
        raise RuntimeError(f"RHS history lengths differ across simulations: {sorted(rhs_lengths)}")

    np.savez_compressed(
        out,
        x=all_rows[0]["x"],
        t=all_rows[0]["t"],
        u=np.stack([row["u"] for row in all_rows]),
        ux=np.stack([row["ux"] for row in all_rows]),
        uxx=np.stack([row["uxx"] for row in all_rows]),
        ut=np.stack([row["ut"] for row in all_rows]),
        nu=np.full(args.n_sims, args.nu, dtype=float),
        equation="u_t = -u*u_x + nu*u_xx",
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/burgers_1d_py_pde_simple.npz")
    parser.add_argument("--n-sims", type=int, default=3)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument(
        "--nt",
        type=int,
        default=None,
        help="Ignored compatibility option. This script stores every solver RHS call.",
    )
    parser.add_argument("--t-end", type=float, default=0.2)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--nu", type=float, default=0.01)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    path = make_dataset(args)
    data = np.load(path)
    print(f"saved: {path}")
    for key in ["x", "t", "u", "ux", "uxx", "ut", "nu"]:
        print(f"{key:>3}: {data[key].shape}")
