"""Example: generate ONE heat-equation data case with time-dependent forcing.

This is a minimal, self-contained reference showing the full pipeline used to
create the data in this folder. Run it directly:

    python example_generate.py

It produces, under ./example_out/ :
    json/EXAMPLE.json
    csv/EXAMPLE/{u, u_x, u_xx, u_t}.csv

Equation
--------
    u_t = alpha * u_xx + beta * u + gamma * f(x, t)

with a separable, time-dependent forcing  f(x, t) = g(x) * h(t).
Here we use  f(x, t) = 2*sin(x) * exp(-t)  as the example.
"""

import os
import json
import numpy as np
import pde


# ── 1. PDE class ──────────────────────────────────────────────────────────────
class Heat1D(pde.PDEBase):
    """u_t = alpha*u_xx + beta*u + gamma*f(x,t).

    evolution_rate() receives the current time `t` from the solver, so the
    forcing is evaluated EXACTLY at each step via the callable forcing_fn(x, t).
    u, u_x, u_xx, u_t are recorded at a fixed save_interval cadence.
    """

    def __init__(self, alpha, beta, gamma, forcing_fn, x, bc, save_interval):
        super().__init__()
        self.alpha = float(alpha)
        self.beta  = float(beta)
        self.gamma = float(gamma)
        self.forcing_fn   = forcing_fn        # callable: f(x, t) -> array
        self.x            = x
        self.bc           = bc
        self.save_interval= save_interval
        self._grid = self._dx = self._laplace = None
        self.history     = []
        self._save_count = 0                  # integer counter (no float drift)

    def _build_ops(self, state):
        if self._grid is not state.grid:
            self._grid    = state.grid
            self._dx      = state.grid.make_operator("d_dx",    bc=self.bc)
            self._laplace = state.grid.make_operator("laplace", bc=self.bc)

    def evolution_rate(self, state, t=0):
        self._build_ops(state)
        u   = state.data
        ux  = self._dx(u)
        uxx = self._laplace(u)
        f   = self.forcing_fn(self.x, t)               # exact f(x, t)
        ut  = self.alpha * uxx + self.beta * u + self.gamma * f

        if t >= self._save_count * self.save_interval:
            self.history.append({"t": float(t), "u": u.copy(),
                                  "ux": ux.copy(), "uxx": uxx.copy(), "ut": ut.copy()})
            self._save_count += 1
        return pde.ScalarField(state.grid, data=ut)


# ── 2. Configuration ──────────────────────────────────────────────────────────
NAME    = "EXAMPLE"
OUT_DIR = "example_out"

PARAMS = {
    "alpha": 0.01, "beta": 0.03, "gamma": 0.02,
    "L": 1.0, "Nx": 101,           # x grid: 101 points
    "t_end": 1.0, "dt": 1e-5,      # solver timestep
    "n_t_save": 101,               # saved t grid: 101 points
}
PARAMS["save_interval"] = PARAMS["t_end"] / (PARAMS["n_t_save"] - 1)   # = 0.01

# Robin-style mixed BC,  IC: u = 0
BC = {"x-": {"type": "mixed", "value": -1, "const": 0},
      "x+": {"type": "mixed", "value":  1, "const": 0}}

# Time-dependent forcing  f(x, t) = g(x) * h(t)
FORCING_EXPR = "2 * sin(x) * exp(-t)"
FORCING_FN   = lambda x, t: (2 * np.sin(x)) * np.exp(-t)


# ── 3. Solve ──────────────────────────────────────────────────────────────────
def run_simulation():
    L, Nx = PARAMS["L"], PARAMS["Nx"]
    t_end, dt = PARAMS["t_end"], PARAMS["dt"]

    x     = np.linspace(0, L, Nx)
    grid  = pde.CartesianGrid([[0, L]], [Nx])
    state = pde.ScalarField(grid, data=np.zeros(Nx))     # IC: u = 0

    eq    = Heat1D(PARAMS["alpha"], PARAMS["beta"], PARAMS["gamma"],
                   forcing_fn=FORCING_FN, x=x, bc=BC,
                   save_interval=PARAMS["save_interval"])
    final = eq.solve(state, t_range=t_end, dt=dt, tracker=None, backend="numpy")

    # explicit Euler does not call evolution_rate at t_end -> append it manually
    if eq.history[-1]["t"] < t_end - dt:
        u_f   = final.data.copy()
        ux_f  = eq._dx(u_f)
        uxx_f = eq._laplace(u_f)
        ut_f  = eq.alpha * uxx_f + eq.beta * u_f + eq.gamma * FORCING_FN(x, t_end)
        eq.history.append({"t": t_end, "u": u_f, "ux": ux_f,
                            "uxx": uxx_f, "ut": ut_f})
    return eq.history, x


# ── 4. Save JSON + CSVs ───────────────────────────────────────────────────────
def save_json():
    record = {
        "name": NAME,
        "dimension": 1,
        "category": "Diffusion / Heat Equation",
        "equation": {"python": ["u_t = 0.01 * u_xx + 0.03 * u + 0.02 * f"]},
        "parameters": {
            "alpha": PARAMS["alpha"], "beta": PARAMS["beta"], "gamma": PARAMS["gamma"],
            "s_left": 1.0, "s_right": 1.0,
            "lambda_left": 1.0, "lambda_right": 1.0,
            "g_left": 0.0, "g_right": 0.0,
        },
        "f":            {"python": FORCING_EXPR},
        "forcing_term": {"python": FORCING_EXPR},
        "forcing_type": "separable f(x,t) = g(x) * h(t)",
        "time_domain": {
            "t_start": 0.0, "t_end": PARAMS["t_end"], "t_ood_end": 10.0,
            "dt": PARAMS["dt"],
            "Nx": PARAMS["Nx"], "n_t_save": PARAMS["n_t_save"],
            "save_interval": PARAMS["save_interval"], "L": PARAMS["L"],
        },
    }
    path = os.path.join(OUT_DIR, "json", f"{NAME}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fp:
        json.dump(record, fp, indent=2)
    return path


def save_csvs(history, x):
    csv_dir = os.path.join(OUT_DIR, "csv", NAME)
    os.makedirs(csv_dir, exist_ok=True)

    T   = [r["t"]   for r in history]
    U   = np.stack([r["u"]   for r in history])
    Ux  = np.stack([r["ux"]  for r in history])
    Uxx = np.stack([r["uxx"] for r in history])
    Ut  = np.stack([r["ut"]  for r in history])

    x_header = ",".join(f"{xi:.4f}" for xi in x)
    for arr, field in [(U, "u"), (Ux, "u_x"), (Uxx, "u_xx"), (Ut, "u_t")]:
        path = os.path.join(csv_dir, f"{field}.csv")
        with open(path, "w") as fp:
            fp.write(f"{field},{x_header}\n")
            for i, ti in enumerate(T):
                fp.write(f"{ti:.4f}," + ",".join(f"{v:.18e}" for v in arr[i]) + "\n")


# ── 5. Run pipeline ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"[{NAME}]  f(x,t) = {FORCING_EXPR}")
    print("  step 1 - writing JSON")
    save_json()
    print("  step 2 - running simulation")
    history, x = run_simulation()
    print(f"  step 3 - saving CSVs  ({len(history)} t snapshots x {len(x)} x points)")
    save_csvs(history, x)
    print(f"  done -> {OUT_DIR}/")
