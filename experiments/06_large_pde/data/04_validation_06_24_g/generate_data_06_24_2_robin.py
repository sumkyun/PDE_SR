"""Generate 3 heat-equation cases with a TIME-DEPENDENT left Robin boundary g(t).

Equation
--------
    u_t = alpha * u_xx + beta * u

Boundary (Robin, written in standard math form)
    left :  u_x(0) + u(0) = g(t)        <- g(t) varies per case
    right:  u_x(L) + u(L) = 0
(py-pde "mixed" uses the outward normal, so left uses value=-1/const=-g(t)
 and right uses value=+1/const=0 to realize the + form above.)

Left boundary forcing g(t)  (the 3 functions, now as functions of t)
    ID_01 : g(t) = 2*sin(t)
    ID_02 : g(t) = exp(-t)
    ID_03 : g(t) = t**2

Initial condition
-----------------
    Straight line u(x,0) = a*x + b chosen to satisfy the Robin BC at t=0
    (a = -g(0)/L, b = g(0)*(L+1)/L). Reduces to u=0 when g(0)=0.

Grids
-----
    x grid : 101 points
    t grid : 101 saved points  (t = 0 ... 1)
    dt     : 1e-4  (solver timestep, unchanged from test2)

Output  (next to this script)
    data_06_24_2/json/ID_0X.json
    data_06_24_2/csv/ID_0X/{u, u_x, u_xx, u_t}.csv
"""

import os
import json
import numpy as np
import numba
import pde


# ── PDE class (time-dependent Robin BC) ───────────────────────────────────────
class Heat1D(pde.PDEBase):
    """u_t = alpha*u_xx + beta*u.

    Compiled d_dx / laplace operators are built once; current time is passed
    each step through a reusable numba typed dict so the time-dependent BC is
    respected without recompiling.
    """

    def __init__(self, alpha, beta, bc, save_interval):
        super().__init__()
        self.alpha         = float(alpha)
        self.beta          = float(beta)
        self.bc            = bc
        self.save_interval = save_interval
        self.history       = []
        self._save_count   = 0
        self._grid = self._dx = self._laplace = None
        self._args = numba.typed.Dict.empty(numba.types.unicode_type,
                                             numba.types.float64)

    def _build_ops(self, state):
        if self._grid is not state.grid:
            self._grid    = state.grid
            self._dx      = state.grid.make_operator("d_dx",    bc=self.bc)
            self._laplace = state.grid.make_operator("laplace", bc=self.bc)

    def evolution_rate(self, state, t=0):
        self._build_ops(state)
        self._args["t"] = float(t)
        u   = state.data
        ux  = self._dx(u, args=self._args)
        uxx = self._laplace(u, args=self._args)
        ut  = self.alpha * uxx + self.beta * u

        if t >= self._save_count * self.save_interval:
            self.history.append({"t": float(t), "u": u.copy(),
                                  "ux": ux.copy(), "uxx": uxx.copy(), "ut": ut.copy()})
            self._save_count += 1
        return pde.ScalarField(state.grid, data=ut)


# ── Straight-line IC satisfying the Robin BC at t=0 ───────────────────────────
def linear_ic_robin(x, g0, L):
    """Return u(x,0) = a*x + b that satisfies, at t=0,

        left :  u(0) + u_x(0) = g0
        right:  u(L) + u_x(L) = 0

    Solving the 2x2 system gives  a = -g0/L,  b = g0*(L+1)/L.
    (When g0 = 0 this reduces to the zero function.)
    """
    a = -g0 / L
    b = g0 * (L + 1.0) / L
    return a * x + b, a, b


# ── Fixed parameters ──────────────────────────────────────────────────────────
PARAMS = {
    "alpha": 0.01, "beta": 0.03,
    "L": 1.0, "Nx": 101,           # x grid: 101 points
    "t_end": 1.0, "dt": 1e-4,      # solver timestep (unchanged)
    "n_t_save": 101,               # saved t grid: 101 points (0 ... 1)
}
PARAMS["save_interval"] = PARAMS["t_end"] / (PARAMS["n_t_save"] - 1)

# ── Left boundary forcing g(t) (the 3 functions as functions of t) ────────────
CASES = [
    {"name": "ID_01", "g_expr": "2 * sin(t)", "g_func": lambda t: 2 * np.sin(t)},
    {"name": "ID_02", "g_expr": "exp(-t)",    "g_func": lambda t: np.exp(-t)},
    {"name": "ID_03", "g_expr": "t**2",       "g_func": lambda t: t**2},
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def run_simulation(g_expr, g0, params):
    L, Nx = params["L"], params["Nx"]
    t_end, dt = params["t_end"], params["dt"]

    x          = np.linspace(0, L, Nx)
    u0, a, b   = linear_ic_robin(x, g0, L)   # straight line satisfying Robin BC at t=0
    grid       = pde.CartesianGrid([[0, L]], [Nx])
    state      = pde.ScalarField(grid, data=u0)

    # Robin form  u_x + u = g  on both ends. Because py-pde's "mixed" uses the
    # OUTWARD normal (-u_x at the left, +u_x at the right), the + form needs
    #   left : value=-1, const=-g(t)   ->  u_x(0) + u(0) = g(t)
    #   right: value=+1, const= 0      ->  u_x(L) + u(L) = 0
    bc = {"x-": {"type": "mixed_expression", "value": -1, "const": f"-({g_expr})"},
          "x+": {"type": "mixed_expression", "value":  1, "const": 0}}

    eq    = Heat1D(params["alpha"], params["beta"], bc, params["save_interval"])
    final = eq.solve(state, t_range=t_end, dt=dt, tracker=None, backend="numpy")

    if eq.history[-1]["t"] < t_end - dt:
        eq._args["t"] = float(t_end)
        u_f   = final.data.copy()
        ux_f  = eq._dx(u_f, args=eq._args)
        uxx_f = eq._laplace(u_f, args=eq._args)
        ut_f  = params["alpha"] * uxx_f + params["beta"] * u_f
        eq.history.append({"t": t_end, "u": u_f, "ux": ux_f,
                           "uxx": uxx_f, "ut": ut_f})
    return eq.history, x, (a, b)


def save_json(name, g_expr, g0, ic_coeffs, params, out_dir):
    idx = int(name.split("_")[1])
    g_math = g_expr.replace("**", "^")           # python expr -> math display
    a, b = ic_coeffs
    ic_str = f"u(x,0) = {a:.6g}*x + {b:.6g}"
    description = (
        "1D heat equation u_t = 0.01*u_xx + 0.03*u with Robin boundary "
        "conditions at both ends. The left boundary (x=0) is driven by a "
        f"time-dependent source g(t) = {g_math}, giving the Robin condition "
        f"u(0,t) + u_x(0,t) = {g_math}. The right boundary (x=L=1) is a "
        "homogeneous Robin condition u(L,t) + u_x(L,t) = 0."
    )
    record = {
        "ode_id": 400 + idx,
        "pde_id": 400 + idx,
        "name": name,
        "description": description,
        "dimension": 1,
        "category": "Diffusion / Heat Equation",
        "equation": {"python": ["u_t = 0.01 * u_xx + 0.03 * u"]},
        "parameters": {
            "alpha": params["alpha"], "beta": params["beta"],
            "s_left": 1.0, "s_right": 1.0,
            "lambda_left": 1.0, "lambda_right": 1.0,
        },
        "boundary_conditions": {
            "type": "Robin",
            "left":  f"u(0,t) + u_x(0,t) = g(t),  g(t) = {g_math}",
            "right": "u(L,t) + u_x(L,t) = 0",
        },
        "left_forcing": {"python": g_expr},
        "initial_condition": {
            "type": "linear (satisfies Robin BC at t=0)",
            "python": ic_str,
            "a": ic_coeffs[0], "b": ic_coeffs[1],
        },
        "time_domain": {
            "t_start": 0.0, "t_end": params["t_end"], "t_ood_end": 10.0,
            "dt": params["dt"],
            "Nx": params["Nx"], "n_t_save": params["n_t_save"],
            "save_interval": params["save_interval"], "L": params["L"],
        },
    }
    path = os.path.join(out_dir, "json", f"{name}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fp:
        json.dump(record, fp, indent=2)
    return path


def save_csvs(history, x, name, out_dir):
    csv_dir = os.path.join(out_dir, "csv", name)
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


# ── Main ──────────────────────────────────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_06_24_2")

for case in CASES:
    name, g_expr = case["name"], case["g_expr"]
    g0 = float(case["g_func"](0.0))
    print(f"[{name}]  left g(t) = {g_expr}   (g(0) = {g0:g})")

    print("  running simulation ...")
    history, x, ic_coeffs = run_simulation(g_expr, g0, PARAMS)

    print(f"  IC: u(x,0) = {ic_coeffs[0]:.4g}*x + {ic_coeffs[1]:.4g}")
    print("  saving JSON ...")
    save_json(name, g_expr, g0, ic_coeffs, PARAMS, OUT_DIR)

    print(f"  saving CSVs  ({len(history)} t snapshots x {len(x)} x points) ...")
    save_csvs(history, x, name, OUT_DIR)
    print("  done.")

print(f"\nAll done -> {OUT_DIR}")
