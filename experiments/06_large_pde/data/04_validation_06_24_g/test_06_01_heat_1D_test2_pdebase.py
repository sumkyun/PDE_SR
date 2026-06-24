import numpy as np
import matplotlib.pyplot as plt
import numba
import pde


# 1D Heat equation in PDEBase form (same Heat1D pattern as the data generators).
#   u_t = alpha * u_xx + beta * u
# Forcing enters through a TIME-DEPENDENT Robin boundary condition
# (mixed_expression, const = sin(196*t)) -- structure mirrors
# test_06_01_heat_1D_test2.py, but PDEBase form and u/u_x/u_xx/u_t are
# extracted directly inside evolution_rate().


# -------------------------------
# Parameters
# -------------------------------
L = 1.0
Nx = 501
x = np.linspace(0, L, Nx)
alpha = 0.01
beta = 0.03
gamma = 0.02
t_end = 1.0
t_ood_end = 10.0
dt = 1e-4
save_interval = 0.001


# -------------------------------
# PDE class
# -------------------------------
class Heat1D(pde.PDEBase):
    """u_t = alpha * u_xx + beta * u, with (possibly time-dependent) BC.

    Compiled d_dx / laplace operators are built ONCE; the current time is
    passed each step via a reusable numba typed dict (args['t'] = t), so the
    time-dependent boundary condition is respected without recompiling.
    """

    def __init__(self, alpha, beta, bc, save_interval):
        super().__init__()
        self.alpha         = float(alpha)
        self.beta          = float(beta)
        self.bc            = bc
        self.save_interval = save_interval
        self.history       = []
        self._save_count   = 0          # integer counter -> no float drift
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
        self._args["t"] = float(t)            # update reusable typed dict
        u   = state.data
        ux  = self._dx(u, args=self._args)
        uxx = self._laplace(u, args=self._args)
        ut  = self.alpha * uxx + self.beta * u

        if t >= self._save_count * self.save_interval:
            self.history.append({"t": float(t), "u": u.copy(),
                                  "ux": ux.copy(), "uxx": uxx.copy(), "ut": ut.copy()})
            self._save_count += 1
        return pde.ScalarField(state.grid, data=ut)


# --------intial_data-------------

def random_ic_robin(
    x,
    lambda_left=1.0,
    lambda_right=1.0,
    g_left=0.0,
    g_right=0.0,
    mean=0.0,
    n_modes=15,
    amp=0.3,
    seed=None,
    s_left=1.0,
    s_right=1.0,
):
    """
    Generate random IC satisfying Robin BC:

        s_left  * u_x(x0) + lambda_left  * u(x0) = g_left
        s_right * u_x(xL) + lambda_right * u(xL) = g_right
    """

    rng = np.random.default_rng(seed)

    x0 = x[0]
    L = x[-1] - x[0]
    xi = (x - x0) / L

    u = mean * np.ones_like(xi)

    ux_left = 0.0
    ux_right = 0.0

    for k in range(1, n_modes + 1):
        coeff = rng.normal(scale=amp / k)
        phase = rng.uniform(0.0, 2.0 * np.pi)

        u += coeff * np.cos(k * np.pi * xi + phase)

        ux_left += coeff * (-(k * np.pi / L) * np.sin(phase))
        ux_right += coeff * (-(k * np.pi / L) * np.sin(k * np.pi + phase))

    u_left = u[0]
    u_right = u[-1]

    A = np.array([
        [s_left / L, 0.0],
        [s_right / L + lambda_right, 2.0 * s_right / L + lambda_right],
    ])

    b = np.array([
        g_left - (s_left * ux_left + lambda_left * u_left),
        g_right - (s_right * ux_right + lambda_right * u_right),
    ])

    c1, c2 = np.linalg.solve(A, b)

    u += c1 * xi + c2 * xi**2

    return u


def forcing_term(x):
    coeff_matrix = np.array([
        [ 0.6,  1.4],
        [ 1.4, -0.2],
        [-0.9,  2.5],
        [-1.2, -0.7],
    ])

    f = np.zeros_like(x, dtype=float)

    for k in range(1, coeff_matrix.shape[0] + 1):
        a_k = coeff_matrix[k - 1, 0]
        b_k = coeff_matrix[k - 1, 1]

        f += a_k * np.sin(2*k * np.pi * x) + b_k * np.cos(2*k * np.pi * x)

    return f


def forcing_term_h(x):
    coeff_matrix = np.array([
        [ 0.6,  1.4],
        [ 1.4, -0.2],
        [-0.9,  2.5],
        [-1.2, -0.7],
    ])

    f = np.zeros_like(x, dtype=float)

    for k in range(1, coeff_matrix.shape[0] + 1):
        a_k = coeff_matrix[k - 1, 0]
        b_k = coeff_matrix[k - 1, 1]

        f += a_k * np.sin(2*k * np.pi * x) + b_k * np.cos(2*k * np.pi * x)

    return f


u = random_ic_robin(
    x,
    lambda_left=1,
    lambda_right=1,
    g_left=0,
    g_right=0,
    s_left=1,
    s_right=1,
)

f = forcing_term(x)
f_h = forcing_term_h(x)


# -------------------------------
# Grid / Initial condition
# -------------------------------
grid = pde.CartesianGrid([[0, L]], [Nx])
state = pde.ScalarField(grid, data=u)


# -------------------------------
# Time-dependent Robin BC (mixed_expression)
# -------------------------------
bc_left  = {"type": "mixed_expression", "value": 1, "const": "sin(196*t)"}
bc_right = {"type": "mixed_expression", "value": 1, "const": 0}
bc = {"x-": bc_left, "x+": bc_right}


# -------------------------------
# Solve
# -------------------------------
eq = Heat1D(alpha=alpha, beta=beta, bc=bc, save_interval=save_interval)
final_state = eq.solve(state, t_range=t_end, dt=dt, tracker=None, backend="numpy")

# explicit Euler never calls evolution_rate at t_end -> append it manually
if eq.history[-1]["t"] < t_end - dt:
    eq._args["t"] = float(t_end)
    u_f   = final_state.data.copy()
    ux_f  = eq._dx(u_f, args=eq._args)
    uxx_f = eq._laplace(u_f, args=eq._args)
    ut_f  = alpha * uxx_f + beta * u_f
    eq.history.append({"t": t_end, "u": u_f, "ux": ux_f,
                       "uxx": uxx_f, "ut": ut_f})


# -------------------------------
# Extract u, u_x, u_xx, u_t (x,t)
# -------------------------------
times  = np.array([r["t"]   for r in eq.history])
u_xt   = np.stack([r["u"]   for r in eq.history])
ux_xt  = np.stack([r["ux"]  for r in eq.history])
uxx_xt = np.stack([r["uxx"] for r in eq.history])
ut_xt  = np.stack([r["ut"]  for r in eq.history])

uu = u_xt


# -------------------------------
# Plot 1: x-t heatmaps (u, u_x, u_xx, u_t)
# -------------------------------
fields = [(u_xt, "u"), (ux_xt, "u_x"), (uxx_xt, "u_xx"), (ut_xt, "u_t")]

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
for ax, (val, label) in zip(axes, fields):
    im = ax.imshow(val, extent=[x[0], x[-1], times[-1], times[0]], aspect="auto")
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(label)
fig.suptitle("1D Heat Equation: u, u_x, u_xx, u_t")
fig.tight_layout()
plt.show()


# -------------------------------
# Plot 2: initial vs final u
# -------------------------------
plt.title("u(x,0) vs u(x,1)")
plt.plot(x, u_xt[0, :], label="initial")
plt.plot(x, u_xt[-1, :], label="final")
plt.xlabel("x")
plt.legend()
plt.show()
