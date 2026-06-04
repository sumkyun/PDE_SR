import numpy as np
import matplotlib.pyplot as plt
import pde
from pde import CartesianGrid, ScalarField, FieldCollection, PDE, MemoryStorage


# Neumman bc, Fourier ic

# -------------------------------
# Parameters
# -------------------------------
L = 1.0
Nx = 101
x = np.linspace(0,L,Nx)
alpha = 0.01
beta = 0.03
gamma = 0.02
t_end = 5.0
dt = 1e-4
save_interval=0.01

#--------intial_data-------------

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

    If you define Robin as u_x + lambda*u = g at both ends,
    use s_left=1.0, s_right=1.0.

    If you use outward normal derivative:
        at left:  du/dn = -u_x
        at right: du/dn =  u_x
    use s_left=-1.0, s_right=1.0.
    """

    rng = np.random.default_rng(seed)

    x0 = x[0]
    L = x[-1] - x[0]
    xi = (x - x0) / L

    # Start with random Fourier-like function
    u = mean * np.ones_like(xi)

    # analytic boundary derivatives of random part
    ux_left = 0.0
    ux_right = 0.0

    for k in range(1, n_modes + 1):
        coeff = rng.normal(scale=amp / k)
        phase = rng.uniform(0.0, 2.0 * np.pi)

        u += coeff * np.cos(k * np.pi * xi + phase)

        # d/dx cos(k*pi*xi + phase)
        # = -(k*pi/L) sin(k*pi*xi + phase)
        ux_left += coeff * (-(k * np.pi / L) * np.sin(phase))
        ux_right += coeff * (-(k * np.pi / L) * np.sin(k * np.pi + phase))

    u_left = u[0]
    u_right = u[-1]

    # Add correction polynomial:
    #   p(xi) = c1*xi + c2*xi^2
    #
    # p(0) = 0
    # p(1) = c1 + c2
    # p_x(0) = c1 / L
    # p_x(L) = (c1 + 2*c2) / L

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

        f += a_k * np.sin(k * np.pi * x) + b_k * np.cos(k * np.pi * x)

    return f

u = random_ic_robin(
    x,
    lambda_left= 1,
    lambda_right= 1,
    g_left=1.43526,
    g_right=1.43526,
    s_left=1,
    s_right=1,
)

f = forcing_term(x)



# -------------------------------
# Grid
# -------------------------------
grid = CartesianGrid([[0, L]], [Nx])


# -------------------------------
# Initial condition
# -------------------------------
field = ScalarField(grid, data=u)
f0 = ScalarField(grid, data=f)


# -------------------------------
# Dirichlet BC
# u(0)=0, u(L)=1
# -------------------------------

bc_left =   {"type": "mixed", "value": -1, "const": -1.43526} #minus required
bc_right =  {"type": "mixed", "value": 1, "const": 1.43526}

#

# -------------------------------
# PDE
# -------------------------------
eq = PDE({"u": f"{alpha} * laplace(u) + {beta} * u + {gamma}*ff"},
         bc={"x-": bc_left, "x+": bc_right},
         consts={"ff": f0})


# -------------------------------
# Solve
# -------------------------------
storage = MemoryStorage()

eq.solve(
    field,
    t_range=t_end,
    dt=dt,
    tracker=storage.tracker(save_interval),
)


# -------------------------------
# Extract u(x,t)
# -------------------------------
times = np.array(storage.times)

# storage.data shape:
# usually (n_times, n_fields, Nx) for FieldCollection [u, v]
data = np.array(storage.data)

u_xt = data[:, :]   # take u only, not v
# v_xt = data[:, 1, :] # if you also want velocity


# -------------------------------
# Plot x-t heatmap
# -------------------------------
plt.figure(figsize=(8, 4))

plt.imshow(
    u_xt,
    extent=[x[0], x[-1], times[-1], times[0]],
    aspect="auto",
)

plt.colorbar(label="u(x,t)")
plt.xlabel("x")
plt.ylabel("t")
plt.title("1D Wave Equation: u(x,t)")
plt.show()

plt.plot(x,u_xt[0,:], label='initial')
plt.plot(x,u_xt[100,:], label = 'final')
plt.legend()
plt.show()
