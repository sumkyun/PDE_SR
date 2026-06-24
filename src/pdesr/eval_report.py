"""Agent C — py-pde final-report evaluator.

After the SR loop recovers the forcing f(x) and boundary constant g, we
forward-solve the heat PDE with the EXACT same py-pde setup that produced the
data (see gen_data/test_06_01_heat_1D_backup.py) and compare the predicted
solution u_pred against the observed OOD solution u_obs on t in [0, 10].

Reported metrics (both normalized by the observed magnitude, 0 == perfect):

  nmse_ood     = sum_{i,j} (u_pred - u_obs)^2 / sum_{i,j} u_obs^2     # whole grid
  nmse_final_t = sum_j (u_pred[-1] - u_obs[-1])^2 / sum_j u_obs[-1]^2 # last slice (t=10)

Public contract:

  compute_ood_nmse(f_values, g, raw_ood, pde_params)
      -> {"nmse_ood": float|None, "nmse_final_t": float|None}

If py-pde is not installed, or the forward solve fails for any reason, we log a
warning and return {"nmse_ood": None, "nmse_final_t": None} so the caller can
still produce a report without crashing.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _score_nmse(u_pred, u_obs):
    """Return whole-grid and final-slice NMSE for aligned prediction/observation."""
    n = min(u_pred.shape[0], u_obs.shape[0])
    if n == 0:
        logger.warning(
            "OOD forward-solve produced no time slices; returning None NMSE values."
        )
        return {"nmse_ood": None, "nmse_final_t": None}

    u_pred = u_pred[:n]
    u_obs = u_obs[:n]

    denom_all = float(np.sum(u_obs ** 2))
    nmse_ood = None if denom_all == 0.0 else float(np.sum((u_pred - u_obs) ** 2) / denom_all)

    denom_final = float(np.sum(u_obs[-1] ** 2))
    nmse_final_t = (
        None
        if denom_final == 0.0
        else float(np.sum((u_pred[-1] - u_obs[-1]) ** 2) / denom_final)
    )
    return {"nmse_ood": nmse_ood, "nmse_final_t": nmse_final_t}


def _apply_robin_1d(u, dx, pde_params, g_left, g_right):
    """Apply s*u_x + lambda*u = g at both ends using 2nd-order one-sided u_x."""
    s_left = float(pde_params.get("s_left", pde_params.get("s", 1.0)))
    s_right = float(pde_params.get("s_right", pde_params.get("s", 1.0)))
    lam_left = float(pde_params.get("lambda_left", pde_params.get("lam", 1.0)))
    lam_right = float(pde_params.get("lambda_right", pde_params.get("lam", 1.0)))

    # left: s*(-3u0 + 4u1 - u2)/(2dx) + lam*u0 = g
    u[0] = (
        g_left - s_left * (4.0 * u[1] - u[2]) / (2.0 * dx)
    ) / (lam_left - 3.0 * s_left / (2.0 * dx))

    # right: s*(3uN - 4uN-1 + uN-2)/(2dx) + lam*uN = g
    u[-1] = (
        g_right - s_right * (-4.0 * u[-2] + u[-3]) / (2.0 * dx)
    ) / (lam_right + 3.0 * s_right / (2.0 * dx))


def solve_wave_1d(f_values, g, raw_ood, pde_params, dt_solve=None):
    """Explicit central-difference forward solve for 1D forced wave PDE.

    Solves

        u_tt = alpha*u_xx + beta*u + gamma*f(x)

    with Robin boundary ``s*u_x + lambda*u = g`` at both ends, observed OOD
    initial displacement ``u(0,x)``, and initial velocity from metadata
    (currently scalar, default 0).
    """
    ts, xs, U = raw_ood
    ts = np.asarray(ts, dtype=float)
    xs = np.asarray(xs, dtype=float)
    U = np.asarray(U, dtype=float)
    f_values = np.asarray(f_values, dtype=float)

    alpha = float(pde_params["alpha"])
    beta = float(pde_params["beta"])
    gamma = float(pde_params["gamma"])
    dx = float(xs[1] - xs[0])
    snapshot_dt = float(ts[1] - ts[0])
    if dt_solve is None:
        dt_solve = float(pde_params.get("dt_solve", pde_params.get("dt", 1e-4)))
    dt_solve = float(dt_solve)
    nsub = max(1, int(round(snapshot_dt / dt_solve)))
    dt = snapshot_dt / nsub

    g_left = float(pde_params.get("g_left_override", g))
    g_right = float(pde_params.get("g_right_override", g))
    v0 = float(pde_params.get("initial_velocity", pde_params.get("u_t(x,0)", 0.0)))

    source = gamma * f_values
    if source.shape != xs.shape:
        source = np.full_like(xs, float(source))

    def acceleration(u):
        acc = np.empty_like(u)
        uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
        acc[1:-1] = alpha * uxx + beta * u[1:-1] + source[1:-1]
        # Boundary acceleration is not used directly; boundary nodes are set by
        # the Robin constraint after every substep.
        acc[0] = acc[1]
        acc[-1] = acc[-2]
        return acc

    out = np.empty_like(U, dtype=float)
    u_curr = np.array(U[0], dtype=float).copy()
    _apply_robin_1d(u_curr, dx, pde_params, g_left, g_right)
    out[0] = u_curr

    # Initialize one substep using Taylor expansion with the specified initial
    # velocity, then use the standard leapfrog recurrence.
    u_next = u_curr.copy()
    acc0 = acceleration(u_curr)
    u_next[1:-1] = u_curr[1:-1] + dt * v0 + 0.5 * dt * dt * acc0[1:-1]
    _apply_robin_1d(u_next, dx, pde_params, g_left, g_right)
    u_prev = u_curr
    u_curr = u_next

    for snap in range(1, len(ts)):
        for sub in range(nsub):
            if snap == 1 and sub == 0:
                # u_curr already holds the first dt substep.
                continue
            acc = acceleration(u_curr)
            u_next = u_curr.copy()
            u_next[1:-1] = 2.0 * u_curr[1:-1] - u_prev[1:-1] + dt * dt * acc[1:-1]
            _apply_robin_1d(u_next, dx, pde_params, g_left, g_right)
            u_prev, u_curr = u_curr, u_next
        out[snap] = u_curr

    return out


def compute_wave_ood_nmse(f_values, g, raw_ood, pde_params):
    failed = {"nmse_ood": None, "nmse_final_t": None}
    try:
        u_pred = solve_wave_1d(f_values, g, raw_ood, pde_params)
        u_obs = np.asarray(raw_ood[2], dtype=float)
        return _score_nmse(u_pred, u_obs)
    except Exception as exc:
        logger.warning(
            "Wave OOD NMSE forward-solve failed (%s); returning None NMSE values.",
            exc,
            exc_info=True,
        )
        return failed


def compute_ood_nmse(f_values, g, raw_ood, pde_params):
    """Forward-solve the recovered PDE on the OOD horizon and score it.

    Parameters
    ----------
    f_values : array-like, shape (Nx,)
        Recovered forcing f(x) sampled on the spatial grid.
    g : float
        Recovered Robin boundary constant.
    raw_ood : tuple (ts, xs, U)
        ts : 1D array of OOD time labels (t in [0, 10]).
        xs : 1D array of spatial coordinates (x in [0, L], L = xs[-1]).
        U  : 2D array (n_t, Nx) of observed OOD solution u_obs(t_i, x_j).
    pde_params : dict
        Must contain "alpha", "beta", "gamma" (the PDE coefficients).

    Returns
    -------
    dict
        {"nmse_ood": float|None, "nmse_final_t": float|None}.
    """
    failed = {"nmse_ood": None, "nmse_final_t": None}

    if pde_params.get("equation_kind") == "wave":
        return compute_wave_ood_nmse(f_values, g, raw_ood, pde_params)

    try:
        # Imported here so a missing py-pde dependency degrades gracefully
        # instead of breaking import of this module.
        from pde import CartesianGrid, ScalarField, PDE, MemoryStorage
    except ImportError as exc:  # py-pde not installed
        logger.warning(
            "py-pde is not installed; skipping OOD NMSE forward-solve (%s). "
            "Install it via `pip install py-pde` to enable this metric.",
            exc,
        )
        return failed

    try:
        ts, xs, U = raw_ood

        ts = np.asarray(ts, dtype=float)
        xs = np.asarray(xs, dtype=float)
        U = np.asarray(U, dtype=float)
        f_values = np.asarray(f_values, dtype=float)

        # PDE coefficients (same names/values as the data generator).
        alpha = float(pde_params["alpha"])
        beta = float(pde_params["beta"])
        gamma = float(pde_params["gamma"])
        g = float(g)

        # Grid identical to the data generator: CartesianGrid([[0, L]], [Nx]).
        L = float(xs[-1])
        Nx = len(xs)
        grid = CartesianGrid([[0, L]], [Nx])

        # Forcing field and observed OOD initial condition.
        ff = ScalarField(grid, data=f_values)
        ic_field = ScalarField(grid, data=U[0])

        # Robin "mixed" BC with the recovered g: du/dn + value*u = const.
        # Left end uses value=-1/const=-g, right end value=1/const=g, matching
        # gen_data/test_06_01_heat_1D_backup.py exactly.
        bc_left = {"type": "mixed", "value": -1, "const": -g}
        bc_right = {"type": "mixed", "value": 1, "const": g}

        eq = PDE(
            {"u": f"{alpha} * laplace(u) + {beta} * u + {gamma}*ff"},
            bc={"x-": bc_left, "x+": bc_right},
            consts={"ff": ff},
        )

        # Solve over the full OOD horizon with the same dt and save interval.
        t_end = float(ts[-1])  # = 10.0 for OOD
        storage = MemoryStorage()
        eq.solve(
            ic_field,
            t_range=t_end,
            dt=1e-4,
            tracker=storage.tracker(0.01),
        )

        u_pred = np.array(storage.data)  # (n_t, Nx)

        return _score_nmse(u_pred, U)

    except Exception as exc:  # any failure in the forward solve / scoring
        logger.warning(
            "OOD NMSE forward-solve failed (%s); returning None NMSE values.",
            exc,
            exc_info=True,
        )
        return failed
