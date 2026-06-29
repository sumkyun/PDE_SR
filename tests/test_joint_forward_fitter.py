import numpy as np

from pdesr.pde_solver import JointForwardFitter, _Solver


def _basis_func(xs, _x1, params):
    params = np.asarray(params, dtype=float)
    return params[0] * np.sin(np.pi * xs) + params[1] * np.cos(np.pi * xs)


def _make_raw(alpha=0.025, beta=0.02, lam=1.2, g=0.7, eta=(0.12, -0.04)):
    xs = np.linspace(0.0, 1.0, 31)
    ts = np.linspace(0.0, 0.08, 9)
    source = eta[0] * np.sin(np.pi * xs) + eta[1] * np.cos(np.pi * xs)
    ic = 0.2 * np.sin(np.pi * xs) + 0.1 * np.cos(2.0 * np.pi * xs)
    solver = _Solver(
        xs,
        float(ts[1] - ts[0]),
        len(ts),
        alpha,
        beta,
        1.0,
        1.0,
        lam,
        1e-4,
    )
    U = solver.solve(ic, source, g)
    return {"in_dist": (ts, xs, U), "ood": (ts, xs, U)}, source


def _source_from_eta(xs, eta):
    return eta[0] * np.sin(np.pi * xs) + eta[1] * np.cos(np.pi * xs)


def test_joint_forward_fitter_returns_identifiable_source_contract():
    raw, source_true = _make_raw()
    fitter = JointForwardFitter(
        raw,
        {"equation_kind": "heat", "s": 1.0},
        {"dt_solve": 1e-4, "joint_maxiter": 8},
    )

    result = fitter.fit_and_score(_basis_func, 2)

    assert result["scores"]["train"] >= 0.0
    assert np.isfinite(result["scores"]["train"])
    joint = result["joint_params"]
    assert joint["source_mode"] == "source_only"
    assert "gamma_display" in joint
    assert joint["gamma_display"] is None
    assert set(joint["identifiability_status"]).issuperset(
        {"source", "alpha", "beta", "lambda", "g"}
    )

    xs = raw["in_dist"][1]
    source_hat = _source_from_eta(xs, np.asarray(joint["eta"], dtype=float))
    denom = float(np.sum(source_true**2))
    source_nmse = float(np.sum((source_hat - source_true) ** 2) / denom)
    assert source_nmse < 5.0


def test_joint_forward_fitter_does_not_claim_unique_gamma_split():
    raw, _ = _make_raw(eta=(0.08, 0.03))
    fitter = JointForwardFitter(
        raw,
        {"equation_kind": "heat", "s": 1.0},
        {"dt_solve": 1e-4, "joint_maxiter": 2},
    )

    result = fitter.fit_and_score(_basis_func, 2)
    joint = result["joint_params"]

    assert joint["source_mode"] == "source_only"
    assert "eta" in joint
    assert joint.get("gamma_display") is None
    assert joint.get("f_display_coeffs") is None


def test_joint_forward_invalid_problem_kind_rejected():
    raw, _ = _make_raw()
    try:
        JointForwardFitter(raw, {"equation_kind": "wave"}, {"dt_solve": 1e-4})
    except ValueError as exc:
        assert "heat" in str(exc)
    else:
        raise AssertionError("wave joint_forward should be rejected in MVP")
