"""GPU/CPU fitter for true ``f(t, x)`` synthetic PDE benchmarks.

The benchmark estimates heat-PDE scalars and the identifiable source
``q(t, x) = gamma * f(t, x)`` from either solver/oracle derivatives or raw
finite differences computed from the observed ``u(t, x)`` grid.

The primary metric is q-NMSE, because ``gamma`` and ``f`` are scale-ambiguous
unless an external normalization fixes one of them.  The fitter uses PyTorch on
CUDA when available, PyTorch on CPU otherwise, and a NumPy fallback only for
local environments where torch is not installed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, MutableMapping

import numpy as np


ArrayLike = Any


@dataclass(frozen=True)
class FxtDataset:
    """Canonical in-memory schema for a single f(t,x) benchmark case.

    Arrays ``u``, ``q_truth``, ``oracle_time_derivative``, and ``oracle_u_xx``
    may be full-grid ``(nt, nx)`` arrays.  The fitter uses the interior
    ``[1:-1, 1:-1]`` region so raw finite differences and oracle fields align.
    Boundary arrays are full-time ``(nt,)`` unless they already use the interior
    time grid ``(nt - 2,)``.
    """

    name: str
    ts: np.ndarray
    xs: np.ndarray
    u: np.ndarray
    q_truth: np.ndarray
    oracle_time_derivative: np.ndarray
    oracle_u_xx: np.ndarray
    truth: Mapping[str, float]
    equation_kind: str = "heat"
    oracle_ux_left: np.ndarray | None = None
    oracle_ux_right: np.ndarray | None = None
    g_left: np.ndarray | None = None
    g_right: np.ndarray | None = None
    s_left: float = 1.0
    s_right: float = 1.0
    gamma: float | None = None
    source_expression: str | None = None

    def validate(self) -> None:
        _as_1d("ts", self.ts, min_size=3)
        _as_1d("xs", self.xs, min_size=3)
        if self.u.shape != (self.ts.size, self.xs.size):
            raise ValueError(f"u shape {self.u.shape} must be (len(ts), len(xs))")
        if self.equation_kind != "heat":
            raise ValueError("task-2 fitter currently supports heat-style u_t equations")
        _interior_like("q_truth", self.q_truth, self.u.shape)
        _interior_like("oracle_time_derivative", self.oracle_time_derivative, self.u.shape)
        _interior_like("oracle_u_xx", self.oracle_u_xx, self.u.shape)
        for key in ("alpha", "beta"):
            if key not in self.truth:
                raise ValueError(f"truth is missing {key!r}")


def _as_float_array(name: str, value: ArrayLike) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_1d(name: str, value: ArrayLike, *, min_size: int) -> np.ndarray:
    arr = _as_float_array(name, value)
    if arr.ndim != 1 or arr.size < min_size:
        raise ValueError(f"{name} must be 1D with at least {min_size} points")
    return arr


def _uniform_step(name: str, values: np.ndarray) -> float:
    diffs = np.diff(values)
    if np.any(diffs == 0.0):
        raise ValueError(f"{name} contains duplicate grid points")
    step = float(diffs[0])
    if not np.allclose(diffs, step, rtol=1e-5, atol=1e-12):
        raise ValueError(f"{name} grid must be uniform")
    return step


def _interior_like(name: str, arr: np.ndarray, full_shape: tuple[int, int]) -> None:
    if arr.shape not in {full_shape, (full_shape[0] - 2, full_shape[1] - 2)}:
        raise ValueError(
            f"{name} shape {arr.shape} must be full-grid {full_shape} "
            f"or interior {(full_shape[0] - 2, full_shape[1] - 2)}"
        )


def _interior(arr: np.ndarray, full_shape: tuple[int, int]) -> np.ndarray:
    if arr.shape == full_shape:
        return np.asarray(arr[1:-1, 1:-1], dtype=float)
    return np.asarray(arr, dtype=float)


def _interior_time(arr: np.ndarray | None, nt: int) -> np.ndarray | None:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=float)
    if out.shape == (nt,):
        return out[1:-1]
    if out.shape == (nt - 2,):
        return out
    raise ValueError(f"boundary time array shape {out.shape} must be {(nt,)} or {(nt - 2,)}")


def nmse(pred: ArrayLike, truth: ArrayLike) -> float | None:
    pred_arr = np.asarray(pred, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    denom = float(np.sum(truth_arr**2))
    if denom == 0.0:
        return None
    return float(np.sum((pred_arr - truth_arr) ** 2) / denom)


def relative_abs_error(pred: float, truth: float) -> float | None:
    truth_abs = abs(float(truth))
    if truth_abs == 0.0:
        return None
    return abs(float(pred) - float(truth)) / truth_abs


def _analytic_demo_fields(ts: np.ndarray, xs: np.ndarray) -> dict[str, np.ndarray]:
    """Analytic heat-style fixture with genuinely time-dependent q(t,x)."""

    t = ts[:, None]
    x = xs[None, :]
    pi = math.pi
    exp = np.exp(-0.35 * t)
    boundary_exp = np.exp(-0.10 * t)
    spatial = np.sin(pi * x) + 0.30 * np.sin(2.0 * pi * x)
    transient = 0.12 * np.sin(1.7 * pi * t) * x * (1.0 - x)
    boundary_profile = 0.25 * boundary_exp * (1.0 + 0.40 * x)
    u = exp * spatial + transient + boundary_profile

    u_t = -0.35 * exp * spatial + 0.12 * 1.7 * pi * np.cos(1.7 * pi * t) * x * (1.0 - x)
    u_t = u_t - 0.10 * boundary_profile
    u_xx = exp * (-(pi**2) * np.sin(pi * x) - 0.30 * (2.0 * pi) ** 2 * np.sin(2.0 * pi * x))
    u_xx = u_xx + 0.12 * np.sin(1.7 * pi * t) * (-2.0) * np.ones_like(x)
    ux = exp * (pi * np.cos(pi * x) + 0.30 * 2.0 * pi * np.cos(2.0 * pi * x))
    ux = ux + 0.12 * np.sin(1.7 * pi * t) * (1.0 - 2.0 * x) + 0.10 * boundary_exp
    return {"u": u, "u_t": u_t, "u_xx": u_xx, "ux": ux}


def make_demo_dataset(nt: int = 35, nx: int = 41) -> FxtDataset:
    """Create a small deterministic f(t,x) benchmark fixture.

    This fallback is used only when worker-1's generator artifacts/API are not
    present.  It avoids legacy f(x)-only ID_01/06_large_pde data and exercises
    time-dependent q(t,x) recovery end to end.
    """

    ts = np.linspace(0.0, 0.4, nt)
    xs = np.linspace(0.0, 1.0, nx)
    truth = {"alpha": 0.07, "beta": -0.18, "lambda": 1.25}
    gamma = 0.60
    s_left = 1.0
    s_right = 1.0
    fields = _analytic_demo_fields(ts, xs)
    q = fields["u_t"] - truth["alpha"] * fields["u_xx"] - truth["beta"] * fields["u"]
    g_left = s_left * fields["ux"][:, 0] + truth["lambda"] * fields["u"][:, 0]
    g_right = s_right * fields["ux"][:, -1] + truth["lambda"] * fields["u"][:, -1]
    return FxtDataset(
        name="builtin_time_dependent_heat_demo",
        ts=ts,
        xs=xs,
        u=fields["u"],
        q_truth=q,
        oracle_time_derivative=fields["u_t"],
        oracle_u_xx=fields["u_xx"],
        truth=truth,
        equation_kind="heat",
        oracle_ux_left=fields["ux"][:, 0],
        oracle_ux_right=fields["ux"][:, -1],
        g_left=g_left,
        g_right=g_right,
        s_left=s_left,
        s_right=s_right,
        gamma=gamma,
        source_expression="q(t,x)=gamma*f(t,x)=u_t-alpha*u_xx-beta*u, analytic demo",
    )


def dataset_from_mapping(raw: Mapping[str, Any]) -> FxtDataset:
    """Normalize worker-1 generator output or JSON-like data to FxtDataset."""

    truth = dict(raw.get("truth", {}) or raw.get("parameters", {}) or {})
    if "lam" in truth and "lambda" not in truth:
        truth["lambda"] = truth["lam"]
    derivatives = raw.get("oracle_derivatives", {}) or raw.get("derivatives", {}) or {}
    boundary = raw.get("boundary", {}) or {}
    name = str(raw.get("name") or raw.get("case_id") or "fxt_case")
    return FxtDataset(
        name=name,
        ts=_as_float_array("ts", raw["ts"]),
        xs=_as_float_array("xs", raw["xs"]),
        u=_as_float_array("u", raw.get("u", raw.get("U"))),
        q_truth=_as_float_array("q_truth", raw.get("q_truth", raw.get("q", raw.get("gamma_f")))),
        oracle_time_derivative=_as_float_array(
            "oracle_time_derivative",
            raw.get("oracle_time_derivative", derivatives.get("time_derivative", derivatives.get("u_t"))),
        ),
        oracle_u_xx=_as_float_array("oracle_u_xx", raw.get("oracle_u_xx", derivatives.get("u_xx"))),
        truth={k: float(v) for k, v in truth.items() if k in {"alpha", "beta", "lambda"}},
        equation_kind=str(raw.get("equation_kind", "heat")),
        oracle_ux_left=None
        if raw.get("oracle_ux_left", boundary.get("ux_left")) is None
        else _as_float_array("oracle_ux_left", raw.get("oracle_ux_left", boundary.get("ux_left"))),
        oracle_ux_right=None
        if raw.get("oracle_ux_right", boundary.get("ux_right")) is None
        else _as_float_array("oracle_ux_right", raw.get("oracle_ux_right", boundary.get("ux_right"))),
        g_left=None
        if raw.get("g_left", boundary.get("g_left")) is None
        else _as_float_array("g_left", raw.get("g_left", boundary.get("g_left"))),
        g_right=None
        if raw.get("g_right", boundary.get("g_right")) is None
        else _as_float_array("g_right", raw.get("g_right", boundary.get("g_right"))),
        s_left=float(raw.get("s_left", truth.get("s_left", 1.0))),
        s_right=float(raw.get("s_right", truth.get("s_right", 1.0))),
        gamma=None if raw.get("gamma", truth.get("gamma")) is None else float(raw.get("gamma", truth.get("gamma"))),
        source_expression=raw.get("source_expression") or raw.get("f_expression"),
    )


def load_npz_dataset(path: Path) -> FxtDataset:
    with np.load(path, allow_pickle=True) as data:
        raw: dict[str, Any] = {key: data[key] for key in data.files}
    if "truth_json" in raw:
        raw["truth"] = json.loads(str(np.asarray(raw.pop("truth_json")).item()))
    if "metadata_json" in raw:
        metadata = json.loads(str(np.asarray(raw.pop("metadata_json")).item()))
        raw.update({k: v for k, v in metadata.items() if k not in raw})
    return dataset_from_mapping(raw)


def load_worker1_generator_dataset() -> FxtDataset | None:
    """Try known same-directory generator API names without hard-coupling to them."""

    module_names = (
        "experiments.08_fxt_gpu_benchmark.synthetic_generator",
        "experiments.08_fxt_gpu_benchmark.generate_fxt_dataset",
        "experiments.08_fxt_gpu_benchmark.generator",
    )
    function_names = ("make_task2_smoke_case", "make_synthetic_case", "generate_case", "build_case")
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for function_name in function_names:
            fn = getattr(module, function_name, None)
            if fn is None:
                continue
            try:
                case = fn()
            except TypeError:
                case = fn(seed=20260629)
            if hasattr(case, "to_dict"):
                case = case.to_dict()
            if hasattr(case, "__dict__") and not isinstance(case, Mapping):
                case = vars(case)
            if isinstance(case, Mapping):
                return dataset_from_mapping(case)
    return None


def load_dataset(dataset_npz: Path | None, *, allow_demo_fallback: bool) -> tuple[FxtDataset, str]:
    if dataset_npz is not None:
        dataset = load_npz_dataset(dataset_npz)
        dataset.validate()
        return dataset, f"npz:{dataset_npz}"
    dataset = load_worker1_generator_dataset()
    if dataset is not None:
        dataset.validate()
        return dataset, "worker1_generator_api"
    if allow_demo_fallback:
        dataset = make_demo_dataset()
        dataset.validate()
        return dataset, "builtin_demo_fallback_no_worker1_generator_present"
    raise RuntimeError("No dataset path supplied and no worker-1 generator API was importable")


def raw_finite_difference_fields(dataset: FxtDataset) -> dict[str, np.ndarray]:
    ts = dataset.ts
    xs = dataset.xs
    u = dataset.u
    dt = _uniform_step("ts", ts)
    dx = _uniform_step("xs", xs)
    time_derivative = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dt)
    u_xx = (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (dx * dx)
    ux_left = (-3.0 * u[1:-1, 0] + 4.0 * u[1:-1, 1] - u[1:-1, 2]) / (2.0 * dx)
    ux_right = (3.0 * u[1:-1, -1] - 4.0 * u[1:-1, -2] + u[1:-1, -3]) / (2.0 * dx)
    return {
        "time_derivative": np.asarray(time_derivative, dtype=float),
        "u_xx": np.asarray(u_xx, dtype=float),
        "ux_left": np.asarray(ux_left, dtype=float),
        "ux_right": np.asarray(ux_right, dtype=float),
    }


def oracle_derivative_fields(dataset: FxtDataset) -> dict[str, np.ndarray]:
    full_shape = dataset.u.shape
    return {
        "time_derivative": _interior(dataset.oracle_time_derivative, full_shape),
        "u_xx": _interior(dataset.oracle_u_xx, full_shape),
        "ux_left": _interior_time(dataset.oracle_ux_left, dataset.ts.size),
        "ux_right": _interior_time(dataset.oracle_ux_right, dataset.ts.size),
    }


def _torch_module() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ModuleNotFoundError:
        return None


def _select_backend(requested: str, device_request: str) -> dict[str, Any]:
    if requested not in {"auto", "torch", "numpy"}:
        raise ValueError("backend must be auto, torch, or numpy")
    torch = None if requested == "numpy" else _torch_module()
    if requested == "torch" and torch is None:
        raise RuntimeError("backend='torch' requested, but torch is not installed")
    if torch is None:
        return {
            "backend_used": "numpy_no_torch_fallback",
            "torch_available": False,
            "cuda_available": False,
            "device": "cpu",
            "torch": None,
        }
    cuda_available = bool(torch.cuda.is_available())
    if device_request == "cuda" and not cuda_available:
        raise RuntimeError("device='cuda' requested, but torch.cuda.is_available() is false")
    device = "cuda" if (device_request == "cuda" or (device_request == "auto" and cuda_available)) else "cpu"
    return {
        "backend_used": "torch",
        "torch_available": True,
        "cuda_available": cuda_available,
        "device": device,
        "torch": torch,
        "torch_version": getattr(torch, "__version__", None),
    }


def _fit_alpha_beta_numpy(time_derivative: np.ndarray, u_xx: np.ndarray, u: np.ndarray, q_truth: np.ndarray) -> tuple[float, float]:
    A = np.column_stack([u_xx.reshape(-1), u.reshape(-1)])
    y = (time_derivative - q_truth).reshape(-1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), float(coef[1])


def _fit_lambda_numpy(
    u: np.ndarray,
    ux_left: np.ndarray | None,
    ux_right: np.ndarray | None,
    g_left: np.ndarray | None,
    g_right: np.ndarray | None,
    s_left: float,
    s_right: float,
) -> float | None:
    if any(v is None for v in (ux_left, ux_right, g_left, g_right)):
        return None
    u_left = u[1:-1, 0]
    u_right = u[1:-1, -1]
    design = np.concatenate([u_left, u_right])
    target = np.concatenate([g_left - s_left * ux_left, g_right - s_right * ux_right])
    denom = float(np.dot(design, design))
    if denom == 0.0:
        return None
    return float(np.dot(design, target) / denom)


def _fit_alpha_beta_torch(
    torch: Any,
    device: str,
    time_derivative: np.ndarray,
    u_xx: np.ndarray,
    u: np.ndarray,
    q_truth: np.ndarray,
) -> tuple[float, float]:
    dtype = torch.float64
    A = torch.stack(
        [
            torch.as_tensor(u_xx.reshape(-1), dtype=dtype, device=device),
            torch.as_tensor(u.reshape(-1), dtype=dtype, device=device),
        ],
        dim=1,
    )
    y = torch.as_tensor((time_derivative - q_truth).reshape(-1), dtype=dtype, device=device)
    try:
        coef = torch.linalg.lstsq(A, y).solution
    except RuntimeError:
        coef = torch.linalg.pinv(A) @ y
    return float(coef[0].detach().cpu()), float(coef[1].detach().cpu())


def _fit_lambda_torch(
    torch: Any,
    device: str,
    u: np.ndarray,
    ux_left: np.ndarray | None,
    ux_right: np.ndarray | None,
    g_left: np.ndarray | None,
    g_right: np.ndarray | None,
    s_left: float,
    s_right: float,
) -> float | None:
    if any(v is None for v in (ux_left, ux_right, g_left, g_right)):
        return None
    dtype = torch.float64
    design_np = np.concatenate([u[1:-1, 0], u[1:-1, -1]])
    target_np = np.concatenate([g_left - s_left * ux_left, g_right - s_right * ux_right])
    design = torch.as_tensor(design_np, dtype=dtype, device=device)
    target = torch.as_tensor(target_np, dtype=dtype, device=device)
    denom = torch.dot(design, design)
    if float(denom.detach().cpu()) == 0.0:
        return None
    lam = torch.dot(design, target) / denom
    return float(lam.detach().cpu())


def fit_one_derivative_source(
    dataset: FxtDataset,
    derivative_source: str,
    *,
    backend: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    """Fit alpha/beta/lambda and q using one derivative source."""

    dataset.validate()
    full_shape = dataset.u.shape
    q_truth = _interior(dataset.q_truth, full_shape)
    u_interior = dataset.u[1:-1, 1:-1]
    if derivative_source == "oracle":
        fields = oracle_derivative_fields(dataset)
    elif derivative_source == "raw_fd":
        fields = raw_finite_difference_fields(dataset)
    else:
        raise ValueError("derivative_source must be oracle or raw_fd")

    backend_info = _select_backend(backend, device)
    if backend_info["backend_used"] == "torch":
        alpha, beta = _fit_alpha_beta_torch(
            backend_info["torch"],
            backend_info["device"],
            fields["time_derivative"],
            fields["u_xx"],
            u_interior,
            q_truth,
        )
        lam = _fit_lambda_torch(
            backend_info["torch"],
            backend_info["device"],
            dataset.u,
            fields["ux_left"],
            fields["ux_right"],
            _interior_time(dataset.g_left, dataset.ts.size),
            _interior_time(dataset.g_right, dataset.ts.size),
            dataset.s_left,
            dataset.s_right,
        )
    else:
        alpha, beta = _fit_alpha_beta_numpy(fields["time_derivative"], fields["u_xx"], u_interior, q_truth)
        lam = _fit_lambda_numpy(
            dataset.u,
            fields["ux_left"],
            fields["ux_right"],
            _interior_time(dataset.g_left, dataset.ts.size),
            _interior_time(dataset.g_right, dataset.ts.size),
            dataset.s_left,
            dataset.s_right,
        )

    q_hat = fields["time_derivative"] - alpha * fields["u_xx"] - beta * u_interior
    residual = fields["time_derivative"] - alpha * fields["u_xx"] - beta * u_interior - q_truth
    truth_alpha = float(dataset.truth["alpha"])
    truth_beta = float(dataset.truth["beta"])
    truth_lam = dataset.truth.get("lambda")
    metrics = {
        "alpha_abs_error": abs(alpha - truth_alpha),
        "alpha_rel_abs_error": relative_abs_error(alpha, truth_alpha),
        "beta_abs_error": abs(beta - truth_beta),
        "beta_rel_abs_error": relative_abs_error(beta, truth_beta),
        "lambda_abs_error": None if lam is None or truth_lam is None else abs(lam - float(truth_lam)),
        "lambda_rel_abs_error": None if lam is None or truth_lam is None else relative_abs_error(lam, float(truth_lam)),
        "q_nmse": nmse(q_hat, q_truth),
        "q_rmse": float(np.sqrt(np.mean((q_hat - q_truth) ** 2))),
        "q_mean_abs_error": float(np.mean(np.abs(q_hat - q_truth))),
        "pde_residual_mse_with_true_q": float(np.mean(residual**2)),
    }
    return {
        "derivative_source": derivative_source,
        "backend": {k: v for k, v in backend_info.items() if k != "torch"},
        "fit": {"alpha": alpha, "beta": beta, "lambda": lam},
        "truth": {
            "alpha": truth_alpha,
            "beta": truth_beta,
            "lambda": None if truth_lam is None else float(truth_lam),
            "gamma_display_only": dataset.gamma,
        },
        "metrics": metrics,
        "identifiability": {
            "primary_source": "q(t,x)=gamma*f(t,x)",
            "reason": "gamma and f are scale-ambiguous without an external normalization; q is directly identifiable.",
            "alpha_beta_fit_mode": "supervised_synthetic_oracle_source_target",
            "lambda_fit_mode": "least_squares_from_robin_g_trace" if lam is not None else "not_available_no_boundary_trace",
        },
    }


def run_benchmark(
    dataset: FxtDataset,
    *,
    backend: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    results = [
        fit_one_derivative_source(dataset, "oracle", backend=backend, device=device),
        fit_one_derivative_source(dataset, "raw_fd", backend=backend, device=device),
    ]
    return {
        "schema_version": 1,
        "case": dataset.name,
        "equation_kind": dataset.equation_kind,
        "grid": {"nt": int(dataset.ts.size), "nx": int(dataset.xs.size)},
        "dataset_source_expression": dataset.source_expression,
        "source_metric_policy": {
            "primary": "q_nmse",
            "q_definition": "q(t,x)=gamma*f(t,x)",
            "why_not_f_primary": "gamma/f scale ambiguity",
        },
        "arms": results,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def write_report(report: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-npz", type=Path, default=None, help="Optional worker-1/generated dataset .npz")
    parser.add_argument("--output", type=Path, default=Path("experiments/08_fxt_gpu_benchmark/outputs/task2_smoke_metrics.json"))
    parser.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--no-demo-fallback",
        action="store_true",
        help="Fail instead of using the built-in non-legacy f(t,x) demo when no generator API/path is present.",
    )
    args = parser.parse_args(argv)

    dataset, dataset_source = load_dataset(args.dataset_npz, allow_demo_fallback=not args.no_demo_fallback)
    report = run_benchmark(dataset, backend=args.backend, device=args.device)
    report["dataset_source"] = dataset_source
    write_report(report, args.output)
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke
    raise SystemExit(main())
