#!/usr/bin/env python3
"""Derivative-arm harness for the strict f(t,x)-only heat suite.

This module is deliberately scoped to experiment 09.  Strict arms load only
observed ``(t, x, u)`` arrays from the generated NPZ files; oracle arrays,
metadata JSON, formulas, coefficients, and sidecars are evaluator-only and are
loaded through separate functions after arm outputs are frozen.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

STRICT_VERSION = "strict_fxt_heat_v1"
DEFAULT_SUITE_ROOT = Path(__file__).resolve().parent / "suite_v1"
DEFAULT_OUTPUT_SUBDIR = "derivative_arms"

STRICT_OBSERVED_KEYS = ("t", "x", "u", "train_mask", "id_test_mask", "ood_mask")
REQUIRED_G002_ARM_NAMES = (
    "oracle_derivatives",
    "raw_finite_difference",
    "smoothed_finite_difference",
    "nn_pinn_ad_surrogate",
    "joint_forward_baseline",
)
STRICT_UTX_ARM_NAMES = {"raw_finite_difference", "smoothed_finite_difference", "nn_pinn_ad_surrogate"}

DERIVATIVE_ARM_SPECS: list[dict[str, Any]] = [
    {
        "name": "oracle_derivatives",
        "kind": "oracle_upper_bound",
        "allowed_inputs": ["oracle_u_t", "oracle_u_xx", "t", "x", "u"],
        "reads_oracle_derivatives": True,
        "reads_true_formula": False,
        "reads_true_coefficients": False,
        "reads_hidden_sidecars": False,
        "uses_derivative_target": True,
        "strict_u_t_x_only": False,
        "purpose": "upper-bound derivative source for evaluator comparison only",
    },
    {
        "name": "raw_finite_difference",
        "kind": "strict_observed_derivative",
        "allowed_inputs": ["u", "t", "x", "finite_difference_config"],
        "reads_oracle_derivatives": False,
        "reads_true_formula": False,
        "reads_true_coefficients": False,
        "reads_hidden_sidecars": False,
        "uses_derivative_target": False,
        "strict_u_t_x_only": True,
        "finite_difference_config": {"time": "numpy_gradient_edge_order_2", "space_second": "gradient_of_gradient_edge_order_2"},
    },
    {
        "name": "smoothed_finite_difference",
        "kind": "strict_observed_derivative",
        "allowed_inputs": ["u", "t", "x", "smoothing_config", "finite_difference_config"],
        "reads_oracle_derivatives": False,
        "reads_true_formula": False,
        "reads_true_coefficients": False,
        "reads_hidden_sidecars": False,
        "uses_derivative_target": False,
        "strict_u_t_x_only": True,
        "smoothing_config": {"filter": "gaussian", "sigma_t": 1.0, "sigma_x": 1.0, "mode": "nearest"},
        "finite_difference_config": {"time": "numpy_gradient_edge_order_2", "space_second": "gradient_of_gradient_edge_order_2"},
    },
    {
        "name": "nn_pinn_ad_surrogate",
        "kind": "strict_observed_neural_ad_derivative",
        "allowed_inputs": ["u", "t", "x", "harness_config", "nn_training_config"],
        "reads_oracle_derivatives": False,
        "reads_true_formula": False,
        "reads_true_coefficients": False,
        "reads_hidden_sidecars": False,
        "uses_derivative_target": False,
        "strict_u_t_x_only": True,
        "trains_neural_surrogate": True,
        "uses_autodiff_derivatives": True,
        "full_physics_pinn": False,
        "physics_residual_used": False,
        "training_target": "observed_u_with_boundary_and_initial_points_only",
    },
    {
        "name": "joint_forward_baseline",
        "kind": "no_derivative_target_baseline",
        "allowed_inputs": ["u", "t", "x", "harness_config", "forward_solver_config"],
        "reads_oracle_derivatives": False,
        "reads_true_formula": False,
        "reads_true_coefficients": False,
        "reads_hidden_sidecars": False,
        "uses_derivative_target": False,
        "strict_u_t_x_only": True,
        "derivative_fields_emitted": False,
        "baseline": "zero-forcing no-derivative baseline; G004 reports formula-match search separately",
    },
]


@dataclass(frozen=True)
class ObservedCase:
    """Observed data visible to strict derivative arms."""

    name: str
    t: np.ndarray
    x: np.ndarray
    u: np.ndarray
    train_mask: np.ndarray
    id_test_mask: np.ndarray
    ood_mask: np.ndarray
    source_npz: str
    input_keys_read: tuple[str, ...] = STRICT_OBSERVED_KEYS


@dataclass(frozen=True)
class TruthCase:
    """Evaluator-only truth fields loaded after arm outputs are frozen."""

    name: str
    oracle_u_t: np.ndarray
    oracle_u_xx: np.ndarray
    f: np.ndarray | None
    q: np.ndarray | None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


def arm_specs() -> list[dict[str, Any]]:
    """Return a deep-copy of the G002 arm policy manifest."""

    return copy.deepcopy(DERIVATIVE_ARM_SPECS)


def strict_arm_names() -> set[str]:
    return set(STRICT_UTX_ARM_NAMES)


def load_observed_case(npz_path: Path) -> ObservedCase:
    """Load only ``(t, x, u)`` and split masks for strict arms.

    This function intentionally does not read ``metadata_json``, oracle arrays,
    true ``f``/``q``, source formulas, coefficients, or sidecars.
    """

    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as raw:
        arrays = {key: np.asarray(raw[key]) for key in STRICT_OBSERVED_KEYS}
    return ObservedCase(
        name=npz_path.stem,
        t=np.asarray(arrays["t"], dtype=float),
        x=np.asarray(arrays["x"], dtype=float),
        u=np.asarray(arrays["u"], dtype=float),
        train_mask=np.asarray(arrays["train_mask"], dtype=bool),
        id_test_mask=np.asarray(arrays["id_test_mask"], dtype=bool),
        ood_mask=np.asarray(arrays["ood_mask"], dtype=bool),
        source_npz=str(npz_path),
    )


def load_truth_case(npz_path: Path) -> TruthCase:
    """Load evaluator-only truth fields after strict arm outputs are frozen."""

    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as raw:
        f = np.asarray(raw["f"], dtype=float) if "f" in raw.files else None
        q = np.asarray(raw["q"], dtype=float) if "q" in raw.files else None
        return TruthCase(
            name=npz_path.stem,
            oracle_u_t=np.asarray(raw["oracle_u_t"], dtype=float),
            oracle_u_xx=np.asarray(raw["oracle_u_xx"], dtype=float),
            f=f,
            q=q,
        )


def _gradient_fields(t: np.ndarray, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_t = np.gradient(u, t, axis=0, edge_order=2)
    u_x = np.gradient(u, x, axis=1, edge_order=2)
    u_xx = np.gradient(u_x, x, axis=1, edge_order=2)
    return np.asarray(u_t, dtype=float), np.asarray(u_xx, dtype=float)


def raw_finite_difference_fields(case: ObservedCase) -> dict[str, Any]:
    u_t, u_xx = _gradient_fields(case.t, case.x, case.u)
    return {
        "arm": "raw_finite_difference",
        "u_t": u_t,
        "u_xx": u_xx,
        "metadata": {
            "input_keys_read": list(case.input_keys_read),
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "finite_difference_config": {"time": "numpy_gradient_edge_order_2", "space_second": "gradient_of_gradient_edge_order_2"},
        },
    }


def _smooth_u(u: np.ndarray, *, sigma_t: float, sigma_x: float, mode: str) -> np.ndarray:
    try:
        from scipy.ndimage import gaussian_filter  # type: ignore

        return np.asarray(gaussian_filter(u, sigma=(sigma_t, sigma_x), mode=mode), dtype=float)
    except ImportError:
        # Small deterministic compatibility path used only if scipy is unavailable.
        kernel = np.array([0.25, 0.5, 0.25], dtype=float)
        work = np.asarray(u, dtype=float)
        for axis in (0, 1):
            padded = np.pad(work, [(1, 1) if axis == 0 else (0, 0), (1, 1) if axis == 1 else (0, 0)], mode="edge")
            if axis == 0:
                work = kernel[0] * padded[:-2, :] + kernel[1] * padded[1:-1, :] + kernel[2] * padded[2:, :]
            else:
                work = kernel[0] * padded[:, :-2] + kernel[1] * padded[:, 1:-1] + kernel[2] * padded[:, 2:]
        return work


def smoothed_finite_difference_fields(
    case: ObservedCase,
    *,
    sigma_t: float = 1.0,
    sigma_x: float = 1.0,
    mode: str = "nearest",
) -> dict[str, Any]:
    u_smooth = _smooth_u(case.u, sigma_t=sigma_t, sigma_x=sigma_x, mode=mode)
    u_t, u_xx = _gradient_fields(case.t, case.x, u_smooth)
    return {
        "arm": "smoothed_finite_difference",
        "u_t": u_t,
        "u_xx": u_xx,
        "u_smooth": u_smooth,
        "metadata": {
            "input_keys_read": list(case.input_keys_read),
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "smoothing_config": {"filter": "gaussian", "sigma_t": sigma_t, "sigma_x": sigma_x, "mode": mode},
            "finite_difference_config": {"time": "numpy_gradient_edge_order_2", "space_second": "gradient_of_gradient_edge_order_2"},
        },
    }


def nn_pinn_ad_surrogate_fields(
    case: ObservedCase,
    *,
    epochs: int = 80,
    hidden: int = 48,
    lr: float = 2.0e-3,
    seed: int = 1234,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a strict observed-u neural surrogate and compute AD derivatives.

    This is a PINN-style AD surrogate for derivative extraction, not a full
    physics-residual PINN: it never reads oracle derivatives, formulas,
    coefficients, or PDE residual targets.
    """

    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    t = case.t.astype(np.float32)
    x = case.x.astype(np.float32)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    t_min, t_scale = float(t.min()), float(max(t.max() - t.min(), 1.0e-12))
    x_min, x_scale = float(x.min()), float(max(x.max() - x.min(), 1.0e-12))
    coords = np.stack([(tt.reshape(-1) - t_min) / t_scale, (xx.reshape(-1) - x_min) / x_scale], axis=1).astype(np.float32)
    target = case.u.reshape(-1, 1).astype(np.float32)

    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    target_t = torch.tensor(target, dtype=torch.float32, device=device)
    boundary_weight = np.ones_like(target, dtype=np.float32)
    boundary = (xx.reshape(-1, 1) <= x.min() + 1e-12) | (xx.reshape(-1, 1) >= x.max() - 1e-12) | (tt.reshape(-1, 1) <= t.min() + 1e-12)
    boundary_weight[boundary] = 2.0
    weight_t = torch.tensor(boundary_weight, dtype=torch.float32, device=device)

    model = torch.nn.Sequential(
        torch.nn.Linear(2, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, 1),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    final_loss = float("nan")
    for _ in range(max(0, int(epochs))):
        opt.zero_grad(set_to_none=True)
        pred = model(coords_t)
        loss = torch.mean(weight_t * (pred - target_t) ** 2)
        loss.backward()
        opt.step()
        final_loss = float(loss.detach().cpu().item())

    coords_ad = coords_t.detach().clone().requires_grad_(True)
    pred = model(coords_ad)
    grad = torch.autograd.grad(pred.sum(), coords_ad, create_graph=True)[0]
    u_t_norm = grad[:, 0:1]
    u_x_norm = grad[:, 1:2]
    grad2 = torch.autograd.grad(u_x_norm.sum(), coords_ad, create_graph=False)[0]
    u_xx_norm = grad2[:, 1:2]

    u_hat = pred.detach().cpu().numpy().reshape(case.u.shape)
    u_t = (u_t_norm.detach().cpu().numpy().reshape(case.u.shape) / t_scale).astype(float)
    u_xx = (u_xx_norm.detach().cpu().numpy().reshape(case.u.shape) / (x_scale * x_scale)).astype(float)

    return {
        "arm": "nn_pinn_ad_surrogate",
        "u_hat": u_hat.astype(float),
        "u_t": u_t,
        "u_xx": u_xx,
        "metadata": {
            "input_keys_read": list(case.input_keys_read),
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "trains_neural_surrogate": True,
            "uses_autodiff_derivatives": True,
            "full_physics_pinn": False,
            "physics_residual_used": False,
            "training_target": "observed_u_with_boundary_and_initial_points_only",
            "nn_training_config": {"epochs": int(epochs), "hidden": int(hidden), "lr": float(lr), "seed": int(seed), "device": device},
            "final_weighted_mse": final_loss,
        },
    }


def oracle_derivative_fields(truth: TruthCase) -> dict[str, Any]:
    return {
        "arm": "oracle_derivatives",
        "u_t": np.asarray(truth.oracle_u_t, dtype=float),
        "u_xx": np.asarray(truth.oracle_u_xx, dtype=float),
        "metadata": {
            "input_keys_read": ["oracle_u_t", "oracle_u_xx"],
            "reads_oracle_derivatives": True,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "purpose": "upper-bound evaluator-only derivative source",
        },
    }


def joint_forward_baseline(case: ObservedCase) -> dict[str, Any]:
    u_hat = np.zeros_like(case.u, dtype=float)
    return {
        "arm": "joint_forward_baseline",
        "u_hat": u_hat,
        "metadata": {
            "input_keys_read": list(case.input_keys_read),
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "uses_derivative_target": False,
            "derivative_fields_emitted": False,
            "baseline": "zero-forcing no-derivative baseline; no derivative target is consumed",
        },
    }


def _interior_mask(shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if shape[0] > 2 and shape[1] > 2:
        mask[1:-1, 1:-1] = True
    else:
        mask[:, :] = True
    return mask


def _nmse(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if mask is not None:
        pred = pred[mask]
        truth = truth[mask]
    denom = float(np.mean(truth**2))
    if denom <= 1.0e-20:
        return float(np.mean((pred - truth) ** 2))
    return float(np.mean((pred - truth) ** 2) / denom)


def _rmse(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if mask is not None:
        pred = pred[mask]
        truth = truth[mask]
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def _write_npz(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    for key, value in payload.items():
        if key == "metadata":
            arrays["metadata_json"] = json.dumps(_json_safe(value), sort_keys=True)
        elif isinstance(value, np.ndarray):
            arrays[key] = value
    np.savez_compressed(path, **arrays)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _evaluate_derivative_arm(case: ObservedCase, truth: TruthCase, fields: Mapping[str, Any]) -> dict[str, Any]:
    mask = _interior_mask(case.u.shape)
    metrics: dict[str, Any] = {"arm": fields["arm"], "case": case.name}
    if "u_t" in fields and "u_xx" in fields:
        metrics.update(
            {
                "u_t_nmse_vs_oracle": _nmse(np.asarray(fields["u_t"]), truth.oracle_u_t, mask),
                "u_xx_nmse_vs_oracle": _nmse(np.asarray(fields["u_xx"]), truth.oracle_u_xx, mask),
                "u_t_rmse_vs_oracle": _rmse(np.asarray(fields["u_t"]), truth.oracle_u_t, mask),
                "u_xx_rmse_vs_oracle": _rmse(np.asarray(fields["u_xx"]), truth.oracle_u_xx, mask),
                "evaluation_mask": "interior_time_and_space",
            }
        )
    if "u_hat" in fields:
        metrics["u_hat_nmse_vs_observed"] = _nmse(np.asarray(fields["u_hat"]), case.u)
    return metrics


def run_suite(
    suite_root: Path = DEFAULT_SUITE_ROOT,
    *,
    output_dir: Path | None = None,
    nn_epochs: int = 80,
    nn_hidden: int = 48,
    nn_lr: float = 2.0e-3,
    nn_seed: int = 1234,
    nn_device: str = "cpu",
    max_cases: int | None = None,
    skip_nn: bool = False,
    update_suite_summary: bool = True,
) -> dict[str, Any]:
    suite_root = Path(suite_root)
    output_dir = Path(output_dir) if output_dir is not None else suite_root / DEFAULT_OUTPUT_SUBDIR
    npz_paths = sorted((suite_root / "npz").glob("*.npz"))
    if max_cases is not None:
        npz_paths = npz_paths[: int(max_cases)]
    if not npz_paths:
        raise FileNotFoundError(f"no suite NPZ files under {suite_root / 'npz'}")

    manifest = {
        "suite_root": str(suite_root),
        "strict_version": STRICT_VERSION,
        "generated_at": _utc_now(),
        "leakage_boundary": {
            "strict_arms": sorted(STRICT_UTX_ARM_NAMES),
            "strict_loader_keys": list(STRICT_OBSERVED_KEYS),
            "forbidden_for_strict_arms": ["oracle_u_t", "oracle_u_xx", "f", "q", "metadata_json", "source_formula", "coefficients", "sidecars"],
            "evaluator_loads_truth_after_strict_no_truth_outputs_are_written": True,
            "oracle_upper_bound_written_after_truth_load": True,
        },
        "arms": arm_specs(),
    }
    _write_json(output_dir / "manifest.json", manifest)

    rows: list[dict[str, Any]] = []
    case_reports: list[dict[str, Any]] = []
    for npz_path in npz_paths:
        observed = load_observed_case(npz_path)
        case_dir = output_dir / observed.name
        case_rows: list[dict[str, Any]] = []

        strict_payloads: list[dict[str, Any]] = [
            raw_finite_difference_fields(observed),
            smoothed_finite_difference_fields(observed),
        ]
        if not skip_nn:
            strict_payloads.append(
                nn_pinn_ad_surrogate_fields(
                    observed,
                    epochs=nn_epochs,
                    hidden=nn_hidden,
                    lr=nn_lr,
                    seed=nn_seed,
                    device=nn_device,
                )
            )
        strict_payloads.append(joint_forward_baseline(observed))

        written_payloads: list[tuple[dict[str, Any], Path]] = []
        for payload in strict_payloads:
            arm = str(payload["arm"])
            suffix = "json" if arm == "joint_forward_baseline" else "npz"
            out_path = case_dir / f"{arm}.{suffix}"
            if suffix == "npz":
                _write_npz(out_path, payload)
            else:
                _write_json(out_path, payload)
            written_payloads.append((payload, out_path))

        truth = load_truth_case(npz_path)
        oracle_payload = oracle_derivative_fields(truth)
        oracle_path = case_dir / "oracle_derivatives.npz"
        _write_npz(oracle_path, oracle_payload)

        for payload, out_path in [(oracle_payload, oracle_path), *written_payloads]:
            arm = str(payload["arm"])
            metrics = _evaluate_derivative_arm(observed, truth, payload)
            metrics.update(
                {
                    "artifact": _display_path(out_path, suite_root),
                    "reads_oracle_derivatives": bool(payload["metadata"].get("reads_oracle_derivatives")),
                    "reads_true_formula": bool(payload["metadata"].get("reads_true_formula")),
                    "reads_true_coefficients": bool(payload["metadata"].get("reads_true_coefficients")),
                    "reads_hidden_sidecars": bool(payload["metadata"].get("reads_hidden_sidecars")),
                    "uses_derivative_target": bool(payload["metadata"].get("uses_derivative_target", arm == "oracle_derivatives")),
                    "input_keys_read": list(payload["metadata"].get("input_keys_read", [])),
                }
            )
            rows.append(metrics)
            case_rows.append(metrics)
        case_reports.append({"case": observed.name, "arms": case_rows})

    summary = {
        "suite_root": str(suite_root),
        "strict_version": STRICT_VERSION,
        "generated_at": _utc_now(),
        "case_count": len(npz_paths),
        "arm_count": len(REQUIRED_G002_ARM_NAMES),
        "required_arms": list(REQUIRED_G002_ARM_NAMES),
        "weak_form_status": "deferred",
        "full_physics_pinn_status": "deferred_first_pass",
        "manifest": _display_path(output_dir / "manifest.json", suite_root),
        "rows": rows,
        "cases": case_reports,
    }
    _write_json(output_dir / "summary.json", summary)

    if update_suite_summary:
        summary_path = suite_root / "summary.json"
        suite_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        suite_summary["derivative_arms"] = arm_specs()
        suite_summary["derivative_arms_manifest"] = _display_path(output_dir / "manifest.json", suite_root)
        suite_summary["derivative_arms_report"] = _display_path(output_dir / "summary.json", suite_root)
        suite_summary["weak_form_status"] = "deferred"
        suite_summary["full_physics_pinn_status"] = "deferred_first_pass"
        _write_json(summary_path, suite_summary)
    return summary


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--nn-epochs", type=int, default=80)
    parser.add_argument("--nn-hidden", type=int, default=48)
    parser.add_argument("--nn-lr", type=float, default=2.0e-3)
    parser.add_argument("--nn-seed", type=int, default=1234)
    parser.add_argument("--nn-device", default="cpu", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--skip-nn", action="store_true", help="debug-only: skip NN/PINN-AD arm execution")
    parser.add_argument("--no-update-suite-summary", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_suite(
        args.suite_root,
        output_dir=args.output_dir,
        nn_epochs=args.nn_epochs,
        nn_hidden=args.nn_hidden,
        nn_lr=args.nn_lr,
        nn_seed=args.nn_seed,
        nn_device=args.nn_device,
        max_cases=args.max_cases,
        skip_nn=args.skip_nn,
        update_suite_summary=not args.no_update_suite_summary,
    )
    print(json.dumps(_json_safe({"ok": True, "summary_path": str((Path(args.output_dir) if args.output_dir else Path(args.suite_root) / DEFAULT_OUTPUT_SUBDIR) / "summary.json"), **summary}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
