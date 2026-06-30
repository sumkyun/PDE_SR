from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DERIVATIVE_ARMS_PATH = ROOT / "experiments" / "09_strict_fxt_heat_benchmark" / "derivative_arms.py"


def _load_derivative_arms_module():
    spec = importlib.util.spec_from_file_location("strict_fxt_heat_derivative_arms", DERIVATIVE_ARMS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_observed_npz(path: Path, *, oracle_scale: float, metadata_text: str) -> None:
    t = np.linspace(0.0, 1.0, 6)
    x = np.linspace(0.0, 1.0, 7)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    u = np.sin(np.pi * xx) * (1.0 + 0.2 * tt)
    np.savez_compressed(
        path,
        t=t,
        x=x,
        u=u,
        train_mask=t <= 0.5,
        id_test_mask=(t > 0.5) & (t <= 0.75),
        ood_mask=t > 0.75,
        oracle_u_t=oracle_scale * np.ones_like(u),
        oracle_u_xx=-oracle_scale * np.ones_like(u),
        f=oracle_scale * np.ones_like(u),
        q=oracle_scale * np.ones_like(u),
        metadata_json=metadata_text,
    )


def test_arm_specs_include_all_g002_arms_and_no_truth_leakage_for_strict_arms() -> None:
    arms_mod = _load_derivative_arms_module()
    specs = {arm["name"]: arm for arm in arms_mod.arm_specs()}

    assert set(arms_mod.REQUIRED_G002_ARM_NAMES).issubset(specs)
    for name in arms_mod.STRICT_UTX_ARM_NAMES | {"joint_forward_baseline"}:
        arm = specs[name]
        assert arm["reads_oracle_derivatives"] is False
        assert arm["reads_true_formula"] is False
        assert arm["reads_true_coefficients"] is False
        assert arm["reads_hidden_sidecars"] is False
    assert specs["nn_pinn_ad_surrogate"]["trains_neural_surrogate"] is True
    assert specs["nn_pinn_ad_surrogate"]["uses_autodiff_derivatives"] is True
    assert specs["joint_forward_baseline"]["uses_derivative_target"] is False


def test_strict_observed_loader_and_fd_ignore_oracle_formula_and_sidecar_payloads(tmp_path: Path) -> None:
    arms_mod = _load_derivative_arms_module()
    a = tmp_path / "CASE_A.npz"
    b = tmp_path / "CASE_A_POISONED.npz"
    _write_observed_npz(a, oracle_scale=1.0, metadata_text='{"source_formula":"sin(pi*x)*t"}')
    _write_observed_npz(b, oracle_scale=999.0, metadata_text='{"source_formula":"POISON", "coefficients":{"c":999}}')

    observed_a = arms_mod.load_observed_case(a)
    observed_b = arms_mod.load_observed_case(b)
    assert observed_a.input_keys_read == arms_mod.STRICT_OBSERVED_KEYS
    assert not hasattr(observed_a, "oracle_u_t")
    assert not hasattr(observed_a, "metadata_json")

    raw_a = arms_mod.raw_finite_difference_fields(observed_a)
    raw_b = arms_mod.raw_finite_difference_fields(observed_b)
    smooth_a = arms_mod.smoothed_finite_difference_fields(observed_a)
    smooth_b = arms_mod.smoothed_finite_difference_fields(observed_b)

    np.testing.assert_allclose(raw_a["u_t"], raw_b["u_t"])
    np.testing.assert_allclose(raw_a["u_xx"], raw_b["u_xx"])
    np.testing.assert_allclose(smooth_a["u_t"], smooth_b["u_t"])
    np.testing.assert_allclose(smooth_a["u_xx"], smooth_b["u_xx"])
    assert raw_a["metadata"]["reads_oracle_derivatives"] is False
    assert smooth_a["metadata"]["reads_true_formula"] is False


def test_nn_pinn_ad_surrogate_smoke_trains_from_observed_u_only(tmp_path: Path) -> None:
    arms_mod = _load_derivative_arms_module()
    path = tmp_path / "CASE_NN.npz"
    _write_observed_npz(path, oracle_scale=123.0, metadata_text='{"source_formula":"POISON"}')
    observed = arms_mod.load_observed_case(path)

    result = arms_mod.nn_pinn_ad_surrogate_fields(observed, epochs=1, hidden=4, lr=1e-3, seed=7, device="cpu")

    assert result["arm"] == "nn_pinn_ad_surrogate"
    assert result["u_hat"].shape == observed.u.shape
    assert result["u_t"].shape == observed.u.shape
    assert result["u_xx"].shape == observed.u.shape
    assert result["metadata"]["reads_oracle_derivatives"] is False
    assert result["metadata"]["reads_true_formula"] is False
    assert result["metadata"]["uses_autodiff_derivatives"] is True
    assert result["metadata"]["full_physics_pinn"] is False
