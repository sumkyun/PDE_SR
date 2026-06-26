"""Tests for strict_v3 runner derivative-source CLI plumbing."""

from __future__ import annotations

import sys

from tests.experiment_imports import strict_v3

runner = strict_v3.heat_llm_top_effect_runner


def test_derivative_source_default_preserves_sr_csv(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["heat_llm_top_effect_runner.py"])

    args = runner.parse_args()

    assert args.derivative_source == "sr_csv"
    config = runner.run_config(args, runner.DEFAULT_ROOT, ["HSTRICTV3D_GSTEPSMIX_0071"])
    assert config["derivative_source"] == "sr_csv"
    assert "sidecar_root" in config


def test_derivative_source_rhs_sidecar_is_configured(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "heat_llm_top_effect_runner.py",
            "--derivative-source",
            "rhs_sidecar",
            "--sidecar-root",
            "results/derivative_traces/strict_v3_diverse_300x2",
        ],
    )

    args = runner.parse_args()

    assert args.derivative_source == "rhs_sidecar"
    config = runner.run_config(args, runner.DEFAULT_ROOT, ["HSTRICTV3D_GSTEPSMIX_0071"])
    assert config["derivative_source"] == "rhs_sidecar"
    assert config["sidecar_root"].endswith("strict_v3_diverse_300x2")


def test_sampler_image_cli_collects_repeated_inputs(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "heat_llm_top_effect_runner.py",
            "--sampler-image",
            "figures/trace.png",
            "--sampler-image",
            "https://example.test/trace.webp",
        ],
    )

    args = runner.parse_args()

    assert args.sampler_image == [
        "figures/trace.png",
        "https://example.test/trace.webp",
    ]
