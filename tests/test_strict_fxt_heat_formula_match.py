from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FORMULA_PATH = ROOT / "experiments" / "09_strict_fxt_heat_benchmark" / "formula_match_experiment.py"


def _load_formula_module():
    spec = importlib.util.spec_from_file_location("strict_fxt_heat_formula_match", FORMULA_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_greedy_nmse_search_stops_before_extra_terms_and_recovers_support() -> None:
    mod = _load_formula_module()
    t = np.linspace(0.0, 1.0, 9)
    x = np.linspace(0.0, 1.0, 10)
    terms = mod._candidate_terms(t, x)
    by_key = {term.match_key: term for term in terms}
    target = 1.7 * by_key["fourier_sin_pi_sin_2pit"].values + 0.65 * by_key["fourier_sin_3pi_cos_1p5pit"].values
    mask = np.ones_like(target, dtype=bool)

    result = mod.greedy_nmse_search(target, mask, terms, max_terms=5, min_improvement=1e-8)
    selected = [term.match_key for term in result["selected_terms"]]

    assert set(selected) == {"fourier_sin_pi_sin_2pit", "fourier_sin_3pi_cos_1p5pit"}
    assert len(result["trace"]) == 2
    assert mod._nmse(result["prediction"], target, mask) < 1e-12


def test_support_report_prioritizes_expression_match_over_nmse() -> None:
    mod = _load_formula_module()
    t = np.linspace(0.0, 1.0, 5)
    x = np.linspace(0.0, 1.0, 6)
    terms = mod._candidate_terms(t, x)
    selected = [term for term in terms if term.match_key in {"poly_base", "poly_t", "extra_const"}]
    report = mod._support_report("HFXT_POLY_001", selected, np.array([4.8, 1.68, 0.1]))

    assert report["matched_terms"] == ["poly_base", "poly_t"]
    assert report["missing_terms"] == ["poly_t2"]
    assert report["extra_terms"] == ["extra_const"]
    assert report["support_f1"] < 1.0
