#!/usr/bin/env python3
"""Generate strict_v3 diverse forcing-function candidates.

This generator creates *symbolic skeletons* first, then samples numeric
parameters for each skeleton a bounded number of times.  Each skeleton yields at
most one candidate expression.  The output is a candidate cache consumable by
``gen_data/generate_strict_benchmarks.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


GENERATOR_ID = "gen_data/generate_strict_v3_diverse_candidates.py:v1"
DEFAULT_SEED = 20260609
DEFAULT_COUNT = 3000
DEFAULT_PREFIX = "STRICTV3D_SKEL"


def fmt(v: float) -> str:
    if abs(v) < 5e-12:
        return "0.0"
    return f"{v:.8g}"


def join_terms(terms: list[str]) -> str:
    expr = " + ".join(t for t in terms if t and not t.startswith("0.0*"))
    return expr.replace("+ -", "- ") if expr else "0.0"


def safe_eval(expr: str, xs: np.ndarray) -> np.ndarray:
    ns = {
        "x": xs,
        "pi": math.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "np": np,
    }
    out = eval(expr, {"__builtins__": {}}, ns)
    if np.isscalar(out):
        out = np.full_like(xs, float(out), dtype=float)
    return np.asarray(out, dtype=float)


def normalized(expr: str, rng: random.Random, xs: np.ndarray, *, target_range: tuple[float, float]) -> tuple[str, dict[str, float]]:
    vals = safe_eval(expr, xs)
    rms = float(np.sqrt(np.mean(vals**2)))
    if not np.isfinite(rms) or rms < 1e-9:
        scale = 1.0
    else:
        scale = rng.uniform(*target_range) / rms
    scaled = f"({fmt(scale)})*({expr})"
    vals2 = safe_eval(scaled, xs)
    return scaled, grid_stats(vals2, scale=scale)


def grid_stats(vals: np.ndarray, *, scale: float | None = None) -> dict[str, float]:
    stats = {
        "rms": float(np.sqrt(np.mean(vals**2))),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "max_abs": float(np.max(np.abs(vals))),
        "mean": float(np.mean(vals)),
    }
    if scale is not None:
        stats["scale"] = float(scale)
    return stats


def _zero_crossings(vals: np.ndarray) -> int:
    centered = vals - float(np.mean(vals))
    signs = np.sign(centered)
    signs[signs == 0.0] = 1.0
    return int(np.sum(signs[1:] != signs[:-1]))


def _peak_count(vals: np.ndarray) -> int:
    d = np.diff(vals)
    if len(d) < 2:
        return 0
    return int(np.sum((d[:-1] > 0.0) & (d[1:] <= 0.0)) + np.sum((d[:-1] < 0.0) & (d[1:] >= 0.0)))


def classify_shape(vals: np.ndarray) -> dict[str, Any]:
    abs_vals = np.abs(vals)
    max_abs = max(float(np.max(abs_vals)), 1e-12)
    active_frac = float(np.mean(abs_vals >= 0.30 * max_abs))
    n = len(vals)
    edge_n = max(2, n // 10)
    total_energy = max(float(np.sum(abs_vals**2)), 1e-12)
    edge_energy = float((np.sum(abs_vals[:edge_n] ** 2) + np.sum(abs_vals[-edge_n:] ** 2)) / total_energy)
    zc = _zero_crossings(vals)
    peaks = _peak_count(vals)
    tv = float(np.sum(np.abs(np.diff(vals))) / max(float(np.sqrt(np.mean(vals**2))), 1e-12))

    if edge_energy >= 0.45:
        shape_token = "SEDGE"
        locality = "edge_concentrated"
    elif active_frac <= 0.28:
        shape_token = "SLOC"
        locality = "localized"
    elif zc >= 10 or peaks >= 12:
        shape_token = "SOSC"
        locality = "oscillatory"
    elif active_frac >= 0.65 and zc <= 4:
        shape_token = "SGLOB"
        locality = "global_smooth"
    elif tv >= 80.0:
        shape_token = "SSHARP"
        locality = "sharp_transition"
    else:
        shape_token = "SMIX"
        locality = "mixed"

    return {
        "shape_bucket": shape_token,
        "shape_label": locality,
        "active_fraction": active_frac,
        "edge_energy_fraction": edge_energy,
        "zero_crossings": zc,
        "peak_count": peaks,
        "total_variation_over_rms": tv,
    }


def expression_quality_ok(vals: np.ndarray) -> tuple[bool, str]:
    if not np.all(np.isfinite(vals)):
        return False, "nonfinite_candidate"
    stats = grid_stats(vals)
    if stats["rms"] < 1.0e-4:
        return False, "near_zero_candidate"
    if stats["std"] / max(stats["rms"], 1e-12) < 0.03:
        return False, "near_constant_candidate"
    if stats["max_abs"] / max(stats["rms"], 1e-12) > 35.0:
        return False, "too_spiky_candidate"
    return True, "accepted"


@dataclass(frozen=True)
class Skeleton:
    family: str
    grammar_bucket: str
    signature: str
    config: dict[str, Any]


def _choice_tuple(rng: random.Random, values: list[Any], kmin: int, kmax: int) -> tuple[Any, ...]:
    k = rng.randint(kmin, min(kmax, len(values)))
    return tuple(sorted(rng.sample(values, k)))


def make_skeleton(rng: random.Random) -> Skeleton:
    family = rng.choice(
        [
            "poly_centered",
            "fourier_combo",
            "gaussian_mixture",
            "rational_mixture",
            "smooth_step_combo",
            "localized_wave_packet",
            "boundary_layer",
            "product_poly_fourier",
            "nested_trig_modulation",
            "multiscale_hybrid",
            "chirp_phase",
            "sqrt_boundary_mix",
        ]
    )
    if family == "poly_centered":
        powers = _choice_tuple(rng, list(range(0, 8)), 2, 5)
        envelope = rng.choice(["none", "x1mx", "left", "right"])
        cfg = {"powers": powers, "envelope": envelope}
        gb = "GPOLY"
    elif family == "fourier_combo":
        terms = tuple(sorted((rng.choice(["sin", "cos"]), k) for k in _choice_tuple(rng, list(range(1, 14)), 2, 7)))
        phase = rng.choice(["none", "linear", "weak_mod"])
        cfg = {"terms": terms, "phase": phase}
        gb = "GFOUR"
    elif family == "gaussian_mixture":
        n = rng.randint(1, 5)
        bands = tuple(rng.sample(range(10), n))
        widths = tuple(rng.choice(["narrow", "mid", "wide"]) for _ in range(n))
        cfg = {"bands": bands, "widths": widths, "with_poly": rng.random() < 0.35}
        gb = "GGAUS"
    elif family == "rational_mixture":
        n = rng.randint(1, 4)
        bands = tuple(rng.sample(range(10), n))
        widths = tuple(rng.choice(["soft", "mid", "sharp"]) for _ in range(n))
        cfg = {"bands": bands, "widths": widths, "signed": rng.choice([True, False])}
        gb = "GRAT"
    elif family == "smooth_step_combo":
        n = rng.randint(1, 4)
        bands = tuple(sorted(rng.sample(range(1, 9), n)))
        sharp = tuple(rng.choice(["soft", "mid", "hard"]) for _ in range(n))
        cfg = {"bands": bands, "sharpness": sharp, "mode": rng.choice(["step_sum", "plateau", "terrace"])}
        gb = "GSTEP"
    elif family == "localized_wave_packet":
        cfg = {
            "center_band": rng.randrange(10),
            "width": rng.choice(["narrow", "mid", "wide"]),
            "carrier": rng.choice(["sin", "cos"]),
            "k": rng.randint(2, 16),
            "poly_power": rng.choice([0, 1, 2]),
        }
        gb = "GENVF"
    elif family == "boundary_layer":
        cfg = {
            "side": rng.choice(["left", "right", "both", "antisym"]),
            "width": rng.choice(["narrow", "mid", "wide"]),
            "carrier": rng.choice(["none", "sin", "cos"]),
            "k": rng.randint(1, 10),
        }
        gb = "GBND"
    elif family == "product_poly_fourier":
        cfg = {
            "powers": _choice_tuple(rng, list(range(1, 6)), 1, 3),
            "terms": tuple(sorted((rng.choice(["sin", "cos"]), k) for k in _choice_tuple(rng, list(range(1, 10)), 1, 4))),
            "envelope": rng.choice(["none", "x1mx", "sqrt"]),
        }
        gb = "GPROD"
    elif family == "nested_trig_modulation":
        cfg = {
            "outer": rng.choice(["sin", "cos"]),
            "k": rng.randint(1, 10),
            "inner": rng.choice(["sin", "cos"]),
            "m": rng.randint(1, 8),
            "with_poly": rng.random() < 0.5,
        }
        gb = "GCOMP"
    elif family == "multiscale_hybrid":
        cfg = {
            "low_terms": tuple(sorted((rng.choice(["sin", "cos"]), k) for k in _choice_tuple(rng, list(range(1, 5)), 1, 3))),
            "high_k": rng.randint(7, 18),
            "local_band": rng.randrange(10),
            "component": rng.choice(["gaussian", "rational", "step"]),
        }
        gb = "GMSCL"
    elif family == "chirp_phase":
        cfg = {
            "fn": rng.choice(["sin", "cos"]),
            "k": rng.randint(1, 8),
            "q_class": rng.choice(["weak", "mid", "strong"]),
            "envelope": rng.choice(["none", "x1mx", "gaussian"]),
        }
        gb = "GCHIRP"
    else:
        cfg = {
            "terms": tuple(rng.choice(["sqrtx", "sqrt1mx", "sqrt_both", "sqrt_poly"]) for _ in range(rng.randint(1, 3))),
            "carrier": rng.choice(["none", "sin", "cos"]),
            "k": rng.randint(1, 8),
        }
        gb = "GSQRT"

    sig_payload = {"family": family, **cfg}
    signature = json.dumps(sig_payload, sort_keys=True, separators=(",", ":"))
    return Skeleton(family=family, grammar_bucket=gb, signature=signature, config=cfg)


def _coef(rng: random.Random, lo: float = 0.35, hi: float = 2.4) -> float:
    return rng.choice([-1.0, 1.0]) * rng.uniform(lo, hi)


def _center_from_band(rng: random.Random, band: int) -> float:
    lo = 0.05 + 0.09 * int(band)
    hi = min(0.95, lo + 0.08)
    return rng.uniform(lo, hi)


def _width(rng: random.Random, cls: str) -> float:
    if cls in {"narrow", "sharp"}:
        return rng.uniform(0.035, 0.085)
    if cls in {"wide", "soft"}:
        return rng.uniform(0.16, 0.30)
    return rng.uniform(0.08, 0.17)


def _sharpness(rng: random.Random, cls: str) -> float:
    if cls == "soft":
        return rng.uniform(8.0, 18.0)
    if cls == "hard":
        return rng.uniform(38.0, 75.0)
    return rng.uniform(18.0, 38.0)


def render_expression(skel: Skeleton, rng: random.Random) -> tuple[str, dict[str, Any]]:
    cfg = skel.config
    family = skel.family
    params: dict[str, Any] = {}
    if family == "poly_centered":
        terms = []
        for p in cfg["powers"]:
            c = _coef(rng, 0.25, 2.0) / max(1.0, float(p) ** 0.35)
            base = "1" if p == 0 else ("(x - 0.5)" if p == 1 else f"(x - 0.5)**{p}")
            terms.append(f"{fmt(c)}*{base}")
        expr = join_terms(terms)
        if cfg["envelope"] == "x1mx":
            expr = f"(x*(1 - x))*({expr})"
        elif cfg["envelope"] == "left":
            expr = f"(1 - x)*({expr})"
        elif cfg["envelope"] == "right":
            expr = f"x*({expr})"
    elif family == "fourier_combo":
        terms = []
        phase_shift = rng.uniform(-0.35, 0.35) if cfg["phase"] in {"linear", "weak_mod"} else 0.0
        mod = rng.uniform(-0.45, 0.45) if cfg["phase"] == "weak_mod" else 0.0
        for fn, k in cfg["terms"]:
            c = _coef(rng, 0.25, 2.2) / (float(k) ** 0.25)
            arg = f"{k}*pi*x"
            if phase_shift:
                arg = f"({arg} + {fmt(phase_shift)})"
            if mod:
                arg = f"({arg} + {fmt(mod)}*sin(pi*x))"
            terms.append(f"{fmt(c)}*{fn}({arg})")
        expr = join_terms(terms)
        params = {"phase_shift": phase_shift, "phase_mod": mod}
    elif family == "gaussian_mixture":
        terms = []
        bumps = []
        for band, width_cls in zip(cfg["bands"], cfg["widths"]):
            c = _center_from_band(rng, int(band))
            sig = _width(rng, str(width_cls))
            a = _coef(rng)
            terms.append(f"{fmt(a)}*exp(-((x - {fmt(c)})/{fmt(sig)})**2)")
            bumps.append({"center": c, "sigma": sig, "A": a})
        expr = join_terms(terms)
        if cfg.get("with_poly"):
            pcoef = _coef(rng, 0.2, 1.0)
            expr = f"({expr}) + {fmt(pcoef)}*(x - 0.5)"
            params["poly_coef"] = pcoef
        params["bumps"] = bumps
    elif family == "rational_mixture":
        terms = []
        rats = []
        for band, width_cls in zip(cfg["bands"], cfg["widths"]):
            c = _center_from_band(rng, int(band))
            width = {"soft": rng.uniform(4.0, 18.0), "mid": rng.uniform(18.0, 55.0), "sharp": rng.uniform(55.0, 130.0)}[str(width_cls)]
            a = _coef(rng)
            terms.append(f"{fmt(a)}/(1 + {fmt(width)}*(x - {fmt(c)})**2)")
            rats.append({"center": c, "width": width, "A": a})
        expr = join_terms(terms)
        params["rational_terms"] = rats
    elif family == "smooth_step_combo":
        terms = []
        steps = []
        for band, sharp_cls in zip(cfg["bands"], cfg["sharpness"]):
            c = _center_from_band(rng, int(band))
            sharp = _sharpness(rng, str(sharp_cls))
            a = _coef(rng)
            terms.append(f"{fmt(a)}*(1/(1 + exp(-{fmt(sharp)}*(x - {fmt(c)}))))")
            steps.append({"center": c, "sharpness": sharp, "A": a})
        expr = join_terms(terms)
        if cfg["mode"] == "plateau" and len(steps) >= 2:
            left, right = sorted(steps[:2], key=lambda t: t["center"])
            a = _coef(rng)
            expr = (
                f"{fmt(a)}*((1/(1 + exp(-{fmt(left['sharpness'])}*(x - {fmt(left['center'])})))) "
                f"- (1/(1 + exp(-{fmt(right['sharpness'])}*(x - {fmt(right['center'])})))) )"
            )
        params["steps"] = steps
    elif family == "localized_wave_packet":
        c = _center_from_band(rng, int(cfg["center_band"]))
        sig = _width(rng, str(cfg["width"]))
        a = _coef(rng)
        carrier = cfg["carrier"]
        k = int(cfg["k"])
        poly = "1" if int(cfg["poly_power"]) == 0 else f"(x - {fmt(c)})**{int(cfg['poly_power'])}"
        expr = f"{fmt(a)}*exp(-((x - {fmt(c)})/{fmt(sig)})**2)*{poly}*{carrier}({k}*pi*x)"
        params = {"center": c, "sigma": sig, "A": a}
    elif family == "boundary_layer":
        sig = _width(rng, str(cfg["width"]))
        left = f"exp(-(x/{fmt(sig)})**2)"
        right = f"exp(-((1 - x)/{fmt(sig)})**2)"
        if cfg["side"] == "left":
            base = left
        elif cfg["side"] == "right":
            base = right
        elif cfg["side"] == "antisym":
            base = f"({left} - {right})"
        else:
            base = f"({left} + {right})"
        a = _coef(rng)
        if cfg["carrier"] == "none":
            expr = f"{fmt(a)}*{base}"
        else:
            expr = f"{fmt(a)}*{base}*{cfg['carrier']}({int(cfg['k'])}*pi*x)"
        params = {"sigma": sig, "A": a}
    elif family == "product_poly_fourier":
        poly_terms = []
        for p in cfg["powers"]:
            poly_terms.append(f"{fmt(_coef(rng, 0.2, 1.5))}*(x - 0.5)**{int(p)}")
        poly = join_terms(poly_terms)
        trig = join_terms([f"{fmt(_coef(rng, 0.25, 2.0))}*{fn}({int(k)}*pi*x)" for fn, k in cfg["terms"]])
        env = "1"
        if cfg["envelope"] == "x1mx":
            env = "x*(1 - x)"
        elif cfg["envelope"] == "sqrt":
            env = "sqrt(x + 0.001)*sqrt(1 - x + 0.001)"
        expr = f"({env})*({poly})*({trig})"
    elif family == "nested_trig_modulation":
        mod_amp = rng.uniform(0.15, 1.15)
        outer = cfg["outer"]
        inner = cfg["inner"]
        expr = f"{fmt(_coef(rng))}*{outer}({int(cfg['k'])}*pi*x + {fmt(mod_amp)}*{inner}({int(cfg['m'])}*pi*x))"
        if cfg.get("with_poly"):
            expr = f"({expr}) + {fmt(_coef(rng, 0.2, 1.0))}*(x - 0.5)**2"
        params = {"mod_amp": mod_amp}
    elif family == "multiscale_hybrid":
        low = join_terms([f"{fmt(_coef(rng, 0.2, 1.7))}*{fn}({int(k)}*pi*x)" for fn, k in cfg["low_terms"]])
        c = _center_from_band(rng, int(cfg["local_band"]))
        if cfg["component"] == "gaussian":
            local = f"{fmt(_coef(rng))}*exp(-((x - {fmt(c)})/{fmt(_width(rng, 'narrow'))})**2)*sin({int(cfg['high_k'])}*pi*x)"
        elif cfg["component"] == "rational":
            local = f"{fmt(_coef(rng))}/(1 + {fmt(rng.uniform(35, 110))}*(x - {fmt(c)})**2)*cos({int(cfg['high_k'])}*pi*x)"
        else:
            sharp = _sharpness(rng, "hard")
            local = f"{fmt(_coef(rng))}*(1/(1 + exp(-{fmt(sharp)}*(x - {fmt(c)}))))*sin({int(cfg['high_k'])}*pi*x)"
        expr = f"({low}) + ({local})"
        params = {"local_center": c}
    elif family == "chirp_phase":
        q_base = {"weak": rng.uniform(0.4, 1.2), "mid": rng.uniform(1.2, 2.6), "strong": rng.uniform(2.6, 5.0)}[str(cfg["q_class"])]
        phase = f"pi*({int(cfg['k'])}*x + {fmt(q_base)}*x**2)"
        expr = f"{fmt(_coef(rng))}*{cfg['fn']}({phase})"
        if cfg["envelope"] == "x1mx":
            expr = f"(x*(1 - x))*({expr})"
        elif cfg["envelope"] == "gaussian":
            c = rng.uniform(0.2, 0.8)
            sig = rng.uniform(0.12, 0.28)
            expr = f"exp(-((x - {fmt(c)})/{fmt(sig)})**2)*({expr})"
            params.update({"center": c, "sigma": sig})
        params["q"] = q_base
    else:
        terms = []
        for term in cfg["terms"]:
            a = _coef(rng, 0.2, 1.8)
            if term == "sqrtx":
                base = "sqrt(x + 0.001)"
            elif term == "sqrt1mx":
                base = "sqrt(1 - x + 0.001)"
            elif term == "sqrt_poly":
                base = "sqrt(x + 0.001)*(x - 0.5)"
            else:
                base = "sqrt(x + 0.001)*sqrt(1 - x + 0.001)"
            terms.append(f"{fmt(a)}*{base}")
        expr = join_terms(terms)
        if cfg["carrier"] != "none":
            expr = f"({expr})*{cfg['carrier']}({int(cfg['k'])}*pi*x)"
    return expr, params


def _safe_token(text: str) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "", text.upper())
    return token[:16] or "UNK"


def make_diverse_candidates(
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    prefix: str = DEFAULT_PREFIX,
    resamples_per_skeleton: int = 8,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    xs = np.linspace(0.0, 1.0, 1001)
    candidates: list[dict[str, Any]] = []
    seen_signatures: set[str] = set()
    attempts = 0
    max_attempts = max(1000, count * 200)
    while len(candidates) < count and attempts < max_attempts:
        attempts += 1
        skel = make_skeleton(rng)
        if skel.signature in seen_signatures:
            continue
        # The skeleton is reserved before numeric sampling so duplicates are a
        # generation precondition, not a downstream survivor reason.
        seen_signatures.add(skel.signature)
        accepted_payload: dict[str, Any] | None = None
        numeric_rejections: list[str] = []
        for resample_idx in range(1, resamples_per_skeleton + 1):
            raw_expr, params = render_expression(skel, rng)
            try:
                raw_vals = safe_eval(raw_expr, xs)
            except Exception as exc:  # pragma: no cover - defensive artifact metadata
                numeric_rejections.append(f"eval_error:{type(exc).__name__}")
                continue
            ok, reason = expression_quality_ok(raw_vals)
            if not ok:
                numeric_rejections.append(reason)
                continue
            shape = classify_shape(raw_vals)
            target_range = (0.35, 1.65) if shape["shape_bucket"] in {"SEDGE", "SSHARP", "SOSC"} else (0.45, 2.80)
            scaled_expr, stats = normalized(raw_expr, rng, xs, target_range=target_range)
            accepted_payload = {
                "raw_expr": raw_expr,
                "scaled_expr": scaled_expr,
                "stats": stats,
                "shape": shape,
                "numeric_params": params,
                "resample_attempt": resample_idx,
                "numeric_rejections_before_accept": numeric_rejections,
            }
            break
        if accepted_payload is None:
            continue
        idx = len(candidates) + 1
        grammar_bucket = skel.grammar_bucket
        shape_bucket = str(accepted_payload["shape"]["shape_bucket"])
        case_bucket = f"{grammar_bucket}_{shape_bucket}"
        candidates.append(
            {
                "id": f"{prefix}_{idx:04d}",
                "family": skel.family,
                "difficulty": "diverse_strict_v3",
                "f": {"python": accepted_payload["scaled_expr"]},
                "raw_unscaled_expr": accepted_payload["raw_expr"],
                "skeleton": {
                    "id": f"{prefix}_SKELETON_{idx:04d}",
                    "signature": skel.signature,
                    "family": skel.family,
                    "grammar_bucket": grammar_bucket,
                    "config": skel.config,
                    "resamples_per_skeleton": int(resamples_per_skeleton),
                    "accepted_resample_attempt": int(accepted_payload["resample_attempt"]),
                    "numeric_rejections_before_accept": accepted_payload["numeric_rejections_before_accept"],
                },
                "diversity": {
                    "grammar_bucket": grammar_bucket,
                    "shape_bucket": shape_bucket,
                    "case_bucket": case_bucket,
                    "grammar_token": _safe_token(grammar_bucket),
                    "shape_token": _safe_token(shape_bucket),
                    "case_token": _safe_token(case_bucket),
                    "shape_features": accepted_payload["shape"],
                },
                "metadata": {
                    "generator": GENERATOR_ID,
                    "numeric_params": accepted_payload["numeric_params"],
                },
                "stats_on_unit_grid": accepted_payload["stats"],
                "compatible_namespace": ["x", "pi", "sin", "cos", "exp", "sqrt", "tan", "np"],
            }
        )
    if len(candidates) < count:
        raise RuntimeError(f"generated only {len(candidates)} unique diverse skeleton candidates out of requested {count}")
    return candidates


def family_counts(candidates: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cand in candidates:
        if key == "family":
            value = str(cand.get("family", "unknown"))
        else:
            value = str((cand.get("diversity") or {}).get(key, "unknown"))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def write_outputs(candidates: list[dict[str, Any]], *, json_out: Path, csv_out: Path, seed: int, resamples_per_skeleton: int) -> None:
    signatures = [str((cand.get("skeleton") or {}).get("signature")) for cand in candidates]
    payload = {
        "metadata": {
            "generator": GENERATOR_ID,
            "strict_version": "strict_v3_diverse",
            "candidate_budget": len(candidates),
            "seed": int(seed),
            "candidate_prefix": candidates[0]["id"].rsplit("_", 1)[0] if candidates else DEFAULT_PREFIX,
            "template_semantics": "distinct_symbolic_skeletons_with_limited_numeric_resampling",
            "resamples_per_skeleton": int(resamples_per_skeleton),
            "at_most_one_candidate_per_skeleton": True,
            "unique_skeleton_count": len(set(signatures)),
            "family_counts": family_counts(candidates, "family"),
            "grammar_bucket_counts": family_counts(candidates, "grammar_bucket"),
            "shape_bucket_counts": family_counts(candidates, "shape_bucket"),
            "llm_reruns": False,
        },
        "candidates": candidates,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "id",
                "family",
                "grammar_bucket",
                "shape_bucket",
                "case_bucket",
                "rms",
                "max_abs",
                "accepted_resample_attempt",
                "expr",
                "skeleton_signature",
            ],
        )
        writer.writeheader()
        for cand in candidates:
            div = cand["diversity"]
            stats = cand["stats_on_unit_grid"]
            skel = cand["skeleton"]
            writer.writerow(
                {
                    "id": cand["id"],
                    "family": cand["family"],
                    "grammar_bucket": div["grammar_bucket"],
                    "shape_bucket": div["shape_bucket"],
                    "case_bucket": div["case_bucket"],
                    "rms": f"{float(stats['rms']):.8g}",
                    "max_abs": f"{float(stats['max_abs']):.8g}",
                    "accepted_resample_attempt": skel["accepted_resample_attempt"],
                    "expr": cand["f"]["python"],
                    "skeleton_signature": skel["signature"],
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate strict_v3 diverse symbolic skeleton candidates")
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--resamples-per-skeleton", type=int, default=8)
    ap.add_argument("--json-out", default="data/benchmarks/strict_v3_diverse_300x2/f_candidates.json")
    ap.add_argument("--csv-out", default="data/benchmarks/strict_v3_diverse_300x2/f_candidates.csv")
    args = ap.parse_args()

    candidates = make_diverse_candidates(
        count=args.count,
        seed=args.seed,
        prefix=args.prefix,
        resamples_per_skeleton=args.resamples_per_skeleton,
    )
    write_outputs(
        candidates,
        json_out=Path(args.json_out),
        csv_out=Path(args.csv_out),
        seed=args.seed,
        resamples_per_skeleton=args.resamples_per_skeleton,
    )
    print(
        f"[done] candidates={len(candidates)} unique_skeletons="
        f"{len({(c.get('skeleton') or {}).get('signature') for c in candidates})} "
        f"json={args.json_out} csv={args.csv_out}"
    )


if __name__ == "__main__":
    main()
