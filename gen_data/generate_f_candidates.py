#!/usr/bin/env python3
"""Generate diverse forcing-function candidates for wave benchmarks.

This script does not solve the PDE. It only creates candidate f(x) expressions
that are compatible with the repo's restricted eval namespaces:
  x, pi, sin, cos, exp, sqrt, tan, np

Outputs by default:
  data/wave_f_candidates.json
  data/wave_f_candidates.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Callable

import numpy as np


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


def normalized(expr: str, rng: random.Random, xs: np.ndarray, target_range=(0.45, 2.80)) -> tuple[str, dict]:
    vals = safe_eval(expr, xs)
    rms = float(np.sqrt(np.mean(vals**2)))
    if not np.isfinite(rms) or rms < 1e-9:
        scale = 1.0
    else:
        scale = rng.uniform(*target_range) / rms
    scaled = f"({fmt(scale)})*({expr})"
    vals2 = safe_eval(scaled, xs)
    stats = {
        "scale": scale,
        "rms": float(np.sqrt(np.mean(vals2**2))),
        "min": float(np.min(vals2)),
        "max": float(np.max(vals2)),
        "max_abs": float(np.max(np.abs(vals2))),
        "mean": float(np.mean(vals2)),
    }
    return scaled, stats


def poly_candidate(rng: random.Random) -> tuple[str, dict]:
    deg = rng.randint(2, 5)
    terms = []
    for p in range(0, deg + 1):
        if p == 0 and rng.random() < 0.55:
            continue
        c = rng.uniform(-2.0, 2.0) / max(1, p**0.4)
        if abs(c) < 0.15:
            continue
        base = "1" if p == 0 else ("(x - 0.5)" if p == 1 else f"(x - 0.5)**{p}")
        terms.append(f"{fmt(c)}*{base}")
    return join_terms(terms), {"degree": deg}


def gaussian_candidate(rng: random.Random, n_bumps: int = 1) -> tuple[str, dict]:
    terms = []
    params = []
    for _ in range(n_bumps):
        A = rng.uniform(-2.5, 2.5)
        c = rng.uniform(0.12, 0.88)
        sig = rng.uniform(0.045, 0.22)
        terms.append(f"{fmt(A)}*exp(-((x - {fmt(c)})/{fmt(sig)})**2)")
        params.append({"A": A, "center": c, "sigma": sig})
    return join_terms(terms), {"bumps": params}


def rational_candidate(rng: random.Random, n_terms: int = 1) -> tuple[str, dict]:
    terms = []
    params = []
    for _ in range(n_terms):
        A = rng.uniform(-2.5, 2.5)
        c = rng.uniform(0.1, 0.9)
        width = rng.uniform(8.0, 90.0)
        terms.append(f"{fmt(A)}/(1 + {fmt(width)}*(x - {fmt(c)})**2)")
        params.append({"A": A, "center": c, "width": width})
    return join_terms(terms), {"terms": params}


def fourier_candidate(rng: random.Random, kmin: int, kmax: int, dense: bool) -> tuple[str, dict]:
    terms = []
    coeffs = []
    for k in range(kmin, kmax + 1):
        for fn in ("sin", "cos"):
            if dense or rng.random() < 0.55:
                c = rng.uniform(-2.2, 2.2) / (k ** 0.35)
                if abs(c) > 0.08:
                    terms.append(f"{fmt(c)}*{fn}({k}*pi*x)")
                    coeffs.append({"basis": f"{fn}{k}", "coef": c})
    if not terms:
        k = rng.randint(kmin, kmax)
        c = rng.uniform(0.8, 2.0) * rng.choice([-1, 1])
        terms.append(f"{fmt(c)}*sin({k}*pi*x)")
        coeffs.append({"basis": f"sin{k}", "coef": c})
    return join_terms(terms), {"kmin": kmin, "kmax": kmax, "coeffs": coeffs}


def logistic_candidate(rng: random.Random) -> tuple[str, dict]:
    # Smooth step/plateau using only exp, so it remains compatible with eval_f_gt.
    c1 = rng.uniform(0.12, 0.45)
    c2 = rng.uniform(0.55, 0.88)
    sharp1 = rng.uniform(12.0, 55.0)
    sharp2 = rng.uniform(12.0, 55.0)
    A = rng.uniform(-2.2, 2.2)
    if rng.random() < 0.5:
        expr = f"{fmt(A)}*(1/(1 + exp(-{fmt(sharp1)}*(x - {fmt(c1)}))))"
        meta = {"kind": "smooth_step", "A": A, "center": c1, "sharpness": sharp1}
    else:
        expr = (
            f"{fmt(A)}*((1/(1 + exp(-{fmt(sharp1)}*(x - {fmt(c1)})))) "
            f"- (1/(1 + exp(-{fmt(sharp2)}*(x - {fmt(c2)})))))"
        )
        meta = {"kind": "smooth_plateau", "A": A, "left": c1, "right": c2, "sharpness": [sharp1, sharp2]}
    return expr, meta


def envelope_candidate(rng: random.Random) -> tuple[str, dict]:
    A = rng.uniform(-2.5, 2.5)
    c = rng.uniform(0.15, 0.85)
    sig = rng.uniform(0.08, 0.28)
    k = rng.randint(2, 10)
    fn = rng.choice(["sin", "cos"])
    expr = f"{fmt(A)}*exp(-((x - {fmt(c)})/{fmt(sig)})**2)*{fn}({k}*pi*x)"
    return expr, {"A": A, "center": c, "sigma": sig, "basis": f"{fn}{k}"}


def mixed_candidate(rng: random.Random, kind: str) -> tuple[str, dict]:
    parts = []
    meta = {"parts": []}
    if kind in {"fourier_poly", "all"}:
        e, m = fourier_candidate(rng, 1, rng.randint(2, 5), dense=False)
        parts.append(e); meta["parts"].append({"family": "fourier", **m})
        e, m = poly_candidate(rng)
        parts.append(e); meta["parts"].append({"family": "polynomial", **m})
    if kind in {"bump_fourier", "all"}:
        e, m = gaussian_candidate(rng, rng.randint(1, 3))
        parts.append(e); meta["parts"].append({"family": "gaussian", **m})
        e, m = fourier_candidate(rng, 1, rng.randint(2, 6), dense=False)
        parts.append(e); meta["parts"].append({"family": "fourier", **m})
    if kind == "all":
        e, m = rational_candidate(rng, rng.randint(1, 2))
        parts.append(e); meta["parts"].append({"family": "rational", **m})
    return join_terms([f"({p})" for p in parts]), meta


FAMILY_BUILDERS: dict[str, Callable[[random.Random], tuple[str, dict]]] = {
    "polynomial": poly_candidate,
    "single_gaussian": lambda r: gaussian_candidate(r, 1),
    "multi_gaussian": lambda r: gaussian_candidate(r, r.randint(2, 4)),
    "rational": lambda r: rational_candidate(r, r.randint(1, 3)),
    "fourier_low": lambda r: fourier_candidate(r, 1, 4, dense=r.random() < 0.65),
    "fourier_high": lambda r: fourier_candidate(r, 5, 10, dense=r.random() < 0.35),
    "smooth_step": logistic_candidate,
    "localized_oscillation": envelope_candidate,
    "mixed_fourier_poly": lambda r: mixed_candidate(r, "fourier_poly"),
    "mixed_bump_fourier": lambda r: mixed_candidate(r, "bump_fourier"),
    "mixed_all": lambda r: mixed_candidate(r, "all"),
}


def make_candidates(count: int, seed: int, prefix: str) -> list[dict]:
    rng = random.Random(seed)
    xs = np.linspace(0.0, 1.0, 1001)
    families = list(FAMILY_BUILDERS)
    candidates = []
    for i in range(1, count + 1):
        # Cycle families for coverage, but shuffle within cycles.
        family = families[(i - 1) % len(families)]
        if (i - 1) % len(families) == 0:
            rng.shuffle(families)
            family = families[0]
        raw_expr, meta = FAMILY_BUILDERS[family](rng)
        target_range = (0.35, 1.50) if family in {"smooth_step", "fourier_high"} else (0.45, 2.80)
        expr, stats = normalized(raw_expr, rng, xs, target_range=target_range)
        # Basic difficulty labels for later selection.
        if family in {"polynomial", "single_gaussian", "fourier_low"}:
            difficulty = "easy_medium"
        elif family in {"multi_gaussian", "rational", "mixed_fourier_poly", "mixed_bump_fourier"}:
            difficulty = "medium"
        else:
            difficulty = "hard"
        candidates.append({
            "id": f"{prefix}_{i:03d}",
            "family": family,
            "difficulty": difficulty,
            "f": {"python": expr},
            "raw_unscaled_expr": raw_expr,
            "stats_on_unit_grid": stats,
            "metadata": meta,
            "compatible_namespace": ["x", "pi", "sin", "cos", "exp", "sqrt", "tan", "np"],
        })
    return candidates


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate diverse f(x) candidate expressions")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260604)
    ap.add_argument("--prefix", default="FCAND")
    ap.add_argument("--json-out", default="data/wave_f_candidates.json")
    ap.add_argument("--csv-out", default="data/wave_f_candidates.csv")
    args = ap.parse_args()

    candidates = make_candidates(args.count, args.seed, args.prefix)
    json_path = Path(args.json_out)
    csv_path = Path(args.csv_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "description": "Diverse f(x) candidates for forced 1D wave benchmarks. PDE solving/filtering is a later step.",
        "count": len(candidates),
        "seed": args.seed,
        "candidate_contract": "Expression must eval for scalar x in preprocess_pde.py and vector x in experiment_utils.py.",
        "candidates": candidates,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["id", "family", "difficulty", "rms", "min", "max", "max_abs", "expr"])
        for c in candidates:
            s = c["stats_on_unit_grid"]
            w.writerow([c["id"], c["family"], c["difficulty"], f"{s['rms']:.8g}", f"{s['min']:.8g}", f"{s['max']:.8g}", f"{s['max_abs']:.8g}", c["f"]["python"]])

    # Verify scalar compatibility too.
    scalar_ns = {"x": 0.37, "pi": math.pi, "sin": math.sin, "cos": math.cos, "exp": math.exp, "sqrt": math.sqrt, "tan": math.tan, "np": math}
    for c in candidates:
        val = eval(c["f"]["python"], {"__builtins__": {}}, scalar_ns)
        if not math.isfinite(float(val)):
            raise RuntimeError(f"non-finite scalar eval for {c['id']}")

    fam_counts = {}
    for c in candidates:
        fam_counts[c["family"]] = fam_counts.get(c["family"], 0) + 1
    print(f"wrote {json_path} and {csv_path}")
    print("family counts:")
    for fam, n in sorted(fam_counts.items()):
        print(f"  {fam}: {n}")


if __name__ == "__main__":
    main()
