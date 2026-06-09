"""Strict_v2 term validator and prompt helpers for coefficient-free f terms."""
from __future__ import annotations

import ast
import json
import re
from typing import Any

ALLOWED_NP_FUNCS = {"sin", "cos", "tanh", "exp", "sqrt", "abs", "log"}
ALLOWED_NP_ATTRS = ALLOWED_NP_FUNCS | {"pi"}
ALLOWED_NAMES = {"x0", "np", "pi"}
COEFF_RE = re.compile(r"\b(?:params\s*\[|C\b)")


class TermValidationError(ValueError):
    pass


def _is_numeric_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_numeric_constant(node.operand)
    return False


def _contains_variable(node: ast.AST) -> bool:
    return any(isinstance(child, ast.Name) and child.id == "x0" for child in ast.walk(node))


def _root_embedded_coefficient(node: ast.AST) -> bool:
    """Detect obvious top-level fitted numeric multipliers like 0.25*sin(...)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if _is_numeric_constant(node.left) and _contains_variable(node.right):
            return True
        if _is_numeric_constant(node.right) and _contains_variable(node.left):
            return True
    return False


def validate_strict_v2_term(term: str) -> str:
    """Validate and return a normalized coefficient-free strict_v2 basis term.

    Numeric structural constants inside functions/shapes are allowed, but an
    obvious top-level numeric multiplier is rejected so coefficients remain fitted
    by the SR code rather than embedded by the LLM.
    """
    original = str(term or "").strip()
    if not original:
        raise TermValidationError("empty term")
    if COEFF_RE.search(original):
        raise TermValidationError("explicit coefficient placeholders are not allowed")
    try:
        parsed = ast.parse(original, mode="eval")
    except SyntaxError as exc:
        raise TermValidationError(f"syntax error: {exc.msg}") from exc
    if _root_embedded_coefficient(parsed.body):
        raise TermValidationError("top-level numeric fitted coefficient is not allowed")

    for node in ast.walk(parsed):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            raise TermValidationError(f"unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.Call):
            func = node.func
            if not isinstance(func, ast.Attribute) or not isinstance(func.value, ast.Name) or func.value.id != "np":
                raise TermValidationError("only np.<allowed_function>(...) calls are allowed")
            if func.attr not in ALLOWED_NP_FUNCS:
                raise TermValidationError(f"np.{func.attr} is not allowed")
        elif isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name) or node.value.id != "np" or node.attr not in ALLOWED_NP_ATTRS:
                raise TermValidationError(f"attribute {ast.unparse(node) if hasattr(ast, 'unparse') else node.attr} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id not in ALLOWED_NAMES:
                raise TermValidationError(f"name {node.id!r} is not allowed")
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise TermValidationError("only numeric constants are allowed")
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise TermValidationError(f"operator {type(node.op).__name__} is not allowed")
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                raise TermValidationError(f"unary operator {type(node.op).__name__} is not allowed")
        elif isinstance(node, (ast.Expression, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)):
            continue
        else:
            # Allow contexts already covered above; reject statements/containers/subscripts.
            if not isinstance(node, ast.operator):
                raise TermValidationError(f"unsupported syntax: {type(node).__name__}")
    return original


def validate_strict_v2_terms(terms: list[str], max_terms: int = 5) -> tuple[bool, str, list[str]]:
    if not terms:
        return False, "no terms proposed", []
    if len(terms) > max_terms:
        return False, f"too many terms ({len(terms)} > {max_terms})", []
    normalized: list[str] = []
    seen: set[str] = set()
    for term in terms:
        try:
            norm = validate_strict_v2_term(term)
        except TermValidationError as exc:
            return False, f"{term!r}: {exc}", []
        key = re.sub(r"\s+", "", norm)
        if key in seen:
            return False, f"duplicate term {term!r}", []
        seen.add(key)
        normalized.append(norm)
    return True, "", normalized


def validate_terms_for_evolution(terms, func_name: str, dim: int, max_params: int):
    ok, error, _ = validate_strict_v2_terms([str(t) for t in terms], max_terms=5)
    if not ok:
        return False, f"{func_name}: {error}"
    return True, ""


def extract_json_object(text: str) -> Any:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : i + 1])
    raise ValueError("unbalanced JSON response")


def normalize_ode_pairs(data: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(data, dict):
        raise ValueError("sampler JSON must be an object")
    pairs = data.get("ode_pairs")
    if pairs is None and "f" in data:
        pairs = [data]
    if not isinstance(pairs, list):
        raise ValueError("sampler JSON must contain ode_pairs list")
    normalized = []
    for idx, pair in enumerate(pairs):
        if not isinstance(pair, dict):
            continue
        items = pair.get("f") or pair.get("terms") or pair.get("candidate") or []
        if isinstance(items, str):
            items = [items]
        f_terms = []
        for item in items:
            if isinstance(item, dict):
                term = item.get("term") or item.get("expr") or item.get("expression")
                reasoning = item.get("reasoning") or item.get("reason") or "basis"
            else:
                term = str(item)
                reasoning = "basis"
            if term:
                f_terms.append({"term": str(term), "reasoning": str(reasoning)})
        normalized.append({"f": f_terms, "pair_reasoning": str(pair.get("pair_reasoning") or f"candidate {idx + 1}")})
    return {"ode_pairs": normalized}


def strict_v2_sampler_prompt(describe: str, previous_attempt_str: str = "", variant: str = "base") -> str:
    strengthened = ""
    if variant == "shape_v2":
        strengthened = """
# Shape-v2 search strategy
- Do NOT default to low-frequency Fourier terms for every candidate.
- Include diverse candidates:
  1. one global candidate: Fourier/polynomial/smooth-step terms,
  2. one localized candidate: Gaussian bump times sine/cosine or rational bump,
  3. one mixed candidate: polynomial/step plus one localized oscillation.
- For localized shapes, try centers away from only 0.5 as well, e.g. 0.15, 0.25, 0.35, 0.65, 0.75, 0.85.
- For oscillatory localized forcing, include products like np.sin(k*np.pi*x0)*np.exp(-((x0-c)/w)**2) or np.cos(k*np.pi*x0)*np.exp(-((x0-c)/w)**2).
- If previous attempts overuse simple sin/cos, switch to localized Gaussian, tanh step, rational bump, or centered polynomial terms.
""".strip()
    elif variant != "base":
        raise ValueError(f"unknown strict_v2 sampler prompt variant: {variant}")
    return f"""You are discovering the UNKNOWN forcing term f(x0) of a KNOWN strict_v2 PDE.

# System
{describe}

{previous_attempt_str}
# Rules (STRICT)
- Propose terms for f ONLY. The Robin boundary constant g is fit automatically.
- Return coefficient-free basis terms only. Do NOT include params[], C, fitted numeric multipliers, or assignments.
- Allowed shapes: 1, powers of x0 or (x0-c), np.sin/np.cos Fourier terms, np.tanh smooth steps, np.exp Gaussian bumps, localized products of allowed shapes, and rational smooth terms.
- Use variable x0 only. Use np.pi for pi. Do not use x1, u, random, imports, or unsafe calls.
- Propose 1 to 5 terms per candidate and exactly 3 candidates.
- Differ from previous attempts when shown.
{strengthened}

Return ONLY compact valid JSON with this schema:
{{"ode_pairs":[{{"f":[{{"term":"np.sin(np.pi*x0)","reasoning":"basis"}}],"pair_reasoning":"short"}}]}}
""".strip()
