"""
Utility functions for LLM ODE evolution.

This module contains common utility functions used across the codebase.
"""

import ast
import re
import inspect
from typing import List, Callable, Optional, Dict

import numpy as np
import pandas as pd


_PARAM_INDEX_PATTERN = re.compile(r'params\[(\d+)\]')
_ALLOWED_RHS_NP_FUNCS = {
    "sin",
    "cos",
    "tanh",
    "exp",
    "sqrt",
    "abs",
}
_ALLOWED_RHS_NP_ATTRS = _ALLOWED_RHS_NP_FUNCS | {"pi"}


def _param_indices(text: str) -> List[int]:
    """Return params[N] indices found in a term-like string."""
    return [int(match) for match in _PARAM_INDEX_PATTERN.findall(text)]


def _max_param_index(terms: List[str]) -> int:
    """Return the highest params[N] index in terms, or -1 when absent."""
    max_param_idx = -1
    for term in terms:
        term_max = max(_param_indices(term), default=-1)
        max_param_idx = max(max_param_idx, term_max)
    return max_param_idx


def _term_coefficient_count(term: str) -> int:
    """Return the trainable coefficient slots a single term will consume.

    The public LLM contract asks for coefficient-free basis terms such as
    ``x0`` or ``np.sin(np.pi*x0)`` (see docs/llm_io.md).  Those terms are not a
    validation bypass: ``terms_to_function_code`` deterministically wraps each
    one with exactly one ``params[N]`` coefficient.  Legacy/internal terms may
    already contain explicit ``params[N]`` or ``C`` placeholders, and each unique
    placeholder corresponds to one coefficient slot.
    """
    param_count = len(set(_param_indices(term)))
    c_count = len(re.findall(r'\bC\b', term))
    if param_count or c_count:
        return param_count + c_count
    return 1


def clean_code_string(code: str) -> str:
    """Remove outer wrapping (code fences/quotes etc.) from LLM-returned code.
    
    Args:
        code: Raw code string potentially with markdown code fences or quotes
        
    Returns:
        Cleaned code string
    """
    if code is None:
        return ""
    s = str(code).strip()
    # Remove ```python ... ``` or ``` ... ```
    s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    # Remove outer triple quotes
    s = re.sub(r"^\s*(?:'''|\"\"\")", "", s)
    s = re.sub(r"(?:'''|\"\"\")\\s*$", "", s)
    # Remove outer single/double quotes (one layer)
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1]
    return s.strip()


def make_function_from_code(parsed_code: str, function_name: str) -> Callable:
    """Convert Python code string to actual function.
    
    Args:
        parsed_code: Python code string containing the function definition
        function_name: Name of the function to extract (e.g., 'dt_x0')
        
    Returns:
        The extracted callable function
    """
    code = clean_code_string(parsed_code)
    local_vars = {}
    exec(code, globals(), local_vars)
    func = local_vars.get(function_name)
    if func is None:
        raise ValueError(f"Could not find '{function_name}' in code: {parsed_code}")
    return func


def get_x_cols(df: pd.DataFrame) -> List[str]:
    """Find columns matching x{n} pattern.
    
    Args:
        df: DataFrame to search for x columns
        
    Returns:
        List of column names matching x{n} pattern (e.g., ['x0', 'x1', 'x2'])
    """
    return [col for col in df.columns if re.fullmatch(r'x\d+', col)]


def get_func_names(df: pd.DataFrame) -> List[str]:
    """Get function names (always x{n}_t pattern, regardless of use_gt).
    
    Args:
        df: DataFrame to search for x columns
        
    Returns:
        List of function names (e.g., ['x0_t', 'x1_t'])
    """
    x_cols = get_x_cols(df)
    return sorted([f"{col}_t" for col in x_cols])


def get_target_cols(df: pd.DataFrame, use_gt: bool = False) -> List[str]:
    """Get target column names for fitting (x{n}_t or x{n}_t_gt).
    
    Args:
        df: DataFrame to search for target columns
        use_gt: If True, return x{n}_t_gt columns (ground truth).
                If False, return x{n}_t columns (gradient-based).
        
    Returns:
        List of target column names
    """
    if use_gt:
        return sorted([col for col in df.columns if re.fullmatch(r'x\d+_t_gt', col)])
    else:
        return sorted([col for col in df.columns if re.fullmatch(r'x\d+_t', col)])


def get_function_args(func: Callable) -> List[str]:
    """Analyze function signature and return list of required x variable names.
    
    Args:
        func: Function to analyze
        
    Returns:
        List of parameter names from the function signature
    """
    sig = inspect.signature(func)
    return list(sig.parameters.keys())


def get_x_arrays_for_function(func: Callable, df: pd.DataFrame, params: np.ndarray) -> List[np.ndarray]:
    """Return list of arrays corresponding to x variables required by function.
    
    Args:
        func: Function whose signature determines which x variables are needed
        df: DataFrame containing the x variable data
        params: Parameters (numpy array)
        
    Returns:
        List of arrays for each required x variable (including params)
    """
    args = get_function_args(func)
    args_arrays = []
    for arg in args:
        if arg != 'params':
            args_arrays.append(df[arg].values)
        else:
            args_arrays.append(params)
    return args_arrays


def create_functions_from_codes(
    code_str_list: List[str], 
    func_names: List[str]
) -> tuple[List[Optional[Callable]], bool]:
    """Create function list from code strings and return syntax error status.
    
    Args:
        code_str_list: List of Python code strings
        func_names: List of function names (e.g., ['x0_t', 'x1_t', ...])
    
    Returns:
        Tuple of (function_list, syntax_error_occurred)
    """
    func_list = []
    for idx, code_str in enumerate(code_str_list):
        func = make_function_from_code(code_str, func_names[idx])
        func_list.append(func)
    return func_list


def remap_param_indices(terms: List[str]) -> tuple[List[str], dict]:
    """
    Remap params indices to start from 0 consecutively.
    
    Args:
        terms: List of term strings with arbitrary params indices
        
    Returns:
        (remapped_terms, index_mapping) tuple
        - remapped_terms: Terms with params[0], params[1], ...
        - index_mapping: Dict mapping old_idx -> new_idx
    """
    # 1. Collect all params indices used
    all_indices = {idx for term in terms for idx in _param_indices(term)}
    
    # If no indices found or already starts from 0, no remapping needed
    if not all_indices:
        return terms, {}
    
    # 2. Create mapping from sorted indices to consecutive 0-based indices
    sorted_indices = sorted(all_indices)
    index_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    
    # If already 0-based consecutive, no remapping needed
    if sorted_indices == list(range(len(sorted_indices))):
        return terms, {}
    
    # 3. Replace all params indices in terms
    remapped_terms = []
    for term in terms:
        new_term = term
        # Replace from highest to lowest index to avoid conflicts
        for old_idx in sorted(index_mapping.keys(), reverse=True):
            new_idx = index_mapping[old_idx]
            new_term = re.sub(
                rf'params\[{old_idx}\]',
                f'params[{new_idx}]',
                new_term
            )
        remapped_terms.append(new_term)
    
    return remapped_terms, index_mapping


def convert_C_to_params(term: str, start_idx: int) -> tuple[str, int]:
    """Convert 'C' placeholders to params[N] in term.
    
    Converts 'C' placeholders in skeleton-format terms generated by LLM to params[N].
    Each 'C' is mapped to a unique params index.
    
    Args:
        term: Term string potentially containing 'C' (e.g., "C*x0", "C*np.sin(C*x0)")
        start_idx: Starting index for params (after existing params indices)
    
    Returns:
        (converted_term, next_available_idx): Converted term and next available index
        
    Examples:
        convert_C_to_params("C*x0", 0) -> ("params[0]*x0", 1)
        convert_C_to_params("C*np.sin(C*x0)", 0) -> ("params[0]*np.sin(params[1]*x0)", 2)
        convert_C_to_params("params[0]*x0 + C*x1", 1) -> ("params[0]*x0 + params[1]*x1", 2)
    """
    next_idx = start_idx
    result = term
    
    # Replace each 'C' with params[N], ensuring word boundaries
    # Pattern: 'C' that is not part of a larger identifier (e.g., not "cos", "C1", etc.)
    pattern = r'\bC\b'
    
    def replace_C(match):
        nonlocal next_idx
        idx = next_idx
        next_idx += 1
        return f'params[{idx}]'
    
    result = re.sub(pattern, replace_C, result)
    return result, next_idx


def terms_to_function_code(
    terms: List[str],
    func_name: str,
    dim: int,
    max_params: int
) -> tuple[str, int]:
    """Convert term list to Python function code.
    
    Terms already contain params[i], so we just combine them. NO constant term is
    added automatically — the function is exactly the proposed terms (each given a
    trainable coefficient). Auto-remapping ensures consecutive indices; returns the
    actual number of params required so the caller can allocate that array size.

    Args:
        terms: List of term strings (e.g., ["np.sin(np.pi*x0)", "np.cos(np.pi*x0)"])
        func_name: Function name (e.g., "x0_t")
        dim: Dimension for function signature (determines x0, x1, ...)
        max_params: For validation only; returned n_params_required can exceed this.

    Returns:
        (code, n_params_required): Python function code and the params array length needed.

    Example:
        Input: terms=["np.sin(np.pi*x0)", "np.cos(np.pi*x0)"], func_name="x0_t", dim=2
        Output:
            def x0_t(x0, x1, params):
                import numpy as np
                return (params[0]*np.sin(np.pi*x0)) + (params[1]*np.cos(np.pi*x0))
    """
    # Auto-remap params indices to start from 0 consecutively
    terms, index_mapping = remap_param_indices(terms)
    
    # Log remapping if it occurred
    if index_mapping and (not index_mapping or min(index_mapping.keys()) != 0):
        print(f"[Auto-remap] {func_name}: {index_mapping}")
    
    # Find the highest params index used in terms (before C conversion)
    max_param_idx = _max_param_index(terms)
    
    # Convert 'C' placeholders to params[N] (after remapping, before numpy prefix fix)
    # Start from next available index after existing params
    converted_terms = []
    next_C_idx = max_param_idx + 1
    
    for term in terms:
        # Check if term contains 'C'
        if re.search(r'\bC\b', term):
            converted_term, next_C_idx = convert_C_to_params(term, next_C_idx)
            converted_terms.append(converted_term)
        else:
            converted_terms.append(term)
    
    terms = converted_terms
    
    # Recalculate max_param_idx after C conversion to ensure accuracy
    max_param_idx = _max_param_index(terms)
    
    # Auto-fix: Add np. prefix to common numpy functions if missing
    numpy_funcs = ['sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'abs', 'tanh', 'sinh', 'cosh', 'arcsin', 'arccos', 'arctan']
    
    def fix_numpy_prefix(term: str) -> str:
        """Add np. prefix to numpy functions if missing."""
        result = term
        for func in numpy_funcs:
            # Match bare function name (not already prefixed with np.)
            # Use word boundary to avoid matching partial names like "cosine"
            pattern = rf'(?<!np\.)(?<![a-zA-Z_]){func}\s*\('
            replacement = f'np.{func}('
            result = re.sub(pattern, replacement, result)
        return result
    
    # Generate x arguments string
    x_args = ", ".join([f"x{i}" for i in range(dim)])
    
    # Build return expression
    expr_parts = []
    
    # Track the next available param index for terms without params
    next_wrap_idx = max_param_idx + 1
    
    for term in terms:
        term = term.strip()
        if term:
            # Fix numpy prefix if needed
            term = fix_numpy_prefix(term)
            
            # Auto-wrap: If term has no params[], wrap it with params[N]*
            if not re.search(r'params\[\d+\]', term):
                term = f"params[{next_wrap_idx}]*({term})"
                next_wrap_idx += 1
                # Update max_param_idx for constant term
                max_param_idx = next_wrap_idx - 1
            
            expr_parts.append(f"({term})")
    
    # No automatic constant term: the model is exactly the proposed terms.
    # (If a constant offset is needed, the LLM must propose "1" as a term.)
    return_expr = " + ".join(expr_parts) if expr_parts else "0"

    # Build function code
    code = f"""def {func_name}({x_args}, params):
    import numpy as np
    return {return_expr}"""

    # Required params: indices 0..max_param_idx -> length = max_param_idx + 1
    n_params_required = max(0, max_param_idx + 1)
    return code, n_params_required


def _top_level_additive_parts(node: ast.AST) -> List[ast.AST]:
    """Return expression pieces separated only by top-level + / - operators."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return _top_level_additive_parts(node.left) + _top_level_additive_parts(node.right)
    return [node]


def _node_has_param(node: ast.AST) -> bool:
    """Whether an AST node contains at least one params[N] placeholder."""
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Subscript)
            and isinstance(child.value, ast.Name)
            and child.value.id == "params"
        ):
            return True
    return False


def _param_subscript_nodes(node: ast.AST) -> List[ast.Subscript]:
    """Return params[N] placeholder nodes contained in ``node``."""
    placeholders: List[ast.Subscript] = []
    for child in ast.walk(node):
        if (
            isinstance(child, ast.Subscript)
            and isinstance(child.value, ast.Name)
            and child.value.id == "params"
        ):
            placeholders.append(child)
    return placeholders


def _node_contains(root: ast.AST, target: ast.AST) -> bool:
    """Identity-based AST containment test."""
    return any(child is target for child in ast.walk(root))


def _is_numeric_literal_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return True
    return False


def _is_allowed_affine_offset(node: ast.AST, allowed_vars: set[str]) -> bool:
    """Return True for simple offsets like x0-0.5 or 1-x0."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub)):
        return False
    left_is_var = isinstance(node.left, ast.Name) and node.left.id in allowed_vars
    right_is_var = isinstance(node.right, ast.Name) and node.right.id in allowed_vars
    left_is_num = _is_numeric_literal_node(node.left)
    right_is_num = _is_numeric_literal_node(node.right)
    return (left_is_var and right_is_num) or (left_is_num and right_is_var)


def _outer_param_basis_factors(
    part: ast.AST,
    param_node: ast.Subscript,
    parent_by_child: Dict[ast.AST, ast.AST],
) -> tuple[bool, List[ast.AST]]:
    """Return non-param factors from the outer multiplication around params[k].

    The strict-v3 contract treats params[k] as an outer coefficient.  This
    helper walks the multiplication chain containing that placeholder and
    returns the sibling factors so validators can reject hidden additive sums
    such as ``params[0]*(basis1 + basis2)``.
    """
    cursor: ast.AST = param_node
    factors: List[ast.AST] = []
    saw_outer_product = False
    parent = parent_by_child.get(cursor)
    while parent is not None and _node_contains(part, parent):
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Mult):
            if _node_contains(parent.left, param_node):
                factors.append(parent.right)
            else:
                factors.append(parent.left)
            saw_outer_product = True
            cursor = parent
            parent = parent_by_child.get(cursor)
            continue
        if isinstance(parent, ast.UnaryOp):
            cursor = parent
            parent = parent_by_child.get(cursor)
            continue
        if parent is part:
            break
        break
    return saw_outer_product, factors


def _unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return type(node).__name__


def validate_params_rhs_expression(
    expression: str,
    func_name: str,
    dim: int,
    max_params: int,
    allowed_vars: Optional[List[str]] = None,
    require_params: bool = True,
) -> tuple[bool, str, str]:
    """Validate a params-placeholder RHS expression proposed by the sampler.

    New strict-v3 prompt contract: the LLM emits a *single RHS expression* for
    f(x0), not a full function and not a term list.  Trainable outer coefficients
    must be represented with consecutive ``params[k]`` placeholders; the numeric
    optimizer still learns their values.

    Returns ``(ok, error, normalized_expression)``.
    """
    original = clean_code_string(expression)
    if not original:
        return False, f"{func_name}: empty RHS expression", ""
    lowered = original.lower()
    if any(token in lowered for token in ("def ", "import ", "\nreturn ", "lambda ")):
        return False, f"{func_name}: RHS only; full function/import/return syntax is not allowed", ""
    if re.search(r"(^|[^=!<>])=($|[^=])", original):
        return False, f"{func_name}: assignments are not allowed in RHS expression", ""

    try:
        parsed = ast.parse(original, mode="eval")
    except SyntaxError as exc:
        return False, f"{func_name}: syntax error in RHS expression: {exc.msg}", ""

    if allowed_vars is None:
        allowed_vars = [f"x{i}" for i in range(dim)]
    allowed_name_set = set(allowed_vars)
    parent_by_child = {
        child: parent
        for parent in ast.walk(parsed)
        for child in ast.iter_child_nodes(parent)
    }

    param_indices: List[int] = []
    param_nodes: List[ast.Subscript] = []
    for node in ast.walk(parsed):
        if isinstance(
            node,
            (
                ast.Import,
                ast.ImportFrom,
                ast.Assign,
                ast.AugAssign,
                ast.AnnAssign,
                ast.NamedExpr,
                ast.Lambda,
                ast.ListComp,
                ast.DictComp,
                ast.SetComp,
                ast.GeneratorExp,
                ast.IfExp,
                ast.Compare,
                ast.BoolOp,
            ),
        ):
            return False, f"{func_name}: unsupported syntax: {type(node).__name__}", ""

        if isinstance(node, ast.Call):
            func = node.func
            if (
                not isinstance(func, ast.Attribute)
                or not isinstance(func.value, ast.Name)
                or func.value.id != "np"
                or func.attr not in _ALLOWED_RHS_NP_FUNCS
            ):
                return False, f"{func_name}: only np.<allowed_function>(...) calls are allowed", ""

        elif isinstance(node, ast.Attribute):
            if (
                not isinstance(node.value, ast.Name)
                or node.value.id != "np"
                or node.attr not in _ALLOWED_RHS_NP_ATTRS
            ):
                return False, f"{func_name}: attribute {_unparse(node)} is not allowed", ""

        elif isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name) or node.value.id != "params":
                return False, f"{func_name}: only params[N] subscripts are allowed", ""
            slc = node.slice
            if isinstance(slc, ast.Constant) and isinstance(slc.value, int):
                idx = int(slc.value)
            else:
                return False, f"{func_name}: params index must be an integer literal", ""
            if idx < 0:
                return False, f"{func_name}: params index must be non-negative", ""
            param_indices.append(idx)
            param_nodes.append(node)

        elif isinstance(node, ast.Name):
            parent = parent_by_child.get(node)
            if (
                node.id == "np"
                and isinstance(parent, ast.Attribute)
                and parent.value is node
            ):
                continue
            if (
                node.id == "params"
                and isinstance(parent, ast.Subscript)
                and parent.value is node
            ):
                continue
            if node.id not in allowed_name_set:
                return False, f"{func_name}: name {node.id!r} is not allowed", ""

        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                return False, f"{func_name}: only numeric constants are allowed", ""

        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False, f"{func_name}: operator {type(node.op).__name__} is not allowed", ""

        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                return False, f"{func_name}: unary operator {type(node.op).__name__} is not allowed", ""

        elif isinstance(
            node,
            (
                ast.Expression,
                ast.Load,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.USub,
                ast.UAdd,
            ),
        ):
            continue
        else:
            if not isinstance(node, ast.operator):
                return False, f"{func_name}: unsupported syntax: {type(node).__name__}", ""

    unique_indices = sorted(set(param_indices))
    if require_params and not unique_indices:
        return False, f"{func_name}: RHS must use trainable params[k] placeholders", ""
    if len(param_indices) != len(unique_indices):
        return False, f"{func_name}: each params[k] placeholder may be used only once", ""
    if unique_indices and unique_indices != list(range(len(unique_indices))):
        return False, f"{func_name}: params indices must be consecutive from 0", ""
    if len(unique_indices) > max_params:
        return False, f"{func_name}: too many params ({len(unique_indices)} > {max_params})", ""

    for param_node in param_nodes:
        cursor: ast.AST = param_node
        parent = parent_by_child.get(cursor)
        while parent is not None:
            if isinstance(parent, ast.Call):
                return False, (
                    f"{func_name}: params[k] may only be an outer coefficient; "
                    "do not put params inside function arguments"
                ), ""
            if isinstance(parent, ast.BinOp):
                if isinstance(parent.op, ast.Pow) and _node_contains(parent.right, param_node):
                    return False, (
                        f"{func_name}: params[k] may only be an outer coefficient; "
                        "do not put params in exponents"
                    ), ""
                if isinstance(parent.op, ast.Div) and _node_contains(parent.right, param_node):
                    return False, (
                        f"{func_name}: params[k] may only be an outer coefficient; "
                        "do not put params in denominators"
                    ), ""
            cursor = parent
            parent = parent_by_child.get(cursor)

    for part in _top_level_additive_parts(parsed.body):
        part_params = _param_subscript_nodes(part)
        if not part_params:
            return False, (
                f"{func_name}: each additive function component must be wrapped "
                f"with params[k]; missing in {_unparse(part)!r}"
            ), ""
        if len(part_params) != 1:
            return False, (
                f"{func_name}: each additive function component must have exactly "
                f"one outer params[k] coefficient; got {len(part_params)} in {_unparse(part)!r}"
            ), ""
        _, basis_factors = _outer_param_basis_factors(part, part_params[0], parent_by_child)
        for factor in basis_factors:
            if (
                isinstance(factor, ast.BinOp)
                and isinstance(factor.op, (ast.Add, ast.Sub))
                and not _is_allowed_affine_offset(factor, allowed_name_set)
            ):
                return False, (
                    f"{func_name}: do not hide multiple additive basis functions "
                    f"inside one params[k] coefficient; split {_unparse(factor)!r} "
                    "into separate params-weighted components"
                ), ""

    return True, "", original


def params_rhs_to_function_code(
    expression: str,
    func_name: str,
    dim: int,
    max_params: int,
    allowed_vars: Optional[List[str]] = None,
) -> tuple[str, int]:
    """Wrap a validated params-placeholder RHS expression as function code."""
    ok, error, rhs = validate_params_rhs_expression(
        expression,
        func_name,
        dim,
        max_params,
        allowed_vars=allowed_vars,
        require_params=True,
    )
    if not ok:
        raise ValueError(error)
    x_args = ", ".join([f"x{i}" for i in range(dim)])
    n_params_required = max(_param_indices(rhs), default=-1) + 1
    code = f"""def {func_name}({x_args}, params):
    import numpy as np
    return {rhs}"""
    return code, n_params_required


def validate_terms(
    terms: List[str],
    func_name: str,
    dim: int,
    max_params: int
) -> tuple[bool, str]:
    """Validate term list for correctness.
    
    Args:
        terms: List of term strings (with params)
        func_name: Function name for error messages
        dim: Dimension (valid variables are x0 to x{dim-1})
        max_params: Maximum params (for reference)
        
    Returns:
        (is_valid, error_message) tuple
    """
    # Check term count: f may have at most 5 terms (per docs/llm_io.md).
    if len(terms) > 5:
         return False, f"{func_name}: too many terms ({len(terms)} > 5)"
    
    # Check for invalid variable references
    for term in terms:
        # Check for x{dim} and higher (invalid)
        for i in range(dim, 10):
            if re.search(rf'\bx{i}\b', term):
                return False, f"{func_name}: invalid variable x{i} in term '{term}'"
    
    # Validate the number of coefficient slots each term can consume.  Terms
    # without explicit params are first-class basis terms under docs/llm_io.md;
    # they are counted as one coefficient because terms_to_function_code wraps
    # them with params[N] before optimization.
    all_param_indices = []

    for term in terms:
        coefficient_count = _term_coefficient_count(term)
        if coefficient_count > max_params:
             return False, f"{func_name}: term '{term}' uses too many coefficients ({coefficient_count} > {max_params})"

        all_param_indices.extend(_param_indices(term))
            
    # Note: Global total param count is NOT checked against max_params anymore.
    # We rely on auto-remapping to handle arbitrary total params.
    
    return True, ""


def code_to_equation(
    code: str,
    func_name: str,
    params: List[float]
) -> str:
    """Convert Python function code with params to readable math equation.
    
    Args:
        code: Python function code string
        func_name: Function name (e.g., "x0_t")
        params: List of parameter values
        
    Returns:
        Readable equation string like "x0_t = 1.23 * x0 + 0.45 * x1**2 + 0.01"
        
    Example:
        Input: code="def x0_t(x0, x1, params): return params[0] * (x0) + params[1] * (x1**2) + params[2] * 1"
               params=[1.23, 0.45, 0.01]
        Output: "x0_t = 1.2300 * (x0) + 0.4500 * (x1**2) + 0.0100"
    """
    import re
    
    # Extract return expression from code
    match = re.search(r'return\s+(.+)$', code, re.MULTILINE)
    if not match:
        return f"{func_name} = (parsing error)"
    
    return_expr = match.group(1).strip()
    
    # Replace params[i] with actual values
    def replace_param(m):
        idx = int(m.group(1))
        if 0 <= idx < len(params):
            val = params[idx]
            # Format with sign for cleaner output
            return f"{val:.4f}"
        return m.group(0)

    def outer_parentheses_wrap_entire_expression(text: str) -> bool:
        if not (text.startswith("(") and text.endswith(")")):
            return False
        depth = 0
        for idx, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and idx != len(text) - 1:
                    return False
                if depth < 0:
                    return False
        return depth == 0
    
    equation = re.sub(r'params\[(\d+)\]', replace_param, return_expr)
    
    # Clean up formatting
    equation = equation.replace("+ -", "- ")
    equation = equation.replace("- -", "+ ")
    # Remove trivial constant multipliers emitted by terms_to_function_code(["1"]).
    # This keeps prompt evidence readable as "g = 1.0000" rather than
    # "g = (1.0000*(1))".
    equation = re.sub(r"\*\s*\(1(?:\.0+)?\)", "", equation)
    equation = re.sub(r"\*\s*1(?:\.0+)?(?![A-Za-z0-9_.])", "", equation)
    if outer_parentheses_wrap_entire_expression(equation):
        inner = equation[1:-1].strip()
        equation = inner
    equation = equation.strip()
    
    return f"{func_name} = {equation}"
