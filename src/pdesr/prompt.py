"""
Prompt template for the Sampler LLM (PDE forcing f(x) / boundary constant g).
"""

sampler_prompt_template = """You are discovering the UNKNOWN forcing term of a KNOWN PDE.

# System
{describe}

{previous_attempt}
# Rules
- Propose exactly {candidate_count} complete candidate system(s).
- Propose terms for f ONLY (g is a constant, found automatically).
- Terms WITHOUT coefficients; the system attaches a trainable coefficient to each term.
  Correct: "np.sin(np.pi*x0)", "1".  Wrong: "params[0]*x0", "C*x0", "0.5*x0".
- At most 5 terms. The spatial variable is x0 (in [0, 1]). Use `import numpy as np`
  and numeric constants only (e.g. np.pi); no undefined symbols.
- No constant is added automatically — include "1" only if you want a constant.
- Give a one-line reasoning per term, and differ from the previous attempt.

# Example
{example_section}
"""


def _example_section(field_names) -> str:
    """Build the example block from the LLM field names (e.g. f, g)."""
    lines = ["(propose terms for each unknown below)"]
    for name in field_names:
        if name.lower() == "g":
            lines.append(f'{name}: ["1"]')
        else:
            lines.append(f'{name}: ["np.sin(np.pi*x0)", "np.cos(np.pi*x0)"]')
    return "\n".join(lines)


def make_sampler_ODE_prompt(
    x_cols,
    func_names,
    max_params,
    describe: str = "",
    dim: int = 1,
    previous_attempt_str: str = "",
    field_names=None,
    candidate_count: int | None = None,
):
    """Generate the Sampler prompt.

    Args:
        x_cols: List of spatial feature columns (e.g. ["x0"]).
        func_names: Comma-joined LLM field names (display only).
        max_params: Maximum number of parameters (reference).
        describe: System description string (the known PDE + unknowns to find).
        dim: Number of unknowns.
        previous_attempt_str: Formatted previous attempt (optional).
        field_names: LLM field names per unknown (e.g. ["f", "g"]).
        candidate_count: Number of complete candidate systems to request.

    Returns:
        Generated prompt string.
    """
    if not field_names:
        field_names = [f"x{i}_t" for i in range(dim)]
    candidate_count = int(candidate_count or 1)

    previous_attempt_section = previous_attempt_str if previous_attempt_str else ""

    return sampler_prompt_template.format(
        describe=describe,
        previous_attempt=previous_attempt_section,
        candidate_count=candidate_count,
        example_section=_example_section(field_names),
    )
