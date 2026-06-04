"""
Structured output schemas for the Sampler LLM.

Uses a factory function to dynamically create dimension-specific schemas.
(Scientist-agent evaluation schemas have been removed.)
"""

from typing import List, Any
from pydantic import BaseModel, Field, create_model


class TermSuggestion(BaseModel):
    """Class containing a single term and its reasoning."""

    term: str = Field(
        ...,
        description="Mathematical term expression (e.g., 'x0', 'np.sin(np.pi*x0)', '1'). Do NOT add coefficients like 'C*' or 'params[N]*'. Do NOT use symbolic constants like 'g' or 'k' (use numbers, e.g., np.pi)."
    )

    reasoning: str = Field(
        ...,
        description="Reasoning for proposing this term. Explain the physical/mathematical basis based on the system description (desc). 1-2 sentences."
    )


def _generate_x_args_str(dim: int) -> str:
    """Generate x arguments string for function signature.

    Args:
        dim: Dimension (1, 2, 3, or 4)

    Returns:
        String like 'x0', 'x0, x1', 'x0, x1, x2', etc.
    """
    return ", ".join([f"x{i}" for i in range(dim)])


def create_function_output_class(
    dim: int,
    num_equations: int = 1,
    max_params: int = 8,
    field_names=None,
) -> type[BaseModel]:
    """Dynamically create the FunctionOutput class.

    The LLM returns term lists (without coefficients) per field. ``field_names``
    are the JSON keys the LLM fills; for the PDE problem the LLM proposes ONLY the
    forcing — ``["f"]`` — because the boundary constant g is fit automatically and
    is NOT requested from the LLM (per docs/llm_io.md). If omitted, falls back to the
    generic ``x{i}_t`` names. (A "g" field is still handled if explicitly passed.)

    Args:
        dim: Number of equations/unknowns.
        num_equations: Number of candidate systems to generate.
        max_params: Reference only.
        field_names: JSON field names per unknown (e.g. ["f"]).

    Returns:
        A Pydantic BaseModel class with an ``ode_pairs`` field.
    """
    if not field_names:
        field_names = [f"x{i}_t" for i in range(dim)]

    def field_meta(name: str, idx: int):
        """(example, role-description) for one field. PDE: f=forcing, g=constant."""
        is_boundary = name.lower() == "g" or (dim == 2 and idx == 1 and name != "f")
        if is_boundary:
            return (
                '["1"]',
                "the Robin boundary CONSTANT g. The best model is a single constant, "
                'so propose ["1"].',
            )
        return (
            '["np.sin(np.pi*x0)", "np.cos(np.pi*x0)"]',
            "the spatial forcing f(x0), x0 in [0, 1]. Propose Fourier terms of the form "
            "np.sin(k*np.pi*x0) / np.cos(k*np.pi*x0) (small integer k).",
        )

    # Build the per-system schema (one TermSuggestion list per unknown).
    pair_fields: dict[str, Any] = {}
    for idx, name in enumerate(field_names):
        example, role = field_meta(name, idx)
        pair_fields[name] = (
            List[TermSuggestion],
            Field(
                description=f"Terms (WITHOUT coefficients) for {name} = {role} "
                           f"Do NOT use 'C' or 'params[N]'; the system attaches trainable "
                           f"coefficients. Example: {example}"
            ),
        )
    pair_fields["pair_reasoning"] = (
        str,
        Field(description="Brief reasoning for this candidate (1-2 sentences).")
    )

    ODEPair = create_model(
        f"ODEPair_{dim}D",
        __doc__=f"Single system for {dim}D with all equations designed together.",
        **pair_fields
    )

    # Create main FunctionOutput class with ode_pairs
    output_fields: dict[str, Any] = {}

    output_fields["ode_pairs"] = (
        List[ODEPair],
        Field(
            description=f"List of {num_equations} complete system pairs. "
                       f"Design all {dim} equations together as a coupled system. "
                       f"Each system should explore different mathematical hypotheses."
        )
    )

    model_class = create_model(
        f"FunctionOutput_{dim}D_{num_equations}Pairs",
        __doc__=f"Function output schema for {dim}D with {num_equations} system pairs",
        **output_fields
    )

    return model_class
