"""Safe, domain-agnostic computation and disagreement routing for the pilot.

The tool accepts a small typed expression tree rather than Python or a string
to pass to ``sympify``. This keeps model-produced code out of the execution
path and makes every supported operation explicit and auditable.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

import sympy


MAX_EXPRESSION_DEPTH = 16
MAX_EXPRESSION_NODES = 128
MAX_VARIABLES = 32
MAX_ABS_EXPONENT = 12
MAX_VARIABLE_NAME_LENGTH = 64
# Shape a canonical symbol name is guaranteed to have. It is a post-condition
# of canonicalize_variable_name, not a filter applied to model output: the
# model writes clinical names like "Na+" or "Total Cholesterol" and we map
# them onto safe symbols rather than refusing them.
VARIABLE_NAME_PATTERN = re.compile(
    rf"^[a-z][a-z0-9_]{{0,{MAX_VARIABLE_NAME_LENGTH - 1}}}$"
)
_NON_ALNUM_RUN_PATTERN = re.compile(r"[^A-Za-z0-9]+")
NUMBER_PATTERN = re.compile(
    r"^\s*(?:final\s+answer\s*:\s*)?"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$",
    re.IGNORECASE,
)
NUMBER_TOKEN_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)
# A comma is a thousands separator only in the strict 1,234,567.89 shape.
# Any other digit,digit form (12,5 or 1,00) is ambiguous and the candidate is
# rejected outright rather than misread as its last comma group.
THOUSANDS_GROUPED_PATTERN = re.compile(
    r"([-+]?\d{1,3}(?:,\d{3})+)(\.\d*)?(?![\d,])"
)
AMBIGUOUS_COMMA_PATTERN = re.compile(r"\d,\d")
FINAL_ANSWER_PATTERN = re.compile(
    rf"final\s+answer\s*:\s*({NUMBER_TOKEN_PATTERN.pattern})",
    re.IGNORECASE,
)


class MathToolError(ValueError):
    """Raised when an expression or its inputs cannot be safely evaluated."""


@dataclass(frozen=True)
class MathToolResult:
    answer: str
    numeric_answer: float
    expression: str
    variables_used: dict[str, float]
    # Original model-supplied name -> the safe symbol it was mapped onto.
    # Kept so a report can show what the model actually wrote.
    canonical_names: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DisagreementAssessment:
    triggered: bool
    reason: str
    parsed_candidates: tuple[float, ...]
    invalid_candidate_count: int
    numeric_spread: float | None


@dataclass(frozen=True)
class MathRouteDecision:
    selection_source: str
    final_answer: str | None
    abstained: bool
    disagreement: DisagreementAssessment
    tool_result: MathToolResult | None
    tool_error: str


def _coerce_finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise MathToolError(f"{label} must be numeric, not boolean")
    try:
        number = float(Decimal(str(value)))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise MathToolError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise MathToolError(f"{label} must be finite")
    return number


def _sympy_number(value: Any, *, label: str) -> sympy.Expr:
    number = _coerce_finite_number(value, label=label)
    return sympy.Float(str(number), 30)


def canonicalize_variable_name(name: str) -> str:
    """Map an arbitrary model-supplied variable name onto a safe symbol name.

    Clinical variable names are not Python identifiers: the model writes
    "Na+", "measured calcium", "Total Cholesterol", "HCO3-". Refusing those
    threw away otherwise correct formulations, so instead they are folded
    deterministically onto ``[a-z][a-z0-9_]*``:

    * every run of non-ASCII-alphanumeric characters becomes one underscore,
    * leading and trailing underscores are dropped,
    * the result is lowercased,
    * a leading digit gets a ``v_`` prefix,
    * an empty or over-long result falls back to a stable digest-suffixed
      name, so the mapping stays a pure function of the original string.

    The mapping is deliberately lossy (``Na+`` and ``Na-`` both become
    ``na``); callers must treat two originals sharing a canonical name as an
    error rather than silently merging them.
    """

    if not isinstance(name, str):
        raise MathToolError(f"invalid variable name: {name!r}")
    canonical = _NON_ALNUM_RUN_PATTERN.sub("_", name).strip("_").lower()
    if canonical[:1].isdigit():
        canonical = f"v_{canonical}"
    if not canonical:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]
        canonical = f"var_{digest}"
    if len(canonical) > MAX_VARIABLE_NAME_LENGTH:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        canonical = f"{canonical[: MAX_VARIABLE_NAME_LENGTH - 9]}_{digest}"
    if not VARIABLE_NAME_PATTERN.fullmatch(canonical):  # pragma: no cover
        raise MathToolError(f"invalid variable name: {name!r}")
    return canonical


@dataclass(frozen=True)
class _VariableBindings:
    """Original names for reporting, canonical names for SymPy."""

    numeric: dict[str, float]  # original name -> value
    symbols: dict[str, sympy.Symbol]  # canonical name -> symbol
    canonical_by_original: dict[str, str]
    original_by_canonical: dict[str, str]


def _validate_variables(variables: Mapping[str, Any]) -> _VariableBindings:
    if not isinstance(variables, Mapping):
        raise MathToolError("variables must be an object")
    if len(variables) > MAX_VARIABLES:
        raise MathToolError(f"at most {MAX_VARIABLES} variables are allowed")

    numeric: dict[str, float] = {}
    symbols: dict[str, sympy.Symbol] = {}
    canonical_by_original: dict[str, str] = {}
    original_by_canonical: dict[str, str] = {}
    for name, value in variables.items():
        if not isinstance(name, str):
            raise MathToolError(f"invalid variable name: {name!r}")
        canonical = canonicalize_variable_name(name)
        collided = original_by_canonical.get(canonical)
        if collided is not None and collided != name:
            raise MathToolError(
                f"variable names {collided!r} and {name!r} both reduce to "
                f"{canonical!r}; rename one so they stay distinct"
            )
        original_by_canonical[canonical] = name
        canonical_by_original[name] = canonical
        numeric[name] = _coerce_finite_number(value, label=f"variable {name}")
        symbols[canonical] = sympy.Symbol(canonical, real=True)
    return _VariableBindings(
        numeric=numeric,
        symbols=symbols,
        canonical_by_original=canonical_by_original,
        original_by_canonical=original_by_canonical,
    )


# Synonyms for operators the solver ALREADY has, with identical semantics.
# This adds no capability: every target is an existing allow-listed op with
# the same arity and meaning. Nothing here introduces booleans, conditionals
# or date arithmetic, so "or", "and" and friends stay unsupported.
_OPERATOR_ALIASES = {
    "/": "div",
    "*": "mul",
    "+": "add",
    "-": "sub",
    "^": "pow",
    "ln": "log",
}


_COMPARISON_BUILDERS = {
    "lt": sympy.Lt,
    "le": sympy.Le,
    "gt": sympy.Gt,
    "ge": sympy.Ge,
    "eq": sympy.Eq,
    "ne": sympy.Ne,
}


def _charge_sign(name: str) -> str:
    """The trailing charge sign of a clinical variable name, or "".

    "Na+" and "HCO3-" name different quantities from "Na-" and "HCO3+", but
    canonicalization drops the sign, so the sign has to be compared before a
    reference is allowed to bind to a name it does not match verbatim."""
    stripped = str(name).strip()
    return stripped[-1] if stripped[-1:] in {"+", "-"} else ""


def _build_expression(
    node: Any,
    *,
    symbols: Mapping[str, sympy.Symbol],
    original_by_canonical: Mapping[str, str],
    depth: int,
    node_counter: list[int],
) -> sympy.Expr:
    if depth > MAX_EXPRESSION_DEPTH:
        raise MathToolError(f"expression depth exceeds {MAX_EXPRESSION_DEPTH}")
    node_counter[0] += 1
    if node_counter[0] > MAX_EXPRESSION_NODES:
        raise MathToolError(f"expression has more than {MAX_EXPRESSION_NODES} nodes")
    if not isinstance(node, Mapping):
        raise MathToolError("each expression node must be an object")

    keys = set(node)
    if keys == {"number"}:
        return _sympy_number(node["number"], label="literal")
    if keys == {"var"}:
        name = node["var"]
        if not isinstance(name, str):
            raise MathToolError(f"unknown variable: {name!r}")
        canonical = canonicalize_variable_name(name)
        if canonical not in symbols:
            raise MathToolError(f"unknown variable: {name!r}")
        # Canonicalization is deliberately lossy, so a reference the model
        # never declared can fold onto a declared name that means something
        # else: "Na-" and "Na+" both reduce to "na". Binding those silently
        # returns a confident number for the wrong quantity, which is worse
        # than abstaining. A reference that is not declared verbatim is only
        # accepted when its charge sign agrees with the declared name's.
        declared = original_by_canonical.get(canonical, "")
        if declared and declared != name:
            reference_sign, declared_sign = _charge_sign(name), _charge_sign(declared)
            if reference_sign and declared_sign and reference_sign != declared_sign:
                raise MathToolError(
                    f"unknown variable: {name!r} (did not declare it; it differs "
                    f"in sign from {declared!r})"
                )
        return symbols[canonical]
    if keys != {"op", "args"}:
        raise MathToolError("node must contain exactly number, var, or op and args")

    requested_op = node["op"]
    args = node["args"]
    if (
        not isinstance(requested_op, str)
        or not isinstance(args, Sequence)
        or isinstance(args, (str, bytes))
    ):
        raise MathToolError("operator nodes require a string op and an args array")
    op = _OPERATOR_ALIASES.get(requested_op.strip(), requested_op)

    arity = {
        "lt": (2, 2),
        "le": (2, 2),
        "gt": (2, 2),
        "ge": (2, 2),
        "eq": (2, 2),
        "ne": (2, 2),
        "sub": (2, 2),
        "div": (2, 2),
        "pow": (2, 2),
        "neg": (1, 1),
        "abs": (1, 1),
        "sqrt": (1, 1),
        "log": (1, 1),
        "exp": (1, 1),
        "add": (2, 8),
        "mul": (2, 8),
        "min": (2, 8),
        "max": (2, 8),
    }
    if op not in arity:
        raise MathToolError(f"unsupported operator: {requested_op!r}")
    minimum, maximum = arity[op]
    if not minimum <= len(args) <= maximum:
        raise MathToolError(
            f"operator {requested_op!r} requires {minimum} to {maximum} arguments"
        )

    built = [
        _build_expression(
            arg,
            symbols=symbols,
            original_by_canonical=original_by_canonical,
            depth=depth + 1,
            node_counter=node_counter,
        )
        for arg in args
    ]

    if op == "add":
        return sympy.Add(*built)
    if op == "mul":
        return sympy.Mul(*built)
    if op == "sub":
        return built[0] - built[1]
    if op == "div":
        return built[0] / built[1]
    if op == "pow":
        exponent = built[1]
        if not exponent.is_number:
            raise MathToolError("exponent must be a numeric literal")
        exponent_value = float(exponent)
        if not math.isfinite(exponent_value) or abs(exponent_value) > MAX_ABS_EXPONENT:
            raise MathToolError(f"absolute exponent must not exceed {MAX_ABS_EXPONENT}")
        return built[0] ** exponent
    if op == "neg":
        return -built[0]
    if op == "abs":
        return sympy.Abs(built[0])
    if op == "sqrt":
        return sympy.sqrt(built[0])
    if op == "log":
        return sympy.log(built[0])
    if op == "exp":
        return sympy.exp(built[0])
    if op in _COMPARISON_BUILDERS:
        # Indicator: 1 when the comparison holds, 0 otherwise. Generic
        # mathematics, exactly like min/max above; it carries no domain
        # content. Scoring rules ("2 points if age >= 75") are then
        # mul(2, ge(age, 75)) and criteria counts are sums of indicators.
        relation = _COMPARISON_BUILDERS[op](built[0], built[1])
        return sympy.Piecewise((sympy.Integer(1), relation), (sympy.Integer(0), True))
    if op == "min":
        return sympy.Min(*built)
    if op == "max":
        return sympy.Max(*built)
    raise AssertionError(f"unhandled operator: {op}")


def _format_answer(value: float, *, significant_digits: int = 12) -> str:
    text = format(value, f".{significant_digits}g")
    return "0" if text in {"-0", "-0.0"} else text


def evaluate_math_ast(
    expression: Mapping[str, Any],
    variables: Mapping[str, Any],
) -> MathToolResult:
    """Evaluate an allow-listed expression tree with finite numeric inputs."""

    bindings = _validate_variables(variables)
    numeric_variables = bindings.numeric
    try:
        symbolic_expression = _build_expression(
            expression,
            symbols=bindings.symbols,
            original_by_canonical=bindings.original_by_canonical,
            depth=0,
            node_counter=[0],
        )
    except MathToolError:
        raise
    except Exception as exc:
        raise MathToolError(f"expression construction failed: {exc}") from exc
    substitutions = {
        bindings.symbols[bindings.canonical_by_original[name]]: _sympy_number(
            value, label=f"variable {name}"
        )
        for name, value in numeric_variables.items()
    }

    try:
        evaluated = sympy.N(symbolic_expression.subs(substitutions), 30)
    except Exception as exc:
        raise MathToolError(f"evaluation failed: {exc}") from exc
    if evaluated.free_symbols:
        raise MathToolError("expression contains unresolved variables")
    if evaluated.is_real is not True:
        raise MathToolError("result must be real")
    try:
        numeric_answer = float(evaluated)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MathToolError("result is not a finite real number") from exc
    if not math.isfinite(numeric_answer):
        raise MathToolError("result is not finite")

    return MathToolResult(
        answer=_format_answer(numeric_answer),
        numeric_answer=numeric_answer,
        expression=str(symbolic_expression),
        variables_used=numeric_variables,
        canonical_names=dict(bindings.canonical_by_original),
    )


def parse_numeric_candidate(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None
    text = THOUSANDS_GROUPED_PATTERN.sub(
        lambda m: m.group(1).replace(",", "") + (m.group(2) or ""),
        str(value).strip(),
    )
    if AMBIGUOUS_COMMA_PATTERN.search(text):
        return None
    match = NUMBER_PATTERN.fullmatch(text)
    if match:
        token = match.group(1)
    else:
        final_answer_match = FINAL_ANSWER_PATTERN.search(text)
        if final_answer_match:
            token = final_answer_match.group(1)
        else:
            tokens = NUMBER_TOKEN_PATTERN.findall(text)
            if not tokens:
                return None
            token = tokens[-1]
    try:
        number = float(token)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def assess_candidate_disagreement(
    candidates: Sequence[Any],
    *,
    absolute_tolerance: float = 1e-6,
    relative_tolerance: float = 1e-4,
) -> DisagreementAssessment:
    """Trigger on parse failures, too few candidates, or numeric disagreement."""

    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise ValueError("agreement tolerances must be non-negative")
    parsed = tuple(
        number
        for candidate in candidates
        if (number := parse_numeric_candidate(candidate)) is not None
    )
    invalid_count = len(candidates) - len(parsed)
    spread = max(parsed) - min(parsed) if len(parsed) >= 2 else None

    if len(candidates) < 2:
        reason = "fewer_than_two_candidates"
    elif invalid_count:
        reason = "unparseable_candidate"
    elif len(parsed) < 2:
        reason = "insufficient_numeric_candidates"
    else:
        scale = max(1.0, *(abs(value) for value in parsed))
        threshold = absolute_tolerance + relative_tolerance * scale
        reason = "numeric_disagreement" if spread is not None and spread > threshold else "agreement"

    return DisagreementAssessment(
        triggered=reason != "agreement",
        reason=reason,
        parsed_candidates=parsed,
        invalid_candidate_count=invalid_count,
        numeric_spread=spread,
    )


def route_with_disagreement(
    *,
    native_answer: Any,
    candidate_answers: Sequence[Any],
    expression: Mapping[str, Any],
    variables: Mapping[str, Any],
    absolute_tolerance: float = 1e-6,
    relative_tolerance: float = 1e-4,
) -> MathRouteDecision:
    """Keep a stable native answer; otherwise compute or explicitly abstain."""

    assessment = assess_candidate_disagreement(
        candidate_answers,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )
    parsed_native = parse_numeric_candidate(native_answer)
    if not assessment.triggered and parsed_native is not None:
        return MathRouteDecision(
            selection_source="native_stable",
            final_answer=_format_answer(parsed_native),
            abstained=False,
            disagreement=assessment,
            tool_result=None,
            tool_error="",
        )

    try:
        tool_result = evaluate_math_ast(expression, variables)
    except MathToolError as exc:
        return MathRouteDecision(
            selection_source="abstain",
            final_answer=None,
            abstained=True,
            disagreement=assessment,
            tool_result=None,
            tool_error=str(exc),
        )
    return MathRouteDecision(
        selection_source="disagreement_tool",
        final_answer=tool_result.answer,
        abstained=False,
        disagreement=assessment,
        tool_result=tool_result,
        tool_error="",
    )
