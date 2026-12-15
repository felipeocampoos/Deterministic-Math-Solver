"""Run a short model-written Python program in a locked-down subprocess.

Program-Solve (medcalc_tool_program_solve) lets the model write the
calculation as a small Python function instead of a JSON expression tree. The
tree could not express intermediate variables, threshold rules with more than
one branch, or date arithmetic, and half of all Formulate-Solve cases never
produced a valid tree at all. A program has all three, so the arm measures
formula recall and extraction rather than the interface.

Nothing calculator-specific lives here. The sandbox only decides what a program
may do: import math, datetime, time and calendar, do arithmetic, branch, loop, and return one
value. It runs in a fresh interpreter with CPU, memory and wall-clock limits
and a builtins allow-list, with math, datetime, date and timedelta already
bound so a program that forgets the import still runs, and reports the result
as JSON on stdout.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Optional

ALLOWED_MODULES = frozenset({"math", "datetime", "time", "calendar"})
FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "quit",
        "setattr",
        "vars",
    }
)
# str.format and str.format_map resolve "{0.__class__}" at run time, so an
# attribute chain hidden in a string literal never reaches the ast.Attribute
# check below. f-strings are parsed into the tree and are still allowed.
FORBIDDEN_ATTRIBUTES = frozenset({"format", "format_map"})

FORBIDDEN_NODES = (
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.Global,
    ast.Nonlocal,
    ast.Yield,
    ast.YieldFrom,
)
ENTRY_POINT = "solve"
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MEMORY_MB = 256
MAX_SOURCE_CHARS = 8000
MAX_LOOP_ITERATIONS = 100000

STATUS_COMPUTED = "computed"
STATUS_NO_PROGRAM = "program_invalid"
STATUS_STATIC_REJECTED = "program_rejected"
STATUS_RUNTIME_ERROR = "program_error"
STATUS_TIMEOUT = "program_timeout"
STATUS_BAD_RETURN = "program_bad_return"


class ProgramSandboxError(ValueError):
    """Raised when a program cannot be run or its result cannot be used."""


@dataclass(frozen=True)
class ProgramResult:
    status: str
    answer: str = ""
    numeric_answer: Optional[float] = None
    answer_kind: str = ""
    error: str = ""
    source: str = ""
    missing: tuple[str, ...] = ()
    normalized: str = ""


_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_program_source(raw: str) -> str:
    """Return the first fenced python block, or the whole text when it already
    defines the entry point and there is no fence."""
    text = str(raw or "")
    match = _CODE_FENCE.search(text)
    if match:
        return match.group(1).strip("\n")
    if re.search(rf"^\s*def\s+{ENTRY_POINT}\s*\(", text, re.MULTILINE):
        return text.strip("\n")
    return ""


def _module_level_return(source: str) -> bool:
    """True when a `return` sits outside every function. ast.parse accepts
    it; only compile() rejects it, so it is found on the tree."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return False
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _last_assigned_name(tree: ast.Module) -> Optional[str]:
    name = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id != "missing":
                name = node.targets[0].id
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Name):
            name = node.target.id
    return name


def _assigns_missing(source: str) -> bool:
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return False
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if any(isinstance(t, ast.Name) and t.id == "missing" for t in targets):
            return True
    return False


def _wrap_in_solve(source: str, trailing_return: Optional[str] = None) -> str:
    body = "\n".join("    " + line if line.strip() else line for line in source.splitlines())
    if trailing_return:
        body += f"\n    return {trailing_return}"
    # Wrapping moves a script's `missing = [...]` into solve()'s locals, where
    # the child cannot read it; declare it global so the abstention survives.
    prefix = "    global missing\n" if _assigns_missing(source) else ""
    return f"def {ENTRY_POINT}():\n{prefix}{body}\n"


def normalize_program(source: str) -> tuple[str, str]:
    """Make a script-shaped program callable as solve(), without touching its
    arithmetic. Returns (source, what_was_done); an empty second value means
    the program was left as written.

    Three shapes a small model produces are accepted: a bare script ending in
    a module-level `return` (wrapped whole), a `def solve()` followed by
    module-level `answer = solve()` / `return answer` lines (wrapped whole, so
    the inner definition is called by the outer one), and a bare script with
    no `return` at all (wrapped, returning the last assigned name). Nothing
    here knows what is being computed.
    """
    if not source.strip():
        return source, ""
    if _module_level_return(source):
        return _wrap_in_solve(source), "wrapped_module_return"
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return source, ""
    if any(isinstance(node, ast.FunctionDef) and node.name == ENTRY_POINT for node in tree.body):
        return source, ""
    last = _last_assigned_name(tree)
    if last is None:
        return source, ""
    return _wrap_in_solve(source, trailing_return=last), f"wrapped_script_returning_{last}"


def _check_static(source: str) -> Optional[str]:
    """Reject anything outside plain arithmetic Python before it runs."""
    if len(source) > MAX_SOURCE_CHARS:
        return f"program longer than {MAX_SOURCE_CHARS} characters"
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        return f"syntax error: {exc.msg} (line {exc.lineno})"
    defines_entry = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Global) and node.names == ["missing"]:
            continue  # what _wrap_in_solve inserts; harmless if the model writes it
        if isinstance(node, FORBIDDEN_NODES):
            return f"{type(node).__name__} is not allowed"
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    return f"import of '{alias.name}' is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                return f"import from '{node.module}' is not allowed"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES:
                return f"attribute '{node.attr}' is not allowed"
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                return f"name '{node.id}' is not allowed"
        elif isinstance(node, ast.FunctionDef) and node.name == ENTRY_POINT:
            defines_entry = True
    if not defines_entry:
        return f"program does not define {ENTRY_POINT}()"
    return None


# The child interpreter. It receives the program on stdin, executes it with a
# builtins allow-list, calls solve(), and prints one JSON line. Loops are
# bounded by a trace hook so a runaway program ends as a clean error rather
# than waiting for the CPU limit.
_CHILD = r'''
import json, math, datetime, time, calendar, sys, resource, _strptime
MEMORY_MB = int(sys.argv[1]); CPU_SECONDS = int(sys.argv[2]); MAX_ITER = int(sys.argv[3])
try:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_MB << 20, MEMORY_MB << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
except (ValueError, OSError):
    pass
source = sys.stdin.read()
SAFE_BUILTINS = {name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
    for name in ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float",
                 "int", "isinstance", "len", "list", "map", "max", "min", "pow", "range", "reversed",
                 "round", "set", "sorted", "str", "sum", "tuple", "zip", "True", "False", "None",
                 "ValueError", "TypeError", "ZeroDivisionError", "Exception", "KeyError", "IndexError")
    if (name in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, name))}
# The answer is solve()'s return value, so anything the program prints is
# irrelevant to the result. Killing a correct program because it logged a
# working line measures the sandbox, not the model, so print writes nowhere.
SAFE_BUILTINS["print"] = lambda *a, **k: None
_MODULES = {"math": math, "datetime": datetime, "time": time, "calendar": calendar, "_strptime": _strptime}
def _import(name, globals=None, locals=None, fromlist=(), level=0):
    # _strptime is what datetime.strptime imports lazily; without it every
    # program that parses a date string dies inside the standard library.
    if name in _MODULES:
        return _MODULES[name]
    raise ImportError("import of %r is not allowed" % name)
SAFE_BUILTINS["__import__"] = _import
counter = {"n": 0}
def _trace(frame, event, arg):
    if event == "line":
        counter["n"] += 1
        if counter["n"] > MAX_ITER:
            raise RuntimeError("program exceeded %d executed lines" % MAX_ITER)
    return _trace
namespace = {"__builtins__": SAFE_BUILTINS, "__name__": "__solver__",
             "math": math, "datetime": datetime, "date": datetime.date, "timedelta": datetime.timedelta}
def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n"); sys.stdout.flush()
try:
    code = compile(source, "<program>", "exec")
    sys.settrace(_trace)
    exec(code, namespace)
    solve = namespace.get("solve")
    if not callable(solve):
        raise RuntimeError("solve is not callable")
    value = solve()
    sys.settrace(None)
except BaseException as exc:
    sys.settrace(None)
    emit({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
    sys.exit(0)
missing = namespace.get("missing", [])
if not isinstance(missing, (list, tuple)):
    missing = [str(missing)] if missing else []
out = {"ok": True, "missing": [str(m) for m in missing]}
if isinstance(value, bool):
    out.update(kind="number", value=float(value))
elif isinstance(value, (int, float)):
    out.update(kind="number", value=float(value))
elif isinstance(value, datetime.datetime):
    out.update(kind="date", value=value.strftime("%m/%d/%Y"))
elif isinstance(value, datetime.date):
    out.update(kind="date", value=value.strftime("%m/%d/%Y"))
elif isinstance(value, (tuple, list)) and len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
    total_days = int(round(value[0] * 7 + value[1]))
    out.update(kind="duration", value="(%d weeks, %d days)" % divmod(total_days, 7))
elif isinstance(value, str) and value.strip():
    out.update(kind="text", value=value.strip())
else:
    out = {"ok": False, "error": "solve() returned %s, expected a number, a date or a (weeks, days) tuple" % type(value).__name__}
emit(out)
'''


def run_program(
    source: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    memory_mb: int = DEFAULT_MEMORY_MB,
    max_iterations: int = MAX_LOOP_ITERATIONS,
) -> ProgramResult:
    """Statically check, then execute the program in a fresh interpreter."""
    if not source.strip():
        return ProgramResult(status=STATUS_NO_PROGRAM, error="no python program in the response")
    source, normalized = normalize_program(source)
    rejection = _check_static(source)
    if rejection:
        return ProgramResult(status=STATUS_STATIC_REJECTED, error=rejection, source=source, normalized=normalized)
    cpu_seconds = max(1, int(timeout_seconds))
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _CHILD,
                str(memory_mb),
                str(cpu_seconds),
                str(max_iterations),
            ],
            input=source,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ProgramResult(
            status=STATUS_TIMEOUT,
            error=f"program did not finish within {timeout_seconds:g}s",
            source=source,
            normalized=normalized,
        )
    last_line = ""
    for line in completed.stdout.splitlines():
        if line.strip():
            last_line = line.strip()
    if not last_line:
        detail = completed.stderr.strip().splitlines()[-1:] or ["no output"]
        return ProgramResult(status=STATUS_RUNTIME_ERROR, error=detail[0][:300], source=source, normalized=normalized)
    try:
        payload = json.loads(last_line)
    except json.JSONDecodeError:
        return ProgramResult(
            status=STATUS_RUNTIME_ERROR, error=f"unreadable sandbox output: {last_line[:200]}", source=source, normalized=normalized
        )
    missing = tuple(str(m) for m in payload.get("missing", []) if str(m).strip())
    if not payload.get("ok"):
        error = str(payload.get("error", "program failed"))
        status = STATUS_BAD_RETURN if "solve() returned" in error else STATUS_RUNTIME_ERROR
        return ProgramResult(status=status, error=error[:300], source=source, missing=missing, normalized=normalized)
    kind = str(payload.get("kind", ""))
    value = payload.get("value")
    numeric: Optional[float] = None
    if kind == "number":
        numeric = float(value)
        if numeric != numeric or numeric in (float("inf"), float("-inf")):
            return ProgramResult(
                status=STATUS_BAD_RETURN, error="solve() returned a non-finite number", source=source, missing=missing, normalized=normalized
            )
        answer = _format_number(numeric)
    else:
        answer = str(value)
    return ProgramResult(
        status=STATUS_COMPUTED,
        answer=answer,
        numeric_answer=numeric,
        answer_kind=kind,
        source=source,
        missing=missing,
        normalized=normalized,
    )


def _format_number(value: float) -> str:
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def program_result_to_dict(result: ProgramResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "answer": result.answer,
        "numeric_answer": result.numeric_answer,
        "answer_kind": result.answer_kind,
        "error": result.error,
        "missing": list(result.missing),
        "normalized": result.normalized,
    }
