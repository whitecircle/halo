"""In-process restricted-builtins evaluation, the lightest sandbox tier: no OS isolation, no imports. Complete
untrusted programs belong to the subprocess, bubblewrap and remote backends."""

import ast
import math
import re
import threading
from collections.abc import Callable

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT
from halo.environments.sandbox.repl import REPL_NO_OUTPUT_MESSAGE, repl_timeout_message

# Builtins that defeat the sandbox even without imports (introspection/exec/IO); blocked by name.
_FORBIDDEN_SANDBOX_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "memoryview",
        "exit",
        "quit",
    }
)

# No ``__`` prefix, so the dunder guard misses ``gen.gi_frame.f_back.f_globals['__builtins__']``.
_INTROSPECTION_ATTR_PREFIXES = ("f_", "gi_", "cr_", "ag_", "tb_")

# ``"{0.__class__.__mro__}".format(obj)`` walks dunders at runtime, invisible to the AST guards.
_FORMAT_DUNDER_RE = re.compile(r"\{[^{}]*[.\[]__")


# Big-int ``**``/``<<``/``*``/``factorial`` compute in a single GIL-holding C call, so the wall-clock
# timeout cannot preempt them (``9**9**9`` blocks the worker indefinitely); bound the result size.
_BIGINT_MAX_RESULT_BITS = 1_000_000
_FACTORIAL_MAX_N = 10_000
# Same problem, allocation-shaped: ``[0] * 10**9`` and ``sum(range(10**18))`` never return to
# bytecode. Python-level ``for`` loops run bytecode between items and stay preemptible.
_SEQUENCE_MAX_RESULT_ELEMENTS = 100_000_000
_RANGE_MAX_LENGTH = 100_000_000
# ``pow(b, e, m)`` does ~bits(e) modmuls in one C call; cap bits(e)·bits(m) (RSA-scale is far below).
_MODPOW_MAX_COST = 1_000_000_000

# The run's cancellation check, called at every cancellation point the compiled program carries.
_CANCELLATION_CHECK_NAME = "_sandbox_check_cancelled"


class _RunCancelled(BaseException):
    """Raised at a timed-out program's next cancellation point; not an ``Exception``, so no runner renders it as the
    program's error."""


def _guarded_pow(base, exp, mod=None):
    """Bounds the unpreemptible big-int paths: plain pow's result size, modpow's bits(exp)·bits(mod) work."""
    is_bigint_pow = mod is None and isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1
    if is_bigint_pow and abs(base).bit_length() * exp > _BIGINT_MAX_RESULT_BITS:
        raise ValueError("exponentiation result too large for the sandbox")
    if (
        mod is not None
        and isinstance(exp, int)
        and isinstance(mod, int)
        and exp.bit_length() * mod.bit_length() > _MODPOW_MAX_COST
    ):
        raise ValueError("modular exponentiation too expensive for the sandbox")
    return pow(base, exp) if mod is None else pow(base, exp, mod)


def _guarded_lshift(value, shift):
    """``x << n`` allocates ``bits(x) + n`` bits in one C call."""
    if (
        isinstance(value, int)
        and isinstance(shift, int)
        and shift > 0
        and abs(value).bit_length() + shift > _BIGINT_MAX_RESULT_BITS
    ):
        raise ValueError("shift result too large for the sandbox")
    return value << shift


def _guarded_mul(left, right):
    """Bounds the two unpreemptible shapes: big-int products and sequence repetition, in either operand order."""
    if isinstance(left, int) and isinstance(right, int):
        if left.bit_length() + right.bit_length() > _BIGINT_MAX_RESULT_BITS:
            raise ValueError("multiplication result too large for the sandbox")
    else:
        count, sized = (left, right) if isinstance(left, int) else (right, left)
        if (
            isinstance(count, int)
            and count > 0
            and hasattr(sized, "__len__")
            and len(sized) * count > _SEQUENCE_MAX_RESULT_ELEMENTS
        ):
            raise ValueError("sequence repetition result too large for the sandbox")
    return left * right


def _guarded_range(*args):
    """The C-iterator builtins (``sum``/``min``/``sorted``/``list``...) drain a range inside one GIL-holding C loop, so
    an unbounded range blocks the worker like a big-int op."""
    result = range(*args)
    try:
        too_large = len(result) > _RANGE_MAX_LENGTH
    except OverflowError:  # len() past sys.maxsize
        too_large = True
    if too_large:
        raise ValueError(f"range too large for the sandbox (max {_RANGE_MAX_LENGTH} elements)")
    return result


def _guarded_factorial(n):
    """The C loop holds the GIL for its whole runtime."""
    if isinstance(n, int) and n > _FACTORIAL_MAX_N:
        raise ValueError(f"factorial argument too large for the sandbox (max {_FACTORIAL_MAX_N})")
    return math.factorial(n)


# Operator -> symbol, rewritten call name (``_sandbox_*``, a prefix user code may not name), guard.
_GUARDED_OPS: dict[type, tuple[str, str, Callable]] = {
    ast.Pow: ("**", "_sandbox_pow", _guarded_pow),
    ast.LShift: ("<<", "_sandbox_lshift", _guarded_lshift),
    ast.Mult: ("*", "_sandbox_mul", _guarded_mul),
}
_OPERATOR_GUARDS: dict[str, Callable] = {name: guard for _, name, guard in _GUARDED_OPS.values()}


class _GuardedOpTransformer(ast.NodeTransformer):
    """Python offers no operator hook for int-int operators, so the bounds are applied at the AST level."""

    def visit_BinOp(self, node: ast.BinOp):
        self.generic_visit(node)
        guarded = _GUARDED_OPS.get(type(node.op))
        if guarded is None:
            return node
        _, guard_name, _ = guarded
        guard = ast.Name(id=guard_name, ctx=ast.Load())
        return ast.copy_location(ast.Call(func=guard, args=[node.left, node.right], keywords=[]), node)

    def visit_AugAssign(self, node: ast.AugAssign):
        self.generic_visit(node)
        guarded = _GUARDED_OPS.get(type(node.op))
        if guarded is None:
            return node
        symbol, guard_name, _ = guarded
        if not isinstance(node.target, ast.Name):
            # Leaving x[i] **= y (or <<=, *=) unguarded would bypass the result-size bounds.
            raise ValueError(f"{symbol}= on a non-name target is not supported in the sandbox")
        guard = ast.Name(id=guard_name, ctx=ast.Load())
        value = ast.Call(func=guard, args=[ast.Name(id=node.target.id, ctx=ast.Load()), node.value], keywords=[])
        return ast.copy_location(ast.Assign(targets=[node.target], value=value), node)


def _cancellation_check() -> ast.Call:
    return ast.Call(func=ast.Name(id=_CANCELLATION_CHECK_NAME, ctx=ast.Load()), args=[], keywords=[])


class _CancellationPointTransformer(ast.NodeTransformer):
    """A thread cannot be stopped from outside, so the program checks for cancellation itself: first in every loop
    body and function, on every lambda call and before every comprehension item. Each repetition then passes a check
    outside any ``try`` it holds, so after a timeout the program unwinds instead of running on."""

    def _check_first(self, node: ast.While | ast.For | ast.AsyncFor | ast.FunctionDef | ast.AsyncFunctionDef):
        self.generic_visit(node)
        node.body.insert(0, ast.Expr(_cancellation_check()))
        return node

    visit_While = visit_For = visit_AsyncFor = visit_FunctionDef = visit_AsyncFunctionDef = _check_first

    def visit_Lambda(self, node: ast.Lambda):
        self.generic_visit(node)
        node.body = ast.BoolOp(op=ast.And(), values=[_cancellation_check(), node.body])
        return node

    def visit_comprehension(self, node: ast.comprehension):
        self.generic_visit(node)
        node.ifs.insert(0, _cancellation_check())
        return node


def _compile_sandboxed(tree: ast.Module | ast.Expression):
    mode = "eval" if isinstance(tree, ast.Expression) else "exec"
    for transformer in (_GuardedOpTransformer(), _CancellationPointTransformer()):
        tree = transformer.visit(tree)
    return compile(ast.fix_missing_locations(tree), "<sandbox>", mode)


SAFE_MATH_BUILTINS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": _guarded_pow,
    "len": len,
    "int": int,
    "float": float,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
    "factorial": _guarded_factorial,
    "gcd": math.gcd,
}

# Invariant: no entry may allocate or compute unbounded work in one C call (hence guarded ``range``).
SAFE_PYTHON_BUILTINS = {
    **SAFE_MATH_BUILTINS,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "range": _guarded_range,
    "enumerate": enumerate,
    "zip": zip,
    "sorted": sorted,
    "reversed": reversed,
    "any": any,
    "all": all,
    "map": map,
    "filter": filter,
    "divmod": divmod,
}


def _run_with_timeout(fn: Callable[[Callable[[], bool]], str], timeout: float) -> str:
    """``fn(check_cancelled)`` on a daemon thread joined with ``timeout``. Past it the run is cancelled, and the
    program stops at its next cancellation point; the daemon flag covers one C call still in flight at shutdown.
    ``fn`` renders its own exceptions; one escaping the thread reads as the produced-no-result error."""
    cancelled = threading.Event()

    def check_cancelled() -> bool:
        if cancelled.is_set():
            raise _RunCancelled
        return True

    result: dict[str, str] = {}

    def _worker() -> None:
        try:
            result["value"] = fn(check_cancelled)
        except _RunCancelled:
            return

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        cancelled.set()
        return repl_timeout_message(timeout)
    return result.get("value", "Error: execution produced no result")


def _bound_names(node: ast.AST) -> list[str]:
    """The names ``node`` binds without an ``ast.Name``: a parameter, a definition, a match capture, an ``as`` target."""
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return [node.name]
    if isinstance(node, ast.MatchAs | ast.MatchStar | ast.ExceptHandler) and node.name:
        return [node.name]
    if isinstance(node, ast.MatchMapping) and node.rest:
        return [node.rest]
    return []


def _validate_sandbox_ast(code: str) -> None:
    """Refuse escape constructs with ``ValueError``, since an overridden ``__builtins__`` does not stop
    ``().__class__.__bases__[0].__subclasses__()``. Defense in depth, not a hard boundary."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("imports are not allowed in the sandbox")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"access to dunder attribute '{node.attr}' is not allowed in the sandbox")
        if isinstance(node, ast.Attribute) and node.attr.startswith(_INTROSPECTION_ATTR_PREFIXES):
            raise ValueError(f"access to introspection attribute '{node.attr}' is not allowed in the sandbox")
        # ``mapping['__dunder__']`` reaches the same dunders the attribute guard blocks.
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
            and node.slice.value.startswith("__")
        ):
            raise ValueError(f"subscripting with dunder key '{node.slice.value}' is not allowed in the sandbox")
        # ``_sandbox_*`` blocks user code from shadowing an injected operator guard or the cancellation check, which a
        # parameter or a match capture would rebind as well as an assignment.
        if isinstance(node, ast.Name) and (
            node.id.startswith(("__", "_sandbox_")) or node.id in _FORBIDDEN_SANDBOX_NAMES
        ):
            raise ValueError(f"use of '{node.id}' is not allowed in the sandbox")
        for name in _bound_names(node):
            if name.startswith("_sandbox_"):
                raise ValueError(f"use of '{name}' is not allowed in the sandbox")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _FORMAT_DUNDER_RE.search(node.value):
            raise ValueError("format string with dunder field access is not allowed in the sandbox")


def _error_observation(exc: Exception) -> str:
    """A bare exception (an ``assert`` without a message) reads by its class name."""
    return f"Error: {str(exc) or type(exc).__name__}"


def _printed_output(printed: list[str]) -> str:
    """As the subprocess REPL reads stdout: trailing newlines dropped, nothing written reported as no output."""
    return "".join(printed).rstrip("\n") or REPL_NO_OUTPUT_MESSAGE


def _split_last_value(program: ast.Module) -> ast.expr:
    """The expression whose value the program ends with: a last expression, which leaves the program so it runs once,
    or the name a last assignment binds. A constant ``None`` for any other ending."""
    match program.body:
        case [*_, ast.Expr(value=value)]:
            program.body.pop()
            return value
        case [
            *_,
            ast.Assign(targets=[ast.Name(id=name), *_])
            | ast.AnnAssign(target=ast.Name(id=name), value=ast.expr())
            | ast.AugAssign(target=ast.Name(id=name)),
        ]:
            return ast.Name(id=name, ctx=ast.Load())
    return ast.Constant(None)


def _run_python_sandboxed_inner(code: str, check_cancelled: Callable[[], bool]) -> str:
    """Every exception renders as ``Error: ...``, an observation the model can act on; ``BaseException`` propagates."""
    printed: list[str] = []

    def capture_print(*args, sep=None, end=None, flush=False):
        printed.append((" " if sep is None else sep).join(str(a) for a in args) + ("\n" if end is None else end))

    # One namespace, as a module runs: under separate globals and locals (class-body scoping) a function sees neither
    # the names beside it nor itself.
    namespace = {
        "__builtins__": SAFE_PYTHON_BUILTINS,
        "print": capture_print,
        **_OPERATOR_GUARDS,
        _CANCELLATION_CHECK_NAME: check_cancelled,
    }

    try:
        program = ast.parse(code)
        last_value = _split_last_value(program)
        # Both parts compile before either runs, so a misplaced ``await`` in the last line is refused up front.
        body, value = _compile_sandboxed(program), _compile_sandboxed(ast.Expression(last_value))
        exec(body, namespace)
        result = eval(value, namespace)
        # Captured print output takes precedence over the value, so ``print(x)`` returns x.
        return _printed_output(printed) if printed or result is None else str(result)
    except Exception as e:
        return _error_observation(e)


def calculate_sandboxed(expression: str, timeout: float = SANDBOX_DEFAULT_TIMEOUT) -> str:
    """The AST guard runs first, since an empty ``__builtins__`` does not block attribute access; bounded by
    ``timeout`` because sync tool execution runs on a Ray actor's event loop."""
    try:
        expr = expression.strip().replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/")
        _validate_sandbox_ast(expr)
    except ValueError as e:
        return _error_observation(e)

    def _evaluate(check_cancelled: Callable[[], bool]) -> str:
        # Per call: on a shared table a walrus binding (``pi := 3``) would carry into every later call in the process.
        namespace = {
            "__builtins__": {},
            **_OPERATOR_GUARDS,
            **SAFE_MATH_BUILTINS,
            _CANCELLATION_CHECK_NAME: check_cancelled,
        }
        try:
            return str(eval(_compile_sandboxed(ast.parse(expr, mode="eval")), namespace))
        except Exception as e:
            return _error_observation(e)

    return _run_with_timeout(_evaluate, timeout)


def run_python_sandboxed(code: str, timeout: float = SANDBOX_DEFAULT_TIMEOUT) -> str:
    """Returns an ``Error: ...`` string on violation, exception, or timeout."""
    try:
        _validate_sandbox_ast(code)
    except ValueError as e:
        return _error_observation(e)

    return _run_with_timeout(lambda check_cancelled: _run_python_sandboxed_inner(code, check_cancelled), timeout)
