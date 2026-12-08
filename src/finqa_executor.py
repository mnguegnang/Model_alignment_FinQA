"""
Deterministic interpreter for the FinQA program DSL (IMPROVEMENT_PLAN P1-1).

The model writes the program; this module computes the number. Chen et al.
(2021, FinQA, arXiv:2109.00122, §3) define the answer as the result of
executing the program, and Program-of-Thoughts (Chen et al. 2023,
arXiv:2211.12588) shows that delegating arithmetic to an interpreter removes
the LLM's calculation errors.

Semantics follow the FinQA reference implementation (finqa_utils.eval_program):
  - binary ops: add, subtract, multiply, divide, exp, greater
  - table ops:  table_sum, table_average, table_max, table_min(row_name, none)
  - '#k' refers to the result of step k
  - 'const_k' is the constant k; 'const_m1' is -1
  - an operand ending in '%' is divided by 100
  - table cells: '$' removed, text after '(' dropped, then parsed as a number
  - 'greater' returns 'yes' / 'no'
  - numeric results are rounded to 5 decimals

Every function is pure; `execute_program` never raises — it returns an
ExecutionResult whose `ok` is False with an `error` message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

Value = Union[float, str]

BINARY_OPS = ("add", "subtract", "multiply", "divide", "exp", "greater")
TABLE_OPS = ("table_sum", "table_average", "table_max", "table_min")
ALL_OPS = BINARY_OPS + TABLE_OPS

_STEP_RE = re.compile(r"\s*([a-z_]+)\s*\(([^()]*)\)\s*,?")


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    value: Value | None = None
    error: str | None = None
    n_steps: int = 0

    def as_answer(self) -> str | None:
        """String form comparable with FinQA's exe_ans (None when not executed)."""
        if not self.ok or self.value is None:
            return None
        return self.value if isinstance(self.value, str) else repr(float(self.value))


class ProgramError(ValueError):
    """Raised internally for a malformed program or an invalid operand."""


def str_to_num(text: str) -> float:
    """FinQA operand → float. Raises ProgramError when not numeric."""
    raw = str(text).strip()
    if raw.startswith("const_"):
        body = raw[len("const_") :]
        if body == "m1":
            return -1.0
        try:
            return float(body)
        except ValueError as exc:
            raise ProgramError(f"bad constant {raw!r}") from exc
    cleaned = raw.replace(",", "").replace("$", "").strip()
    try:
        if cleaned.endswith("%"):
            return float(cleaned[:-1].strip()) / 100.0
        return float(cleaned)
    except ValueError as exc:
        raise ProgramError(f"not a number: {raw!r}") from exc


def _cell_to_num(cell: str) -> float:
    text = str(cell).replace("$", "").strip()
    text = text.split("(")[0].strip()
    return str_to_num(text)


def split_program(program: str) -> list[tuple[str, list[str]]]:
    """'subtract(5829, 5735), divide(#0, 5735)' → [('subtract', ['5829','5735']), ...].

    Operand commas inside numbers are not expected: FinQA programs write
    '5829' not '5,829'. A third argument is therefore an error, never merged.
    """
    text = str(program).strip()
    if text.upper() == "EOF":
        return []
    steps: list[tuple[str, list[str]]] = []
    pos = 0
    text = text.replace(", EOF", "").replace(",EOF", "").strip()
    while pos < len(text):
        match = _STEP_RE.match(text, pos)
        if not match:
            raise ProgramError(f"cannot parse program at offset {pos}: {text[pos:pos + 40]!r}")
        name = match.group(1).strip().lower()
        args = [a.strip() for a in match.group(2).split(",")]
        if name not in ALL_OPS:
            raise ProgramError(f"unknown operation {name!r}")
        if len(args) != 2:
            raise ProgramError(f"{name} expects 2 arguments, got {len(args)}")
        steps.append((name, args))
        pos = match.end()
    if not steps:
        raise ProgramError("empty program")
    return steps


def _resolve(arg: str, memory: list[Value]) -> float:
    if arg.startswith("#"):
        try:
            idx = int(arg[1:])
        except ValueError as exc:
            raise ProgramError(f"bad step reference {arg!r}") from exc
        if idx < 0 or idx >= len(memory):
            raise ProgramError(f"step reference {arg} points forward or out of range")
        value = memory[idx]
        if isinstance(value, str):
            raise ProgramError(f"step {arg} is boolean ({value}) and cannot be used numerically")
        return value
    return str_to_num(arg)


def _find_row(table: list[list[str]], name: str) -> list[float]:
    """Numeric cells of the row called `name`.

    When several rows share the name, the LAST one wins: the FinQA reference
    executor scans without breaking, and the released exe_ans follows it
    (verified on DISH/2014/page_64.pdf-1 and -2, where the gold 51.8 and 38.02
    come from the 2013 block that follows the 2014 block).
    """
    target = name.strip().lower()
    found: list[str] | None = None
    for row in table:
        if row and str(row[0]).strip().lower() == target:
            found = row
    if found is None:
        raise ProgramError(f"table row {name!r} not found")
    return [_cell_to_num(c) for c in found[1:]]


def execute_program(program: str | None, table: list[list[str]] | None = None) -> ExecutionResult:
    """Execute a FinQA program. `table` is the example's table (list of rows)."""
    if program is None or not str(program).strip() or str(program).strip().lower() == "none":
        return ExecutionResult(ok=False, error="no program")
    try:
        steps = split_program(program)
        memory: list[Value] = []
        for name, (a, b) in steps:
            result: Value
            if name in TABLE_OPS:
                if table is None:
                    raise ProgramError("table operation without a table")
                row = _find_row(table, a)
                if not row:
                    raise ProgramError(f"table row {a!r} has no numeric cells")
                if name == "table_sum":
                    result = sum(row)
                elif name == "table_average":
                    result = sum(row) / len(row)
                elif name == "table_max":
                    result = max(row)
                else:
                    result = min(row)
            else:
                x, y = _resolve(a, memory), _resolve(b, memory)
                if name == "add":
                    result = x + y
                elif name == "subtract":
                    result = x - y
                elif name == "multiply":
                    result = x * y
                elif name == "divide":
                    if y == 0:
                        raise ProgramError("division by zero")
                    result = x / y
                elif name == "exp":
                    result = x**y
                else:  # greater
                    result = "yes" if x > y else "no"
            memory.append(result)
        final = memory[-1]
        if not isinstance(final, str):
            final = round(float(final), 5)
        return ExecutionResult(ok=True, value=final, n_steps=len(steps))
    except (ProgramError, OverflowError, ValueError) as exc:
        return ExecutionResult(ok=False, error=str(exc))


def program_operands(program: str) -> list[str]:
    """Literal numeric operands of a program (excludes '#k', 'const_*', 'none', row names)."""
    out: list[str] = []
    try:
        steps = split_program(program)
    except ProgramError:
        return out
    for name, args in steps:
        if name in TABLE_OPS:
            continue
        for arg in args:
            if arg.startswith("#") or arg.startswith("const_") or arg == "none":
                continue
            try:
                str_to_num(arg)
            except ProgramError:
                continue
            out.append(arg)
    return out
