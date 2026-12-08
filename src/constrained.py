"""
Grammar for a v2 response, built per example (IMPROVEMENT_PLAN P1-4, P2-1).

    response := thought_answerable | thought_refusal
    thought_answerable := "<thought>\\nEvidence: " ids "\\nReasoning Steps: " program "\\n</thought>"
    ids     := id (", " id)*            id ∈ evidence ids visible in THIS prompt
    program := step (", " step)*
    step    := OP "(" arg ", " arg ")"
    arg     := number found in THIS context | const_k | #k | table row name | none

Operands are therefore grounded by construction. The grammar does not choose
the right operands; P2-1 and P3-1 address selection.

The regex avoids look-around and backreferences and escapes only regex
metacharacters, so the same string is valid in Python `re` (HF fallback check)
and in the Rust-style dialect used by vLLM's xgrammar / guidance / outlines
backends (vLLM docs, features/structured_outputs.md at v0.34.0).
"""

from __future__ import annotations

import re

from src.data_formatting import REFUSAL_TARGET_V2, visible_evidence_ids
from src.finqa_executor import ALL_OPS
from src.metrics import _NUMBER_RE

_LEADING_DOT_RE = re.compile(r"(?<![\d.])\.\d+")
_META = set("\\.^$|?*+()[]{}-/")
MAX_STEP_REF = 9
CONSTANTS = ["const_m1"] + [
    f"const_{k}" for k in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 100, 1000, 10000, 100000, 1000000, 1000000000)
]


def rx_escape(text: str) -> str:
    return "".join("\\" + ch if ch in _META else ch for ch in text)


def _alt(options: list[str]) -> str:
    uniq = sorted(set(options), key=lambda s: (-len(s), s))  # longest first
    return "(?:" + "|".join(rx_escape(o) for o in uniq) + ")"


def number_surface_forms(context: str) -> set[str]:
    """Number strings a program may use for this context: '$ 5,735.0' yields
    '5735.0', '5735'; '22%' yields '22%', '22'; '(1,974)' yields '1974', '-1974'."""
    forms: set[str] = set()
    for raw in _NUMBER_RE.findall(str(context)):
        s = raw.replace("$", "").replace(",", "").replace(" ", "")
        neg = s.startswith("-")
        body = s.lstrip("-")
        pct = body.endswith("%")
        core = body.rstrip("%")
        if not core or not re.fullmatch(r"\d+(?:\.\d+)?", core):
            continue
        variants = {core}
        if "." in core:
            trimmed = core.rstrip("0").rstrip(".")
            if trimmed:
                variants.add(trimmed)
        else:
            variants.add(core + ".0")
        for v in variants:
            forms.add(v)
            forms.add("-" + v)  # a negative may be written as '(1974)' or '-1974'
            if pct:
                forms.add(v + "%")
            elif neg:
                forms.add("-" + v)
    # Leading-dot decimals ('$ .76') are written '.76' in FinQA programs.
    for raw in _LEADING_DOT_RE.findall(str(context)):
        forms.add(raw)
        forms.add("0" + raw)
        forms.add("-" + raw)
    return forms


def row_names(table: list[list[str]]) -> set[str]:
    return {str(r[0]).strip() for r in table if r and str(r[0]).strip()}


def build_program_regex(context: str, table: list[list[str]]) -> str:
    numbers = sorted(number_surface_forms(context))
    refs = [f"#{k}" for k in range(MAX_STEP_REF + 1)]
    arg = _alt(numbers + CONSTANTS + refs + ["none"] + sorted(row_names(table)))
    op = _alt(list(ALL_OPS))
    step = f"{op}\\({arg}, {arg}\\)"
    return f"{step}(?:, {step})*"


def build_response_regex(example: dict, context: str) -> str:
    """Full-response regex for a v2 prompt built from `example`."""
    ids = _alt(visible_evidence_ids(example))
    program = build_program_regex(context, example.get("table", []))
    answerable = f"<thought>\\nEvidence: {ids}(?:, {ids})*\\nReasoning Steps: {program}\\n</thought>"
    return f"(?:{answerable}|{rx_escape(REFUSAL_TARGET_V2)})"


def matches_grammar(response: str, pattern: str) -> bool:
    return re.fullmatch(pattern, str(response).strip()) is not None
