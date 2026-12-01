from __future__ import annotations

import re

import pandas as pd

from .llm import LLMError, StructuredLLM
from .models import CleaningPlan, Operation, op
from .profile import TableProfile, is_missing

SYSTEM = """You are a data engineer preparing a CSV for loading into a warehouse.
You see a column profile, not the full file. Propose an ordered cleaning plan using only the
allowed operations. Rules:
- Rename columns to snake_case. Later operations must use the NEW column names.
- Run strip_whitespace and standardize_missing before type conversions.
- Use map_values to merge spellings of the same real-world value (e.g. "U.S." and "USA").
  Map only values listed in the samples; never invent data.
- parse_date: pick dayfirst or monthfirst from evidence in the samples (a value like 14/01 proves dayfirst).
  If the evidence is unclear, choose the likelier option and add a note.
- Only convert a column's type if almost all of its values fit that type.
- Put in notes anything a human should decide. Do not guess silently."""

ALLOWED = """Allowed operations (column="" for table-wide ones; unused fields = "" or []):
rename_column(column, argument=new name) | strip_whitespace(column) | standardize_missing(column, argument=extra tokens, comma-separated)
normalize_case(column, argument=lower|upper|title) | map_values(column, mapping=[{source,target}])
to_number(column) | to_boolean(column) | parse_date(column, argument=dayfirst|monthfirst)
drop_duplicates() | drop_empty_rows()"""


def plan_with_llm(profile: TableProfile, llm: StructuredLLM) -> tuple[CleaningPlan, list[str]]:
    try:
        return llm.generate(system=SYSTEM, prompt=f"{ALLOWED}\n\nProfile:\n{profile.to_prompt()}", schema=CleaningPlan), []
    except LLMError as exc:
        return heuristic_plan(profile), [f"planner failed ({exc}); used heuristic plan"]


def snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.strip().lower()).strip("_") or "column"


def heuristic_plan(p: TableProfile) -> CleaningPlan:
    """Offline baseline: rules over the profile. No semantic merges (it can't know U.S. == USA)."""
    ops: list[Operation] = [op("drop_empty_rows", reason="blank lines")]
    for c in p.columns:
        new = snake(c.name)
        if new != c.name:
            ops.append(op("rename_column", c.name, new, reason="snake_case"))
        if c.whitespace_issues:
            ops.append(op("strip_whitespace", new, reason=f"{c.whitespace_issues} padded values"))
        if c.missing_like:
            ops.append(op("standardize_missing", new, reason=f"{c.missing_like} placeholder values"))
        if c.boolean_share >= 0.8:
            ops.append(op("to_boolean", new, reason=f"{c.boolean_share:.0%} boolean-like"))
        elif c.numeric_share >= 0.8:
            ops.append(op("to_number", new, reason=f"{c.numeric_share:.0%} numeric-like"))
        elif c.date_share >= 0.8:
            ops.append(op("parse_date", new, "monthfirst", reason=f"{c.date_share:.0%} date-like; order assumed"))
        elif c.case_variants:
            mapping = {}
            for group in c.case_variants:
                target = _most_common_case(group)
                mapping.update({v: target for v in group if v != target})
            ops.append(op("map_values", new, mapping=mapping, reason="case variants"))
    ops.append(op("drop_duplicates", reason="exact duplicate rows"))
    return CleaningPlan(operations=ops, notes=["heuristic plan: date order assumed monthfirst; no semantic value merges"])


def _most_common_case(group: list[str]) -> str:
    return sorted(group, key=lambda v: (v != v.title(), v))[0]


def summarize_quality(df: pd.DataFrame) -> dict[str, float]:
    """Share of cells that are missing-like text, and share padded with whitespace."""
    cells = [v for col in df.columns for v in df[col].tolist()]
    text = [v for v in cells if isinstance(v, str)]
    total = len(cells) or 1
    return {
        "missing_like_text": round(sum(is_missing(v) for v in text) / total, 3),
        "padded_text": round(sum(v != v.strip() for v in text) / total, 3),
        "distinct_values_per_column": round(sum(df[c].nunique(dropna=True) for c in df.columns) / max(len(df.columns), 1), 1),
        "rows": len(df),
    }


