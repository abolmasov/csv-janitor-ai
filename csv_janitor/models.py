from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

OpName = Literal[
    "rename_column",      # argument = new column name
    "strip_whitespace",   # column
    "standardize_missing",  # column; argument = comma-separated extra tokens meaning "missing"
    "normalize_case",     # column; argument = lower | upper | title
    "map_values",         # column; mapping = exact source -> target replacements
    "to_number",          # column; strips currency symbols, thousands separators, (x) negatives
    "to_boolean",         # column; yes/no/y/n/true/false/1/0
    "parse_date",         # column; argument = dayfirst | monthfirst
    "drop_duplicates",    # table-wide; column = ""
    "drop_empty_rows",    # table-wide; column = ""
]


class ValueMap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: OpName
    column: str
    argument: str
    mapping: list[ValueMap]
    reason: str


class CleaningPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operations: list[Operation]
    notes: list[str]  # anything a human should decide, e.g. ambiguous columns


def op(name: str, column: str = "", argument: str = "", mapping: dict[str, str] | None = None, reason: str = "") -> Operation:
    """Convenience constructor for code-built plans and tests."""
    return Operation(
        op=name, column=column, argument=argument, reason=reason,
        mapping=[ValueMap(source=k, target=v) for k, v in (mapping or {}).items()],
    )
