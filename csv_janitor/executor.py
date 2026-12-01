"""Apply a CleaningPlan using a fixed set of operations.

The model chooses *which* operations to run. It never supplies code. Every
operation is validated before it runs, and every change is counted, so the
report shows exactly what happened to the data.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import pandas as pd

from .models import CleaningPlan, Operation
from .profile import BOOL_TOKENS, MISSING_TOKENS

TABLE_OPS = {"drop_duplicates", "drop_empty_rows"}
TRUE = {"yes", "y", "true", "1"}
AMBIGUOUS_SLASH_DATE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}\s*$")


@dataclass
class StepResult:
    op: str
    column: str
    changed: int
    status: str  # applied | skipped
    detail: str = ""


@dataclass
class RunResult:
    df: pd.DataFrame
    steps: list[StepResult] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _changed(before: pd.Series, after: pd.Series) -> int:
    b = before.astype(object).where(before.notna(), None)
    a = after.astype(object).where(after.notna(), None)
    return int((b != a).sum())


def _to_number(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None, True
    s = str(value).strip()
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"(?i)usd|eur|gbp|[$€£,\s()]", "", s)
    try:
        n = float(s)
    except ValueError:
        return value, False
    return (-n if neg else n), True


YEAR_FIRST = re.compile(r"^\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\s*$")


def _parse_date(value, dayfirst: bool) -> str | None:
    """One value -> ISO date string, or None if unparseable.

    Year-first values are always read as Y-M-D: pandas' `dayfirst` would
    otherwise turn 2026-02-11 into 2026-11-02.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    if m := YEAR_FIRST.match(value):
        try:
            ts = pd.Timestamp(year=int(m.group(1)), month=int(m.group(2)), day=int(m.group(3)))
        except ValueError:
            ts = None
    else:
        with warnings.catch_warnings():  # pandas warns when it overrides the day/month order; we report ambiguity ourselves
            warnings.simplefilter("ignore", UserWarning)
            ts = pd.to_datetime(value.strip(), errors="coerce", dayfirst=dayfirst)
    return None if ts is None or pd.isna(ts) else ts.strftime("%Y-%m-%d")


def apply_plan(df: pd.DataFrame, plan: CleaningPlan) -> RunResult:
    result = RunResult(df.copy())
    for operation in plan.operations:
        result.steps.append(_apply_one(result, operation))
    return result


def _apply_one(res: RunResult, o: Operation) -> StepResult:
    df = res.df
    skip = lambda why: StepResult(o.op, o.column, 0, "skipped", why)  # noqa: E731

    if o.op in TABLE_OPS:
        before = len(df)
        if o.op == "drop_duplicates":
            res.df = df.drop_duplicates().reset_index(drop=True)
        else:
            blank = df.apply(lambda s: s.isna() | (s.astype(str).str.strip() == "")).all(axis=1)
            res.df = df[~blank].reset_index(drop=True)
        return StepResult(o.op, "", before - len(res.df), "applied", "rows removed")

    if o.column not in df.columns:
        return skip(f"unknown column {o.column!r}")
    col = df[o.column]

    if o.op == "rename_column":
        new = o.argument.strip()
        if not new or (new in df.columns and new != o.column):
            return skip(f"invalid or clashing name {new!r}")
        res.df = df.rename(columns={o.column: new})
        return StepResult(o.op, o.column, 1, "applied", f"-> {new}")

    if o.op == "strip_whitespace":
        new_col = col.map(lambda v: v.strip() if isinstance(v, str) else v)
    elif o.op == "standardize_missing":
        extra = {t.strip().lower() for t in o.argument.split(",") if t.strip()}
        tokens = MISSING_TOKENS | extra
        new_col = col.map(lambda v: None if isinstance(v, str) and v.strip().lower() in tokens else v)
    elif o.op == "normalize_case":
        fn = {"lower": str.lower, "upper": str.upper, "title": str.title}.get(o.argument)
        if fn is None:
            return skip(f"case must be lower/upper/title, got {o.argument!r}")
        new_col = col.map(lambda v: fn(v) if isinstance(v, str) else v)
    elif o.op == "map_values":
        if not o.mapping:
            return skip("empty mapping")
        table = {m.source: m.target for m in o.mapping}
        new_col = col.map(lambda v: table.get(v, v) if isinstance(v, str) else v)
    elif o.op == "to_number":
        pairs = [_to_number(v) for v in col.tolist()]
        bad = [str(v) for v, ok in pairs if not ok]
        if bad:
            res.issues.append(f"{o.column}: {len(bad)} value(s) not numeric, left unchanged: {bad[:5]}")
        new_col = pd.Series([v for v, _ in pairs], index=col.index, dtype=object)
    elif o.op == "to_boolean":
        bad = [v for v in col.dropna() if str(v).strip().lower() not in BOOL_TOKENS]
        if bad:
            res.issues.append(f"{o.column}: {len(bad)} value(s) not boolean, left unchanged: {bad[:5]}")
        new_col = col.map(
            lambda v: (str(v).strip().lower() in TRUE) if isinstance(v, str) and v.strip().lower() in BOOL_TOKENS else v
        ).astype(object)
    elif o.op == "parse_date":
        if o.argument not in ("dayfirst", "monthfirst"):
            return skip(f"argument must be dayfirst/monthfirst, got {o.argument!r}")
        dayfirst = o.argument == "dayfirst"
        ambiguous = sum(
            1 for v in col.dropna()
            if (m := AMBIGUOUS_SLASH_DATE.match(str(v))) and int(m.group(1)) <= 12 and int(m.group(2)) <= 12
            and m.group(1) != m.group(2)
        )
        if ambiguous:
            res.issues.append(f"{o.column}: {ambiguous} ambiguous date(s) read as {o.argument}; confirm with the data owner")
        raw = col.tolist()
        parsed = [_parse_date(v, dayfirst) for v in raw]
        bad = [v for v, p in zip(raw, parsed) if p is None and isinstance(v, str) and v.strip()]
        if bad:
            res.issues.append(f"{o.column}: {len(bad)} value(s) not a date, left unchanged: {bad[:5]}")
        new_col = pd.Series([p if p is not None else v for p, v in zip(parsed, raw)], index=col.index, dtype=object)
    else:  # pragma: no cover - schema prevents this
        return skip("unsupported operation")

    changed = _changed(col, new_col)
    res.df = df.assign(**{o.column: new_col})
    return StepResult(o.op, o.column, changed, "applied")
