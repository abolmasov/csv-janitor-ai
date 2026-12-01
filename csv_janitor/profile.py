"""Cheap, deterministic column profiling. This is all the model sees:
column statistics and samples, never the full file."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field

import pandas as pd

MISSING_TOKENS = {"", "n/a", "na", "null", "none", "-", "--", "nan", "?"}
NUMERIC = re.compile(r"^\(?-?[$€£]?\s*[\d,]*\.?\d+\s*(usd|eur|gbp)?\)?$", re.I)
BOOL_TOKENS = {"yes", "no", "y", "n", "true", "false", "1", "0"}


def is_missing(value: str) -> bool:
    return value.strip().lower() in MISSING_TOKENS


def looks_numeric(value: str) -> bool:
    return bool(NUMERIC.match(value.strip()))


def looks_date(value: str) -> bool:
    v = value.strip()
    if not re.search(r"\d", v) or looks_numeric(v):
        return False
    return not pd.isna(pd.to_datetime(v, errors="coerce", format="mixed"))


@dataclass
class ColumnProfile:
    name: str
    filled: int
    missing_like: int
    distinct: int
    samples: list[str]
    whitespace_issues: int
    numeric_share: float
    date_share: float
    boolean_share: float
    case_variants: list[list[str]] = field(default_factory=list)


@dataclass
class TableProfile:
    rows: int
    duplicate_rows: int
    empty_rows: int
    columns: list[ColumnProfile]

    def to_prompt(self) -> str:
        lines = [f"rows={self.rows} duplicate_rows={self.duplicate_rows} empty_rows={self.empty_rows}"]
        for c in self.columns:
            d = asdict(c)
            lines.append(f"column {c.name!r}: " + ", ".join(f"{k}={v!r}" for k, v in d.items() if k != "name"))
        return "\n".join(lines)


def read_raw(path) -> pd.DataFrame:
    """Read everything as text so cleaning decisions stay explicit."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=False)


def profile(df: pd.DataFrame, sample_size: int = 12) -> TableProfile:
    cols: list[ColumnProfile] = []
    for name in df.columns:
        values = [str(v) for v in df[name].tolist() if not (isinstance(v, float) and pd.isna(v))]
        present = [v for v in values if not is_missing(v)]
        n = len(present) or 1
        by_lower: dict[str, set[str]] = {}
        for v in present:
            by_lower.setdefault(v.strip().lower(), set()).add(v.strip())
        counts = Counter(values)
        cols.append(
            ColumnProfile(
                name=name,
                filled=len(present),
                missing_like=len(values) - len(present),
                distinct=len(set(present)),
                samples=[v for v, _ in counts.most_common(sample_size)],
                whitespace_issues=sum(v != v.strip() for v in values),
                numeric_share=round(sum(looks_numeric(v) for v in present) / n, 2),
                date_share=round(sum(looks_date(v) for v in present) / n, 2),
                boolean_share=round(sum(v.strip().lower() in BOOL_TOKENS for v in present) / n, 2),
                case_variants=[sorted(s) for s in by_lower.values() if len(s) > 1][:10],
            )
        )
    stripped = df.apply(lambda s: s.astype(str).str.strip())
    empty = int((stripped == "").all(axis=1).sum())
    return TableProfile(len(df), int(df.duplicated().sum()), empty, cols)
