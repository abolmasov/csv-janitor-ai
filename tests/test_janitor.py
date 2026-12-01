from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from csv_janitor.executor import apply_plan
from csv_janitor.llm import LLMError, strict_json_schema
from csv_janitor.models import CleaningPlan, op
from csv_janitor.planner import heuristic_plan, plan_with_llm
from csv_janitor.profile import profile, read_raw

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def frame(**cols) -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(v, dtype=object) for k, v in cols.items()})


def run(df, *ops):
    return apply_plan(df, CleaningPlan(operations=list(ops), notes=[]))


def test_profile_detects_problems() -> None:
    prof = profile(read_raw(EXAMPLES / "messy_customers.csv"))
    by_name = {c.name: c for c in prof.columns}
    assert prof.duplicate_rows == 1 and prof.empty_rows == 1
    assert by_name[" Customer Name "].whitespace_issues == 2
    assert by_name["MRR"].missing_like == 4  # N/A x2, "-", and the blank row
    assert by_name["Active?"].boolean_share == 1.0


def test_dates_dayfirst_does_not_corrupt_iso_dates() -> None:
    df = frame(d=["2026-02-11", "2026/02/03", "14/01/2026", "05/02/2026", "Jan 20, 2026", "not a date"])
    res = run(df, op("parse_date", "d", "dayfirst"))
    assert res.df["d"].tolist() == ["2026-02-11", "2026-02-03", "2026-01-14", "2026-02-05", "2026-01-20", "not a date"]
    assert any("ambiguous" in i for i in res.issues)
    assert any("not a date" in i for i in res.issues)


def test_numbers_currency_and_negatives() -> None:
    df = frame(m=["$1,200.00", "(19.00)", "4500 USD", " 99 ", "abc", None])
    res = run(df, op("to_number", "m"))
    assert res.df["m"].tolist()[:4] == [1200.0, -19.0, 4500.0, 99.0]
    assert res.df["m"].tolist()[4] == "abc"
    assert any("not numeric" in i for i in res.issues)


def test_booleans_and_mapping() -> None:
    df = frame(a=["yes", "N", "TRUE", "maybe"], c=["U.S.", "USA", "France", "usa"])
    res = run(df, op("to_boolean", "a"), op("map_values", "c", mapping={"U.S.": "United States", "USA": "United States"}))
    assert res.df["a"].tolist() == [True, False, True, "maybe"]
    assert res.df["c"].tolist() == ["United States", "United States", "France", "usa"]


def test_invalid_operations_are_skipped_not_applied() -> None:
    df = frame(a=["x"], b=["y"])
    res = run(df, op("strip_whitespace", "nope"), op("rename_column", "a", "b"), op("normalize_case", "a", "sideways"))
    assert [s.status for s in res.steps] == ["skipped"] * 3
    assert res.df.equals(df)


def test_rename_then_use_new_name() -> None:
    res = run(frame(**{" Name ": [" Ada "]}), op("rename_column", " Name ", "name"), op("strip_whitespace", "name"))
    assert res.df["name"].tolist() == ["Ada"]


def test_heuristic_plan_end_to_end() -> None:
    raw = read_raw(EXAMPLES / "messy_customers.csv")
    res = apply_plan(raw, heuristic_plan(profile(raw)))
    assert len(res.df) == 10
    assert all(s.status == "applied" for s in res.steps)
    assert set(res.df["active"].dropna()) == {True, False}


def test_reviewed_plan_replays() -> None:
    raw = read_raw(EXAMPLES / "messy_customers.csv")
    plan = CleaningPlan.model_validate_json((EXAMPLES / "reviewed_plan.json").read_text())
    res = apply_plan(raw, plan)
    assert set(res.df["country"]) == {"United Kingdom", "United States", "Netherlands"}
    assert res.df.loc[res.df["customer_name"] == "Barbara Liskov", "signup_date"].item() == "2026-02-11"
    expected = pd.read_csv(EXAMPLES / "clean_customers.csv", dtype=str, keep_default_na=False)
    actual = pd.read_csv(pd.io.common.StringIO(res.df.to_csv(index=False)), dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(actual, expected)


class FailingLLM:
    def generate(self, **_):
        raise LLMError("offline")


def test_planner_falls_back_to_heuristics() -> None:
    prof = profile(read_raw(EXAMPLES / "messy_customers.csv"))
    plan, warnings = plan_with_llm(prof, FailingLLM())
    assert plan.operations and "heuristic" in warnings[0]


def test_plan_schema_is_strict() -> None:
    text = json.dumps(strict_json_schema(CleaningPlan))
    assert "$ref" not in text and '"additionalProperties": false' in text
