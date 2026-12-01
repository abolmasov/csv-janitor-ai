from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .executor import apply_plan
from .models import CleaningPlan
from .planner import heuristic_plan, plan_with_llm, summarize_quality
from .profile import profile, read_raw


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="csv-janitor", description="Clean a messy CSV with a reviewed, replayable plan.")
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, help="where to write the cleaned CSV (default: <name>.clean.csv)")
    p.add_argument("--offline", action="store_true", help="use the rule-based planner instead of Claude")
    p.add_argument("--plan-out", type=Path, help="save the plan as JSON so it can be reviewed and replayed")
    p.add_argument("--plan-in", type=Path, help="replay a saved plan instead of planning again")
    p.add_argument("--dry-run", action="store_true", help="print the plan and report, write no data")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    raw = read_raw(args.csv)
    prof = profile(raw)
    warnings: list[str] = []
    if args.plan_in:
        plan = CleaningPlan.model_validate_json(args.plan_in.read_text(encoding="utf-8"))
    elif args.offline:
        plan = heuristic_plan(prof)
    else:
        from .llm import ClaudeLLM

        plan, warnings = plan_with_llm(prof, ClaudeLLM())

    result = apply_plan(raw, plan)

    print("## Plan")
    for step in result.steps:
        mark = "ok  " if step.status == "applied" else "SKIP"
        print(f"  {mark} {step.op:<20} {step.column:<22} changed={step.changed:<4} {step.detail}")
    for note in plan.notes:
        print(f"  note: {note}")
    print("\n## Quality")
    before, after = summarize_quality(raw), summarize_quality(result.df)
    for k in before:
        print(f"  {k:<28} {before[k]!s:>8} -> {after[k]!s}")
    if result.issues or warnings:
        print("\n## Needs a human")
        for issue in warnings + result.issues:
            print(f"  - {issue}")

    if args.plan_out:
        args.plan_out.write_text(json.dumps(plan.model_dump(), indent=2), encoding="utf-8")
    if not args.dry_run:
        out = args.out or args.csv.with_suffix(".clean.csv")
        result.df.to_csv(out, index=False)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
