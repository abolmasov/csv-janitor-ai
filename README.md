# csv-janitor-ai

Cleans messy CSV exports with a **plan Claude proposes and plain code executes**. The model picks from a fixed menu of operations and never writes code. Every step is validated and its changes are counted, and anything ambiguous goes on a *needs a human* list.

> Proof-of-concept. It targets the boring work at the start of every data project: six spellings of "United States", dates in three formats, `$1,200.00` stored as text, `N/A` and `-` meaning "missing", and the duplicated row somebody pasted twice.

## How it works

```
messy.csv ──▶ profile (pandas) ──▶ Claude ──▶ CleaningPlan (JSON) ──▶ executor ──▶ clean.csv
              per-column stats      sees stats    ordered ops from      validates each op,
              + ~12 sample values   + samples     a closed menu         counts changed cells,
              never the full file  only                                 reports what it couldn't do
                                                        │
                                                        └──▶ --plan-out plan.json  (review, edit, commit)
                                                             --plan-in  plan.json  (replay on next month's export, no LLM)
```

Operations: `rename_column`, `strip_whitespace`, `standardize_missing`, `normalize_case`, `map_values`, `to_number`, `to_boolean`, `parse_date`, `drop_duplicates`, `drop_empty_rows`.

Design choices:

- **The model plans, code runs.** There's no `exec` and no generated pandas. A bad plan can only skip steps: unknown columns, clashing renames, and bad arguments are rejected and shown as `SKIP`.
- **Plans are reviewable artifacts.** Save the plan as JSON, review it like code, and replay it on the next export without calling the model again.
- **Problems are reported, not fixed silently.** Values that don't convert stay unchanged and are listed. Ambiguous dates such as `05/02/2026` are counted and flagged even after a day/month order is chosen.
- **The model sees only a small sample.** Profiles carry column statistics and a few sample values, so cost doesn't grow with file size. Those samples are sent to the API, so check your data policy before running it on personal data.
- **A rule-based planner is the offline baseline.** It handles whitespace, placeholders, and types, but it can't know that `U.K.` and `United Kingdom` are the same country, or infer day-first dates from `14/01/2026`. That gap is what Claude fills.
- **Refusal fallback is on.** Requests use the server-side `fallbacks: "default"` option.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# No API key: rule-based planner
python -m csv_janitor examples/messy_customers.csv --offline --dry-run

# Replay the reviewed example plan (no API key)
python -m csv_janitor examples/messy_customers.csv --plan-in examples/reviewed_plan.json --out clean.csv

# With Claude (ANTHROPIC_API_KEY, or an `ant auth login` profile)
python -m csv_janitor my_export.csv --plan-out plan.json --dry-run   # look at the plan first
python -m csv_janitor my_export.csv --plan-in plan.json              # then apply it
```

## Example

Input ([examples/messy_customers.csv](examples/messy_customers.csv)):

```
 Customer Name ,E-mail,Signup Date,Country,Plan,MRR,Active?
Grace Hopper ,GRACE@EXAMPLE.COM,14/01/2026,United Kingdom,Pro,$99,Y
Donald Knuth,don@example.com,11 Feb 2026,U.S.,Enterprise,4500 USD,false
Radia Perlman,radia@example.com,03/01/2026,usa,basic,(19.00),no
...
```

Output after replaying [examples/reviewed_plan.json](examples/reviewed_plan.json), a hand-written example of a reviewed plan (not captured model output):

```
customer_name,email,signup_date,country,plan,mrr_usd,is_active
Grace Hopper,grace@example.com,2026-01-14,United Kingdom,pro,99.0,True
Donald Knuth,don@example.com,2026-02-11,United States,enterprise,4500.0,False
Radia Perlman,radia@example.com,2026-01-03,United States,basic,-19.0,False

## Quality
  missing_like_text               0.143 -> 0.0
  padded_text                     0.036 -> 0.0
  rows                               12 -> 10
## Needs a human
  - signup_date: 2 ambiguous date(s) read as dayfirst; confirm with the data owner
```

## Layout

| Path | Role |
|---|---|
| `csv_janitor/profile.py` | Column profiling: missing-like tokens, numeric, date and boolean shares, case variants |
| `csv_janitor/planner.py` | Claude planner prompt, rule-based fallback, quality summary |
| `csv_janitor/executor.py` | Validated operations with change counts and issue reporting |
| `csv_janitor/models.py` | `CleaningPlan` schema shared by the model, the JSON files, and the executor |
| `csv_janitor/llm.py` | Claude backend with JSON-schema output |

## Tests

```bash
pytest -q
```

Coverage includes a regression test for a real pandas pitfall: `dayfirst=True` also swaps month and day in ISO dates (`2026-02-11` → `2026-11-02`). The executor reads year-first dates separately for that reason.

## Next steps

- Column-level validation rules in the plan (`email` must match a pattern, `mrr_usd >= 0`)
- Excel and Parquet input
- Diff view of changed cells for review

## License

MIT
