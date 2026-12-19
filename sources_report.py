"""Source register for PypsaKS: open in Spyder and press F5.

Checks that every value listed in data/sources/parameter_sources.csv still
matches the value the model actually reads, then writes one Excel table of
parameters, sources and references for the manuscript (Supplementary Table).

It does not run or change the dispatch model.
"""
from pathlib import Path
import csv
import dataclasses
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "data" / "sources"
JSON_FILES = {
    "econ": ROOT / "data" / "economics" / "assumptions.json",
    "mc": ROOT / "data" / "uncertainty" / "monte_carlo.json",
    "op": ROOT / "data" / "operation.json",
    "ev": ROOT / "data" / "ev" / "ev_v2g.json",
}
MISSING = "SOURCE NEEDED"


def _read(name):
    with open(SOURCES / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(text))]


def _actual(check):
    """Return the numbers the model reads for one register row."""
    kind, _, key = check.partition(":")
    if kind in JSON_FILES:
        value = json.loads(JSON_FILES[kind].read_text(encoding="utf-8"))
        for part in key.split("."):
            value = value[part]
    else:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        if kind == "config":
            from src import config
            value = getattr(config, key)
        elif kind == "unit":
            from src import scenarios
            unit = getattr(scenarios, key)
            value = list(dataclasses.astuple(unit)[1:3])  # minimum, maximum output
        else:
            raise ValueError(f"Unknown check type: {check}")
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, (list, tuple)):
        value = [value]
    return [float(v) for v in value]


def check_register():
    """Return (rows, references, problems). Problems is empty when all is consistent."""
    rows, refs = _read("parameter_sources.csv"), _read("references.csv")
    keys = {r["Key"] for r in refs}
    problems = []
    for row in rows:
        for key in [k.strip() for k in row["Reference_keys"].split(";") if k.strip()]:
            if key != MISSING and key not in keys:
                problems.append(f"{row['Parameter']}: unknown reference key {key}")
        if row["Check"]:
            listed, actual = _numbers(row["Value"]), _actual(row["Check"])
            n = min(len(listed), len(actual))
            if n == 0 or any(abs(a - b) > 1e-9 * max(1.0, abs(b)) for a, b in zip(listed[:n], actual[:n])):
                problems.append(f"{row['Parameter']}: register says {row['Value']}, model reads {actual}")
    return rows, refs, problems


def write_table(rows, refs, path=None):
    import pandas as pd
    path = Path(path) if path else SOURCES / "Parameter_sources_table.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(rows).drop(columns=["Check"]).to_excel(writer, sheet_name="Parameters", index=False)
        pd.DataFrame(refs).to_excel(writer, sheet_name="References", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            for column in sheet.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in column)
                sheet.column_dimensions[column[0].column_letter].width = min(70, max(12, width + 2))
    return path


def main():
    rows, refs, problems = check_register()
    by_status = {}
    for row in rows:
        by_status[row["Status"]] = by_status.get(row["Status"], 0) + 1
    missing = [r["Parameter"] for r in rows if MISSING in r["Reference_keys"]]
    print(f"[SOURCES] {len(rows)} parameters, {len(refs)} references")
    for status, count in sorted(by_status.items()):
        print(f"[SOURCES]   {status}: {count}")
    print(f"[SOURCES] Parameters still without a source: {len(missing)}")
    for name in missing:
        print(f"[SOURCES]   - {name}")
    for problem in problems:
        print(f"[SOURCES] MISMATCH {problem}")
    print(f"[SOURCES] Table written to {write_table(rows, refs)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
