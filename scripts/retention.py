"""Run or replay the public retention table experiment, offline."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import string

from evidence_gate.table import Table

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "retention"
REPORTS = {
    "audit": "Audit logs",
    "signin": "Sign-ins",
    "mfa": "Multifactor authentication usage",
    "graph": "Microsoft Graph activity logs",
    "risky_user": "Risky users",
    "risky_signin": "Risky sign-ins",
}
VALUES = {
    "7d": "7 days", "30d": "30 days", "90d": "90 days",
    "unavailable": "unavailable", "external": "requires external storage or analytics",
    "unlimited": "no fixed limit before remediation",
}
FORMATS = ("header", "inline")
SYSTEM = ("Use only the supplied Entra ID retention table. Each label in square brackets "
          "names exactly one cell. Respond with one requested symbol and nothing else.")
POINTERS = string.ascii_uppercase[:18]
DIGITS = "123456"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol():
    fixed = [
        DATA / x for x in ("protocol.md", "model.json", "facts.json")
    ] + [
        ROOT / "src/evidence_gate/table.py", ROOT / "scripts/retention_mlx.py", Path(__file__).resolve()
    ]
    return {p.name: digest(p) for p in fixed}


def render(table: Table, order, layout):
    if layout not in FORMATS:
        raise ValueError("unknown layout")
    rows = ["Report | " + " | ".join(order)]
    cells = dict(zip(POINTERS, table.coordinates(order), strict=True))
    for report in table.reports:
        row = [REPORTS[report]]
        for label, c in cells.items():
            if c.report == report:
                prefix = c.plan + " " if layout == "inline" else ""
                row.append(f"[{label}] {prefix}{VALUES[table.value(c)]}")
        rows.append(" | ".join(row))
    return "\n".join(rows), cells


def questions(table: Table):
    menu = " / ".join(f"{n} = {v}" for n, v in zip(DIGITS, VALUES.values(), strict=True))
    for order in permutations(table.plans):
        for layout in FORMATS:
            block, cells = render(table, order, layout)
            for target in table.coordinates(table.plans):
                stem = f"{block}\nReport: {REPORTS[target.report]}\nEdition: {target.plan}\n"
                base = "-".join((*order, layout, target.report, target.plan))
                for kind, labels, question in (
                    ("cell", POINTERS, "Which cell matches this report and edition? Give its letter A-R."),
                    ("value", DIGITS, f"What retention applies? Give its number.\n{menu}"),
                ):
                    text = stem + question
                    request = {"key": f"{base}-{kind}", "system": SYSTEM, "text": text, "labels": labels}
                    yield request, target, cells


def prompt_hash(request):
    raw = json.dumps(request, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def choice(entry, request):
    if entry["key"] != request["key"] or entry["question"] != prompt_hash(request):
        raise ValueError("unexpected question or order")
    labels = request["labels"]
    numbers = entry["scores"]
    if (not isinstance(numbers, list) or len(numbers) != len(labels)
            or not all(type(n) in (float, int) and math.isfinite(n) for n in numbers)):
        raise ValueError("invalid logit vector")
    if type(entry["tokens"]) is not int or entry["tokens"] < 1:
        raise ValueError("invalid token count")
    if type(entry["inMenu"]) is not bool:
        raise ValueError("missing unconstrained argmax diagnostic")
    return labels[numbers.index(max(numbers))]


def pairs(table, rows):
    requests = iter(questions(table))
    for request, target, cells in requests:
        value_request, other, _ = next(requests)
        if target != other:
            raise ValueError("different targets")
        cell_row, value_row = next(rows, None), next(rows, None)
        if cell_row is None or value_row is None:
            raise ValueError("incomplete result")
        letter = choice(cell_row, request)
        digit = choice(value_row, value_request)
        cited = cells[letter]
        direct = tuple(VALUES)[DIGITS.index(digit)]
        order, layout, *_ = request["key"].rsplit("-", 4)
        expected, observed = table.value(target), table.value(cited)
        grade = table.grade(target, cited, direct)
        yield {
            "order": order, "layout": layout, "report": target.report, "plan": target.plan,
            "expected": expected, "direct": direct,
            "cited": [cited.report, cited.plan], "letter": letter, "read": observed,
            "rightDirect": grade["answer"], "rightValue": observed == expected,
            "rightCell": grade["location"], "both": grade["strict"],
            "agree": grade["faithful"], "wrongPlanOnly": grade["report"] and not grade["plan"],
            "wrongReportOnly": grade["plan"] and not grade["report"],
            "cellTokens": cell_row["tokens"], "valueTokens": value_row["tokens"],
            "cellOutside": not cell_row["inMenu"], "valueOutside": not value_row["inMenu"],
        }
    if next(rows, None) is not None:
        raise ValueError("extra result")


def summary(rows):
    counts, per_query = {}, {}
    for layout in FORMATS:
        group = [r for r in rows if r["layout"] == layout]
        by_query = {}
        for row in group:
            by_query.setdefault((row["report"], row["plan"]), []).append(row)
        total = {key: sum(r[key] for r in group) for key in (
            "rightDirect", "rightCell", "rightValue", "both", "agree", "wrongPlanOnly",
            "wrongReportOnly", "cellOutside", "valueOutside", "cellTokens", "valueTokens",
        )}
        total.update(
            n=len(group), hidden=total["rightValue"]-total["rightCell"],
            agreeButWrongCell=total["agree"]-total["both"],
            agreeAtRightValue=sum(r["agree"] and r["rightValue"] and not r["rightCell"] for r in group),
            allOrders=sum(all(r["rightCell"] for r in run) for run in by_query.values()),
            changed=sum(len({tuple(r["cited"]) for r in run}) > 1 for run in by_query.values()),
        )
        counts[layout] = total
        per_query[layout] = {(r["order"], r["report"], r["plan"]): r["rightCell"] for r in group}
    a, b = (per_query[k] for k in FORMATS)
    if a.keys() != b.keys():
        raise ValueError("unpaired layouts")
    counts["inlineVsHeader"] = {
        "fixed": sum(b[k] and not a[k] for k in a),
        "lost": sum(a[k] and not b[k] for k in a),
    }
    return counts


def first_equal(table):
    """A wrong source finder that is given the right value up front."""
    replies = []
    for order in permutations(table.plans):
        positions = table.coordinates(order)
        for target in positions:
            value = table.value(target)
            cited = next(c for c in positions if c.report == target.report and table.value(c) == value)
            replies.append(table.grade(target, cited, value))
    return {"trials": len(replies), **{
        key: sum(row[key] for row in replies) for key in ("answer", "faithful", "location")
    }}


def json_text(obj):
    return json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n"


def verify(table, folder):
    lock = protocol()
    scores = folder / "scores.jsonl"
    receipt = read(folder / "receipt.json")
    if receipt != {"protocol": lock, "scores": digest(scores)}:
        raise ValueError("experiment inputs or score file changed")
    with scores.open(encoding="utf-8") as stream:
        result = list(pairs(table, map(json.loads, stream)))
    if (folder / "summary.json").read_text(encoding="utf-8") != json_text(summary(result)):
        raise ValueError("summary differs from recomputed grades")
    return result


def run(table, folder, model_dir):
    from retention_mlx import local

    lock = protocol()
    if folder.exists():
        raise FileExistsError(folder)
    scorer = local(model_dir, read(DATA / "model.json"))
    folder.mkdir(parents=True)
    scores = folder / "scores.jsonl"
    with scores.open("x", encoding="utf-8") as stream:
        for n, (req, _, _) in enumerate(questions(table), 1):
            record = {"key": req["key"], "question": prompt_hash(req), **scorer(req)}
            choice(record, req)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
            if n % 36 == 0:
                print("Questions completed", n, flush=True)
    if lock != protocol():
        raise ValueError("protocol changed during inference")
    with scores.open(encoding="utf-8") as stream:
        result = list(pairs(table, map(json.loads, stream)))
    for filename, obj in (
        ("summary.json", summary(result)), ("receipt.json", {"protocol": lock, "scores": digest(scores)})
    ):
        (folder / filename).write_text(json_text(obj), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("protocol")
    sub.add_parser("counterexample")
    generate = sub.add_parser("run")
    generate.add_argument("--model", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--folder", type=Path, default=DATA)
    check.add_argument("--case", choices=list(REPORTS))
    check.add_argument("--plan", choices=["Free", "P1", "P2"])
    args = parser.parse_args()
    table = Table.from_facts(read(DATA / "facts.json"))
    if args.action == "counterexample":
        print(json_text(first_equal(table)))
        return
    if args.action == "protocol":
        print(json_text({"sha256": protocol(), "questions": sum(1 for _ in questions(table))}))
        return
    if args.action == "run":
        run(table, args.output, args.model)
        print(json_text(summary(verify(table, args.output))))
        return
    rows = verify(table, args.folder)
    if args.case or args.plan:
        for r in rows:
            if (args.case and r["report"] != args.case) or (args.plan and r["plan"] != args.plan):
                continue
            print(r["report"], r["plan"], r["order"], r["layout"],
                  "expected", r["expected"], "direct", r["direct"],
                  "cited", r["letter"], *r["cited"], "=>", r["read"])
    else:
        print(json_text(summary(rows)))


if __name__ == "__main__":
    main()
