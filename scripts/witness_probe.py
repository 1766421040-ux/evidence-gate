"""Rebuild and inspect bounded agreement checks. No model or network."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from math import comb
from pathlib import Path

from catalogue_cases import suites
from evidence_gate.catalogue import review_catalogue
from evidence_gate.data import canonical
from evidence_gate.witness import Manifest, audit, recheck
from evidence_gate.witness_policy import PolicyIndex
from evidence_gate.witness_zones import CoveringIndex, ZoneIndex, longitude_order, region_order


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/witness"
TRANSFER = ROOT / "experiments/catalogue/transfer.json"
SPEC = json.loads((HERE / "protocol.json").read_text())
BUDGETS = SPEC["bench"]["budgets"]
PAGE_SIZES = SPEC["bench"]["page_sizes"]
SOURCES = [
    "experiments/witness/zones.json", "experiments/witness/protocol.json",
    "experiments/catalogue/transfer.json",
    "scripts/witness_probe.py", "scripts/catalogue_cases.py", "scripts/freeze_zones.py",
    *("src/evidence_gate/" + name + ".py"
      for name in ("catalogue", "temporal", "witness", "witness_policy", "witness_zones", "data")),
]


def expected(gold):
    if not gold:
        return "missing"
    return "agreement" if len(set(gold.values())) == 1 else "conflict"


def correct(claim, gold):
    """Check the reason and exact citations or actual opposing witnesses."""
    if claim.reason != expected(gold):
        return False
    if claim.reason == "agreement":
        return set(claim.evidence) == set(gold) and set(gold.values()) == {claim.value}
    if claim.reason == "conflict":
        return (len(claim.evidence) == 2 and all(k in gold for k in claim.evidence)
                and len({gold[k] for k in claim.evidence}) == 2)
    return claim.reason == "missing"


def prefix(manifest, fetch, order, cap, page_size):
    """Deliberately unsafe control: treat the visible prefix as the entire catalogue."""
    keys = tuple(order[:cap])
    partial = Manifest(manifest.query, manifest.revision, keys, len(keys))
    return audit(partial, fetch, eager=True, page_size=page_size)


def chance(values, cap):
    """Exact random-order expectation for the structured, all-matching task."""
    n = len(values)
    end = min(cap, n) if cap is not None else n
    counts = Counter(values)

    def survived(k):
        if k == 0:
            return Fraction(1)
        return Fraction(sum(comb(c, k) for c in counts.values()), comb(n, k))

    reads = sum((survived(j) for j in range(end)), Fraction())
    detected = 1 - survived(end)
    return reads, detected


def stats(receipt, gold, n):
    claim = receipt.conclusion
    ok = correct(claim, gold)
    conflict = expected(gold) == "conflict"
    cost = len(receipt.rows)
    # The unsafe prefix can get the *answer* right with unexamined distractors.
    # It cannot certify a universal conclusion with missing candidates.
    supported = claim.reason == "conflict" or (cost == n and claim.decided)
    return {
        "n": 1, "correct": int(ok), "certified_correct": int(ok and supported),
        "unresolved": int(not claim.decided),
        "wrong": int(claim.decided and not ok),
        "unsupported": int(claim.decided and not supported),
        "wrong_agreement": int(claim.reason == "agreement" and not ok),
        "right_value_incomplete_citations": int(
            claim.reason == "agreement" and set(gold.values()) == {claim.value}
            and set(claim.evidence) < set(gold)),
        "conflict_as_agreement": int(conflict and claim.reason == "agreement"),
        "conflicts": int(conflict), "proved_conflicts": int(conflict and ok),
        "conflict_reads": cost * int(conflict),
        "budget": int(claim.reason == "budget"), "needs_review": int(claim.reason == "needs_review"),
        "reads": cost, "pages": receipt.pages, "worst": cost,
    }


def add(counts, row):
    worst = max(counts["worst"], row["worst"])
    counts.update(row)
    counts["worst"] = worst


def measure(methods, manifest, fetch, gold, orders):
    """Do not reuse a previous method's body reads, or charge only the decisive row."""
    for cap in BUDGETS:
        for page in PAGE_SIZES:
            for strategy, order in [("prefix", manifest.ids), *orders.items()]:
                if strategy == "prefix":
                    receipt = prefix(manifest, fetch, order, cap, page)
                else:
                    receipt = audit(manifest, fetch, limit=cap, order=order, page_size=page)
                row = stats(receipt, gold, len(manifest.ids))
                if strategy != "prefix":
                    if row["wrong"] or row["unsupported"] or cap is None and row["budget"]:
                        raise ValueError(f"Unexpected claim at {manifest.query}: {receipt.conclusion}")
                    if cap is None and page == 1 and receipt.conclusion.decided:
                        # Audit the certificate in a separate verification pass.
                        recheck(manifest, fetch, receipt.conclusion)
                budget_key = f"b{cap}" if cap is not None else "all"
                key = f"{strategy}/{budget_key}/p{page}"
                add(methods[key], row)


def policy_report(cases, indexed):
    metrics = defaultdict(Counter)
    cost = Counter()
    for k, row in enumerate(cases):
        # This revision and the question go to the store. The answer key does not.
        bank = PolicyIndex(row["documents"], f"policy-{k}", index_scope=indexed)
        manifest, fetch = bank.query(row["question"], row["as_of"])
        cost.update({"all_rows_ingested": bank.rows_ingested, "body_bytes_ingested": bank.bytes_ingested,
                     "texts_tagged": bank.texts_tagged, "headers_examined": bank.rows_ingested,
                     "candidate_ids": len(manifest.ids)})
        measure(metrics, manifest, fetch, row["applicable"], {"id": manifest.ids})
        # Every full-run decision, including unparsed evidence, should agree with
        # the existing reader. Passing this check alone is not a semantic test.
        record = audit(manifest, fetch)
        old = review_catalogue({"question": row["question"], "as_of": row["as_of"],
                                "budget": 0, "documents": row["documents"]})
        if (record.conclusion.reason != old.reason or
                (old.reason == "agreement" and
                 (record.conclusion.evidence != tuple(sorted(old.readings)) or
                  {record.conclusion.value} != set(old.readings.values())))):
            raise ValueError(f"Decision differs from full reader on {row['id']}")
    return {"index": cost, "methods": metrics}


def zone_questions(data):
    """The answer key is formed from source records, independently of SQLite."""
    for index, instant in enumerate(data["utc"]):
        grouped = defaultdict(dict)
        for key, _, row in data["records"]:
            abbr, offset = row[index]
            if abbr.isascii() and abbr.isalpha():
                grouped[abbr][key] = offset
        for abbr in sorted(grouped):
            yield instant, abbr, grouped[abbr]


def zone_orders(headers):
    return {"id": tuple(headers), "region": region_order(headers),
            "longitude": longitude_order(headers)}


def zone_report(data):
    store = ZoneIndex(data)
    covering = CoveringIndex(data)
    metrics = defaultdict(Counter)
    random_cost = {str(b): [Fraction(0), Fraction(0)] for b in BUDGETS}
    cost = Counter()
    pairs = []
    try:
        for instant, abbr, gold in zone_questions(data):
            manifest, headers, fetch = store.query(instant, abbr)
            if set(headers) != set(gold):
                raise ValueError("Candidate set disagrees with the source")
            direct, entries = covering.lookup(instant, abbr)
            if not correct(direct, gold):
                raise ValueError("Covering index disagrees with the source")
            cost.update({"covering_index_correct": 1, "covering_index_entries_examined": entries})
            orders = zone_orders(headers)
            cost.update({"questions": 1, "headers_returned": len(headers)})
            measure(metrics, manifest, fetch, gold, orders)
            for b in BUDGETS:
                reads, seen = chance(list(gold.values()), b)
                random_cost[str(b)][0] += reads
                random_cost[str(b)][1] += seen
            if expected(gold) == "conflict":
                n = len(headers)
                counts = Counter(gold.values())
                # Worst order puts the largest equal block first.
                worst = 1 + max(counts.values())
                pairs.append({"instant": instant, "abbr": abbr, "n": n, "worst": worst,
                              **{name: len(audit(manifest, fetch, order=keys).rows)
                                 for name, keys in orders.items()}})
    finally:
        store.close()
        covering.close()
    cost["all_rows_ingested"] = len(data["records"]) * len(data["utc"])
    cost["zones"] = len(data["records"])
    cost["instants"] = len(data["utc"])
    cost["excluded_non_alpha"] = cost["all_rows_ingested"] - cost["headers_returned"]
    cost["offsets_available_on_ingest"] = cost["all_rows_ingested"]
    cost["covering_index_extra_body_reads"] = 0
    cost["all_conflicts_lower_bound"] = 2 * len(pairs)
    cost["all_conflicts_worst_order"] = sum(r["worst"] for r in pairs)
    random = {("all" if b == "None" else b): {
        "reads": round(float(r), 4), "proved_conflicts": round(float(p), 4)}
        for b, (r, p) in random_cost.items()}
    return {"index": cost, "methods": metrics, "random_expectation": random, "conflict_rows": pairs}


def rebuild():
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES}
    policies = {
        name: {kind: policy_report(cases, kind == "scope_hints") for kind in SPEC["policy"]["filters"]}
        for name, cases in suites(TRANSFER).items()
    }
    return {"sources": hashes, "policy": policies, "zones": zone_report(json.loads((HERE / "zones.json").read_text()))}


def inspect(args):
    if args.policy:
        record = next((r for cases in suites(TRANSFER).values()
                       for r in cases if r["id"] == args.policy), None)
        if record is None:
            raise ValueError("Unknown catalogue ID")
        bank = PolicyIndex(record["documents"], args.policy, index_scope=not args.date_only)
        manifest, fetch = bank.query(record["question"], record["as_of"])
        orders = {"id": manifest.ids}
    else:
        source = ZoneIndex(json.loads((HERE / "zones.json").read_text()))
        manifest, headers, fetch = source.query(args.instant + "T12:00:00Z", args.zone)
        orders = zone_orders(headers)
    try:
        if args.order not in orders:
            raise ValueError("Geographic ordering only applies to timezones")
        receipt = audit(manifest, fetch, order=orders[args.order], limit=args.limit, page_size=args.page_size)
        result = {"candidates": len(manifest.ids), "fixed_prefix": asdict(prefix(
            manifest, fetch, manifest.ids, args.limit, args.page_size).conclusion),
                  "observations": [asdict(r) for r in receipt.rows], "pages": receipt.pages,
                  "conclusion": asdict(receipt.conclusion)}
        if receipt.conclusion.decided:
            result["rechecked"] = list(recheck(manifest, fetch, receipt.conclusion))
        print(json.dumps(result, indent=2))
    finally:
        if args.zone:
            source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("verify")
    build = cmds.add_parser("build")
    build.add_argument("--output", type=Path, required=True)
    case = cmds.add_parser("inspect")
    select = case.add_mutually_exclusive_group(required=True)
    select.add_argument("--policy")
    select.add_argument("--zone")
    case.add_argument("--instant", default="2025-01-15")
    case.add_argument("--order", choices=("id", "region", "longitude"), default="id")
    case.add_argument("--limit", type=int)
    case.add_argument("--date-only", action="store_true")
    case.add_argument("--page-size", type=int, default=1)
    args = parser.parse_args()
    if args.command == "inspect":
        try:
            inspect(args)
        except ValueError as exc:
            parser.error(str(exc))
        return
    report = rebuild()
    if args.command == "build":
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    elif canonical(report) != canonical(json.loads((HERE / "summary.json").read_text())):
        parser.error("Code, data or recomputed counts differ from summary.json")
    for name, subset in [*report["policy"].items(), ("zones", {"zone_index": report["zones"]})]:
        for index, results in subset.items():
            for method in ("prefix/b4/p1", "id/b4/p1", "id/all/p1", "region/all/p1", "longitude/all/p1"):
                if method in results["methods"]:
                    m = results["methods"][method]
                    print(f'{name:8} {index:17} {method:18} {m["n"]} queries, {m["reads"]} reads, '
                          f'{m["correct"]} right, {m["wrong"]} wrong, {m["unresolved"]} unresolved')


if __name__ == "__main__":
    main()
