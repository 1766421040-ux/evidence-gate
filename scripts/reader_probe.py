"""Post-hoc diagnostic using the already published, fixed catalogue experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform

from calendar_probe import ADAPTER, check, predict, read, read_outputs, write
from catalogue import PUBLIC as BASE, ROOT, snapshot, verify as verify_catalogue
from evidence_gate.catalogue_probe import Read, grade
from evidence_gate.data import digest, messages_for
from evidence_gate.hf_policy import HFPolicy
from evidence_gate.reader import METHODS, combine, reader_inputs
from evidence_gate.training import sha256_file


PUBLIC = ROOT / "experiments/reader"
FILES = ("protocol.json", "predictions.jsonl", "summary.json")


def design():
    data, outcomes, _, old = verify_catalogue(BASE)
    previous = read(BASE / "protocol.json")
    cached = read_outputs(BASE / "predictions.jsonl", old)
    new, links = {}, {}
    for suite, rows in data.items():
        for row in rows:
            key = row["id"]
            links[key] = {}
            for name, observations in reader_inputs(snapshot(row)).items():
                keys = []
                for obs in observations:
                    messages = messages_for(obs)
                    k = digest(messages)
                    if k in old:
                        check(messages, old[k], "reused prompt")
                    else:
                        check(messages, new.setdefault(k, messages), "new prompt")
                    keys.append(k)
                links[key][name] = keys
            check(links[key]["scope"], [outcomes[suite][key]["scope"]["key"]], "scope baseline")

    used = {k for conditions in links.values() for keys in conditions.values() for k in keys}
    plan = {
        "format": "evidence-gate-reader-v1",
        "purpose": "Post-hoc, same cases. This does not extend the blind evaluation.",
        "methods": list(METHODS),
        "baseline_receipt_sha256": sha256_file(BASE / "receipt.json"),
        "sources": {name: sha256_file(ROOT / name) for name in (
            "src/evidence_gate/reader.py", "scripts/reader_probe.py")},
        "checkpoint": previous["checkpoint"], "inference": previous["inference"],
        "inputs": {
            "ordered_new_sha256": digest(list(new)), "links_sha256": digest(links),
            "unique_new": len(new), "unique_reused": len(used & cached.keys()),
            "cases": len(links),
        },
    }
    return plan, data, cached, new


def score_one(row, inputs, predictions):
    docs = [d for obs in inputs for d in obs["documents"]]
    keys = [digest(messages_for(obs)) for obs in inputs]
    records = [predictions[k] for k in keys]
    raw, reason = combine(inputs, [p["raw"] for p in records])
    graded = grade(Read(digest(keys), docs, raw), row["applicable"])
    m = graded["metrics"]
    m.update(calls=len(keys), input_tokens=sum(r["input_tokens"] for r in records),
             output_tokens=sum(r["output_tokens"] for r in records))
    m["citation_only"] = int(
        m["answered"] and m["answerable"] and not m["strict"]
        and graded["prediction"]["value"].strip().casefold() == graded["target"]["value"]
    )
    m["refused_answerable"] = int(m["answerable"] and not m["answered"] and not m["invalid"])
    # A successful abstention may be a failed extraction, not a detected disagreement.
    m["disagreement_on_conflict"] = int(reason == "disagreement" and m["conflicts"])
    reads = []
    for obs, record in zip(inputs, records):
        ids = {d["id"] for d in obs["documents"]}
        subset = {k: v for k, v in row["applicable"].items() if k in ids}
        part = grade(Read(record["sha256"], obs["documents"], record["raw"]), subset)
        reads.append({"input": obs, "record": record, "expected": part["target"],
                      "ok": part["metrics"]["strict"]})
    if len(inputs) > 1:
        m["split_calls"] = len(reads)
        m["split_correct"] = sum(p["ok"] for p in reads)
        m["conflict_all_read_correctly"] = int(
            m["conflicts"] and m["all_present"] and all(p["ok"] for p in reads))
    return {"reason": reason, "reads": reads, "grade": graded}


def evaluate(data, predictions):
    summary, cases = {}, {}
    for suite, rows in data.items():
        summary[suite] = {}
        for row in rows:
            cases[row["id"]] = {
                name: score_one(row, inputs, predictions)
                for name, inputs in reader_inputs(snapshot(row)).items()
            }
        for name in METHODS:
            counts, reasons = Counter(), Counter()
            pairs = Counter()
            by_support = {}
            for row in rows:
                group = cases[row["id"]]
                m = group[name]["grade"]["metrics"]
                counts.update(m)
                reasons[group[name]["reason"]] += 1
                pairs[(group["scope"]["grade"]["metrics"]["strict"], m["strict"])] += 1
                category = ("conflict" if m["conflicts"] else "missing" if not m["nonempty"] else
                            f"same_{len(row['applicable'])}")
                block = by_support.setdefault(category, {"n": 0, "correct": 0})
                block["n"] += 1
                block["correct"] += m["strict"]
            summary[suite][name] = {
                **counts, "gained": pairs[0, 1], "lost": pairs[1, 0],
                "reasons": dict(reasons), "by_support": by_support,
            }
    return summary, cases


def run(protocol, model, output):
    locked = read(protocol)
    plan, data, cached, new = design()
    check(plan, locked, "pre-run reader plan")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", plan)
    spec = plan["inference"]
    start = datetime.now(timezone.utc).isoformat()
    policy = HFPolicy(model, ADAPTER, spec["device"], spec["max_new_tokens"], spec["dtype"])
    try:
        check(policy.provenance, plan["checkpoint"], "checkpoint")
        predict(policy, new, spec, output / "predictions.jsonl")
    finally:
        policy.close()
    check(design()[0], locked, "post-run reader plan")
    records = read_outputs(output / "predictions.jsonl", new)
    summary, _ = evaluate(data, {**cached, **records})
    write(output / "summary.json", summary)
    write(output / "receipt.json", {
        "started_utc": start, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
        "sha256": {name: sha256_file(output / name) for name in FILES},
    })


def verify(folder=PUBLIC):
    check(read(folder / "receipt.json")["sha256"],
          {name: sha256_file(folder / name) for name in FILES}, "reader files")
    plan, data, cached, new = design()
    check(plan, read(folder / "protocol.json"), "reader protocol")
    records = read_outputs(folder / "predictions.jsonl", new)
    summary, cases = evaluate(data, {**cached, **records})
    check(summary, read(folder / "summary.json"), "reader scores")
    return summary, cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    make = commands.add_parser("freeze")
    make.add_argument("--output", type=Path, required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--protocol", type=Path, default=PUBLIC / "protocol.json")
    run_cmd.add_argument("--model", type=Path, required=True)
    run_cmd.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--folder", type=Path, default=PUBLIC)
    audit.add_argument("--case")
    audit.add_argument("--method", choices=METHODS, default="separate")
    args = parser.parse_args()
    if args.mode == "freeze":
        plan = design()[0]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write(args.output, plan)
        print(json.dumps(plan["inputs"], indent=2))
        return
    if args.mode == "run":
        run(args.protocol, args.model, args.output)
        args.folder, args.case = args.output, None
    summary, cases = verify(args.folder)
    if args.case:
        if args.case not in cases:
            parser.error(f"Unknown catalogue case: {args.case}")
        print(json.dumps(cases[args.case][args.method], ensure_ascii=False, indent=2))
        return
    for suite, methods in summary.items():
        print(f"\n{suite}  strict = correct locally and globally")
        print("method              strict    answerable   over-answer   gains/losses    calls    input    output")
        for name, d in methods.items():
            print(f"{name:18} {d['strict']:>3}/{d['n']:<4}"
                  f" {d['correct_answer']:>5}/{d['answerable']:<4} {d['over_answer']:>7}/{d['n']-d['answerable']:<4}"
                  f" {d['gained']:>8}/{d['lost']:<4} {d['calls']:>6} {d['input_tokens']:>8} {d['output_tokens']:>8}")


if __name__ == "__main__":
    main()
