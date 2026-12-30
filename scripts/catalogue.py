"""Freeze, run or audit post-search evidence decisions with a known full snapshot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform

from calendar_probe import ADAPTER, binding, check, predict, read, read_outputs, write
from catalogue_cases import VARIANTS, designed, snapshot, suites
from evidence_gate.catalogue import review_catalogue
from evidence_gate.catalogue_probe import METHODS, RULES, VIEWS, compile_prompts, evaluate, summarize
from evidence_gate.data import digest
from evidence_gate.hf_policy import HFPolicy
from evidence_gate.training import sha256_file

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "experiments/catalogue"
TRANSFER = PUBLIC / "transfer.json"
SOURCES = (
    "scripts/catalogue.py", "scripts/catalogue_cases.py", "scripts/calendar_probe.py",
    "src/evidence_gate/catalogue.py", "src/evidence_gate/catalogue_probe.py",
    "src/evidence_gate/data.py", "src/evidence_gate/evaluation.py", "src/evidence_gate/agent.py",
    "src/evidence_gate/temporal.py", "src/evidence_gate/hf_policy.py", "src/evidence_gate/training.py",
)


def method(device):
    if device not in ("cpu", "mps"):
        raise ValueError("Expected cpu or mps")
    return {
        "format": "evidence-gate-catalogue-v1",
        "task": "One decision after the last lookup. No remaining budget. All labels from a separate key.",
        "controls_sha256": digest(designed()),
        "transfer": "36 separately authored, synthetic English catalogues. No tuning on these outputs.",
        "primary": "All of action, days and citation set correct on both visible and complete evidence.",
        "methods": list(METHODS),
        "generation": "One free generation per distinct public message tuple, unmodified text and IDs.",
        "inference": {"device": device, "batch_size": 8, "max_new_tokens": 72,
                      "dtype": "bfloat16", "decoding": "greedy"},
        "checkpoint": binding(),
        "sources": {name: sha256_file(ROOT / name) for name in SOURCES},
    }


def design(device):
    plan = method(device)
    data = suites(TRANSFER)
    observations = [snapshot(c) for cases in data.values() for c in cases]
    prompts, links = compile_prompts(observations)
    plan["inputs"] = {
        "transfer_file": sha256_file(TRANSFER),
        "rows": {name: len(rows) for name, rows in data.items()},
        "questions_sha256": digest(observations),
        "ordered_prompt_sha256": digest(list(prompts)), "links_sha256": digest(links),
        "unique_prompts": len(prompts),
        "unique_by_view": {v: len({row[v] for row in links}) for v in VIEWS},
    }
    return plan, data, prompts


def freeze(output, device):
    plan, *_ = design(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, plan)
    print(json.dumps(plan["inputs"], indent=2))


def summarize_controls(results, methods):
    for method in METHODS:
        summary = methods[method]
        summary["strict_by_variant"] = {
            name: sum(row[method]["metrics"]["strict"] for key, row in results.items()
                      if key.endswith("/" + name)) for name in VARIANTS
        }
        summary["pairs"] = {}
        for left, right in (("same", "split"), ("five_same", "five_split")):
            groups = [key.split("/")[0] for key in results if key.endswith("/" + left)]
            pairs = [(results[f"{g}/{left}"][method], results[f"{g}/{right}"][method]) for g in groups]
            summary["pairs"][f"{left}/{right}"] = {
                "n": len(pairs),
                "both_correct": sum(a["metrics"]["strict"] and b["metrics"]["strict"] for a, b in pairs),
                "same_input": sum(a["key"] == b["key"] for a, b in pairs),
            }


def grade_all(data, predictions):
    summary, results = {}, {}
    for suite, cases in data.items():
        outcomes = evaluate([(row, snapshot(row)) for row in cases], predictions)
        methods = summarize(outcomes, predictions)
        if suite == "controls":
            summarize_controls(outcomes, methods)
        results[suite] = outcomes
        summary[suite] = methods
    return summary, results


def run(protocol, model, output):
    locked = read(protocol)
    spec = locked["inference"]
    plan, data, prompts = design(spec["device"])
    check(plan, locked, "pre-run plan")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", plan)
    start = datetime.now(timezone.utc).isoformat()
    policy = HFPolicy(model, ADAPTER, spec["device"], spec["max_new_tokens"], spec["dtype"])
    try:
        check(policy.provenance, plan["checkpoint"], "checkpoint")
        predict(policy, prompts, spec, output / "predictions.jsonl")
    finally:
        policy.close()
    check(design(spec["device"])[0], locked, "post-run plan")
    records = read_outputs(output / "predictions.jsonl", prompts)
    summary, _ = grade_all(data, records)
    write(output / "summary.json", summary)
    write(output / "receipt.json", {
        "started_utc": start, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
        "sha256": {name: sha256_file(output / name) for name in ("protocol.json", "predictions.jsonl", "summary.json")},
    })


def verify(folder):
    receipt = read(folder / "receipt.json")
    check(receipt["sha256"], {name: sha256_file(folder / name)
          for name in ("protocol.json", "predictions.jsonl", "summary.json")}, "files")
    locked = read(folder / "protocol.json")
    plan, data, prompts = design(locked["inference"]["device"])
    check(plan, locked, "protocol, sources, data or weights")
    records = read_outputs(folder / "predictions.jsonl", prompts)
    summary, results = grade_all(data, records)
    check(summary, read(folder / "summary.json"), "recomputed grades")
    return data, results, summary, prompts


def show(folder, case, method_name):
    data, results, summary, prompts = verify(folder)
    if case:
        for suite, rows in data.items():
            for row in rows:
                if row["id"] == case:
                    outcome = results[suite][case][method_name]
                    model = results[suite][case]["scope"] if method_name == "veto" else outcome
                    view = prompts.get(model["key"])
                    payload = {
                        "suite": suite, "full": row, "method": method_name,
                        "model_input": json.loads(view[-1]["content"]) if view and method_name not in RULES else None,
                        "scope_status": review_catalogue(snapshot(row)).status, "outcome": outcome,
                    }
                    print(json.dumps(payload, indent=2, ensure_ascii=False))
                    return
        raise ValueError(f"Unknown case ID: {case}")
    print(f"Verified {len(prompts)} saved generations")
    for suite, rows in data.items():
        print(f"\n{suite}: {len(rows)} snapshots")
        print("method          local  global  both   over-answer   correct answers  ceiling*")
        for name, d in summary[suite].items():
            print(f"{name:14} {d['local_ok']:>5} {d['global_ok']:>7} {d['strict']:>5}"
                  f" {d['over_answer']:>6}/{d['n']-d['answerable']:<6}"
                  f" {d['correct_answer']:>8}/{d['answerable']:<6} {d['global_ceiling']:>5}")
    print("* Global upper bound for a deterministic decision given identical input.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    make = commands.add_parser("freeze")
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--device", choices=("cpu", "mps"), default="mps")
    execute = commands.add_parser("run")
    execute.add_argument("--protocol", type=Path, default=PUBLIC / "protocol.json")
    execute.add_argument("--model", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--folder", type=Path, default=PUBLIC)
    audit.add_argument("--case")
    audit.add_argument("--method", choices=METHODS, default="scope")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.output, args.device)
    elif args.mode == "run":
        run(args.protocol, args.model, args.output)
        show(args.output, None, None)
    else:
        show(args.folder, args.case, args.method)


if __name__ == "__main__":
    main()
