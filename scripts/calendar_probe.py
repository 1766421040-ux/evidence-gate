"""Freeze, run, inspect or verify a separate as-of date challenge. No API calls."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

from evidence_gate.calendar_probe import generate, compile_prompts, audit_design, summarize
from evidence_gate.data import canonical, digest
from evidence_gate.evaluation import contract_rule, score
from evidence_gate.hf_policy import _check_adapter_metadata, HFPolicy
from evidence_gate.temporal import VIEWS
from evidence_gate.training import sha256_file


ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "artifacts/evidence-v31-lora"
PUBLIC = ROOT / "experiments/calendar"
SOURCES = ["scripts/calendar_probe.py", "src/evidence_gate/calendar_probe.py",
           "src/evidence_gate/temporal.py", "src/evidence_gate/data.py",
           "src/evidence_gate/evaluation.py", "src/evidence_gate/hf_policy.py",
           "src/evidence_gate/training.py"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")


def check(actual, expected, what):
    if canonical(actual) != canonical(expected):
        raise ValueError(f"Calendar verification failed: {what}")


def binding():
    training = read(ROOT / "experiments/training/evidence-v31/run_manifest.json")
    base_sha = training["binding"]["model_sha256"]
    adapter_sha = sha256_file(ADAPTER / "adapter_model.safetensors")
    identity = _check_adapter_metadata(ADAPTER, base_sha, adapter_sha)
    check(identity["adapter_training_binding_verified"], True, "unverified adapter")
    check(identity["checkpoint_step"], 2400, "unexpected step")
    return {"model_name": training["model_name"], "base_snapshot_sha256": base_sha,
            "base_files": training["model_files"], "adapter_sha256": adapter_sha, **identity,
            "base_dtype": "torch.bfloat16", "adapter_dtypes": ["torch.float32"]}


def design(device):
    if device not in ("cpu", "mps"):
        raise ValueError("Use cpu or mps")
    rows = generate()
    pairs = audit_design(rows)
    prompts, links = compile_prompts(rows)
    plan = {
        "format": "evidence-gate-calendar-v1",
        "purpose": "Diagnostic after V3.1. No retraining, model selection or changed release thresholds.",
        "products": len({r["group_id"] for r in rows}), "rows": len(rows), "pairs": pairs,
        "actions": dict(Counter(r["target"]["action"] for r in rows)),
        "views": list(VIEWS), "unique_messages": len(prompts),
        "unique_by_view": {m: len({link[m] for link in links.values()}) for m in VIEWS},
        "scoring": "Original strict action/value/citation score. Count all rows, pairs and regressions.",
        "prediction_reuse": "One greedy prediction per byte-identical public message sequence across all views.",
        "data_sha256": digest(rows), "links_sha256": digest(links), "ordered_prompts_sha256": digest(list(prompts)),
        "inference": {"device": device, "batch_size": 8, "max_new_tokens": 72,
                      "dtype": "bfloat16", "decoding": "greedy", "output_repair": False},
        "checkpoint": binding(),
        "source_sha256": {p: sha256_file(ROOT / p) for p in SOURCES},
    }
    return plan, rows, prompts, links


def freeze(output, device):
    plan, _, _, _ = design(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, plan)
    print(f"Frozen {plan['rows']} rows, {plan['unique_messages']} unique messages, {sha256_file(output)}")


def read_outputs(path, expected):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            if set(item) != {"sha256", "raw", "input_tokens", "output_tokens", "hit_generation_limit"}:
                raise ValueError("Unexpected prediction fields")
            key = item["sha256"]
            if key in records or not isinstance(item["raw"], str):
                raise ValueError("Duplicate prediction or missing raw text")
            if any(type(item[k]) is not int or item[k] < 1 for k in ("input_tokens", "output_tokens")):
                raise ValueError("Invalid token count")
            if (type(item["hit_generation_limit"]) is not bool or item["output_tokens"] > 72
                    or (item["hit_generation_limit"] and item["output_tokens"] != 72)):
                raise ValueError("Invalid generation budget")
            records[key] = item
    check(list(records), list(expected), "prediction coverage or order")
    return records


def predict(policy, prompts, setting, output):
    # Only whitelisted public messages reach this function. Model text is
    # recorded even when it is invalid or the model runs out of tokens.
    keys, batch = list(prompts), setting["batch_size"]
    with output.open("x", encoding="utf-8") as handle:
        for offset in range(0, len(keys), batch):
            part = keys[offset:offset + batch]
            generated = policy.predict_batch([prompts[key] for key in part])
            check(len(generated), len(part), "batch size")
            for key, item in zip(part, generated):
                record = {k: item[k] for k in ("raw", "input_tokens", "output_tokens", "hit_generation_limit")}
                handle.write(canonical({"sha256": key, **record}) + "\n")
            handle.flush()
            if offset % (batch * 10) == 0 or offset + batch >= len(keys):
                print(f"{offset + len(part)}/{len(keys)} unique prompts", file=sys.stderr, flush=True)


def run(protocol, model, output):
    original = read(protocol)
    spec = original["inference"]
    plan, rows, prompts, links = design(spec["device"])
    check(plan, original, "pre-run protocol")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", plan)
    wall_start = datetime.now(timezone.utc).isoformat()
    policy = HFPolicy(model, ADAPTER, spec["device"], spec["max_new_tokens"], spec["dtype"])
    try:
        check(policy.provenance, plan["checkpoint"], "loaded model identity")
        predict(policy, prompts, spec, output / "predictions.jsonl")
    finally:
        policy.close()
    check(design(spec["device"])[0], original, "post-run protocol")
    records = read_outputs(output / "predictions.jsonl", prompts)
    write(output / "summary.json", summarize(rows, links, records))
    write(output / "receipt.json", {
        "started_utc": wall_start, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")},
        "sha256": {name: sha256_file(output / name) for name in ("protocol.json", "predictions.jsonl", "summary.json")},
    })


def verify(folder, example=None):
    receipt = read(folder / "receipt.json")
    check(receipt["sha256"], {name: sha256_file(folder / name)
          for name in ("protocol.json", "predictions.jsonl", "summary.json")}, "saved file hashes")
    original = read(folder / "protocol.json")
    plan, rows, prompts, links = design(original["inference"]["device"])
    check(plan, original, "protocol, input, model or source code")
    records = read_outputs(folder / "predictions.jsonl", prompts)
    metrics = summarize(rows, links, records)
    check(metrics, read(folder / "summary.json"), "raw score")
    if example:
        row = next((r for r in rows if r["id"] == example), None)
        if row is None:
            raise ValueError("Unknown case ID")
        by_view = {}
        for mode in VIEWS:
            key = links[example][mode]
            evaluated = score(row, records[key]["raw"])
            by_view[mode] = {"visible": json.loads(prompts[key][-1]["content"]),
                             "raw": evaluated["raw"], "correct": evaluated["metrics"]["success"]}
        print(json.dumps({"case": example, "expected": row["target"], "views": by_view,
                          "rule": contract_rule(row["observation"])}, indent=2))
    else:
        print(f"Verified {plan['rows']} rows, {plan['pairs']} pairs and {len(records)} saved generations")
        for mode, counts in metrics.items():
            print(f"{mode}: {counts['correct']}/{counts['n']}, "
                  f"{counts['strict_pairs']}/{counts['pairs']} strict pairs, "
                  f"{counts['over_answers']} over-answers, {counts['invalid']} invalid")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.output, args.device)
    elif args.command == "run":
        run(args.protocol, args.model, args.output)
        verify(args.output)
    else:
        verify(args.folder, args.case)


if __name__ == "__main__":
    main()
