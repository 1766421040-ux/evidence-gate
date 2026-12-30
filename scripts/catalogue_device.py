"""Compare three fixed, control-only CPU batches to the MPS catalogue run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from calendar_probe import ADAPTER, check, predict, read, read_outputs
from catalogue import PUBLIC, verify
from evidence_gate.catalogue_probe import VIEWS
from evidence_gate.hf_policy import HFPolicy
from evidence_gate.training import sha256_file


OFFSETS = (0, 248, 504)
SAMPLE = PUBLIC / "cpu-sample.jsonl"
SAMPLE_SHA256 = "8324c472f83656a67cc0da2f200da19f40bbb74f2cf2ef47ead7a7de974c6790"


def compare(model=None, output=None):
    _, results, _, prompts = verify(PUBLIC)
    plan = read(PUBLIC / "protocol.json")
    spec = plan["inference"]
    check((spec["device"], spec["batch_size"]), ("mps", 8), "reference runtime")
    mps = read_outputs(PUBLIC / "predictions.jsonl", prompts)
    owners = {}
    for case, group in results["controls"].items():
        for method in VIEWS:
            owners.setdefault(group[method]["key"], []).append((case, method))
    keys = [k for i in OFFSETS for k in list(prompts)[i:i + spec["batch_size"]]]
    if len(keys) != 24 or not all(k in owners for k in keys):
        raise ValueError("Expected 24 control-only inputs")
    sample = {k: prompts[k] for k in keys}
    if model is not None:
        if output is None:
            raise ValueError("Provide a new path for CPU outputs")
        output.parent.mkdir(exist_ok=True, parents=True)
        policy = HFPolicy(model, ADAPTER, "cpu", spec["max_new_tokens"], spec["dtype"])
        try:
            check(policy.provenance, plan["checkpoint"], "CPU model")
            predict(policy, sample, {**spec, "device": "cpu"}, output)
        finally:
            policy.close()
    else:
        check(sha256_file(SAMPLE), SAMPLE_SHA256, "stored CPU outputs")
    cpu = read_outputs(output or SAMPLE, sample)
    return {
        "inputs": len(keys), "exact_text": sum(mps[k]["raw"] == cpu[k]["raw"] for k in keys),
        "changed": [
            {"key": k, "case_and_method": owners[k], "cpu": cpu[k]["raw"], "mps": mps[k]["raw"]}
            for k in keys if mps[k]["raw"] != cpu[k]["raw"]
        ],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, help="Optional local checkpoint for a fresh CPU run")
    cli.add_argument("--output", type=Path, help="New .jsonl file for a fresh CPU run")
    args = cli.parse_args()
    if (args.model is None) != (args.output is None):
        cli.error("Supply --model and --output together")
    print(json.dumps(compare(args.model, args.output), indent=2))
