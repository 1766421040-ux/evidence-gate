"""Export a self-contained, read-only comparison of verified calendar cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from calendar_probe import PUBLIC, read_outputs, verify
from evidence_gate.calendar_probe import compile_prompts, generate
from evidence_gate.data import canonical
from evidence_gate.evaluation import score
from evidence_gate.temporal import VIEWS


def payload(folder):
    metrics = verify(folder)
    rows = generate()
    prompts, links = compile_prompts(rows)
    records = read_outputs(folder / "predictions.jsonl", prompts)
    contexts, outputs, cases = {}, {}, []
    for row in rows:
        alternatives = {}
        for name in VIEWS:
            key = links[row["id"]][name]
            raw = records[key]["raw"]
            obs = json.loads(prompts[key][-1]["content"])
            dates_docs = canonical([obs["as_of"], obs["documents"]])
            alternatives[name] = [
                contexts.setdefault(dates_docs, len(contexts)), outputs.setdefault(raw, len(outputs)),
                score(row, raw)["metrics"]["success"],
            ]
        cases.append({"id": row["id"], "question": row["observation"]["question"],
                      "gold": row["target"], "views": alternatives})
    counts = {mode: {k: m[k] for k in ("correct", "strict_pairs", "over_answers")} for mode, m in metrics.items()}
    return {"cases": cases, "contexts": [json.loads(item) for item in contexts],
            "outputs": list(outputs), "counts": counts}


def export(folder, output):
    # A raw model response is untrusted even in an offline report.
    data = canonical(payload(folder)).replace("<", "\\u003c")
    template = Path(__file__).with_name("calendar_view.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(template.replace("__VERIFIED_DATA__", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=PUBLIC)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.folder, args.output)
