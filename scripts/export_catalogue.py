"""Export the same cases and grades checked by scripts/catalogue.py verify."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from catalogue import PUBLIC, verify
from catalogue_cases import snapshot
from catalogue_depth import sweep
from evidence_gate.catalogue import review_catalogue
from evidence_gate.catalogue_probe import METHODS, VIEWS
from evidence_gate.data import canonical


def payload(folder):
    data, results, summaries, prompts = verify(folder)
    docs, raw, contexts = {}, {}, {}
    suites = {}
    for name, cases in data.items():
        rows = []
        for case in cases:
            key = case["id"]
            marked = results[name][key]
            row = {field: case[field] for field in ("id", "question", "as_of", "applicable")}
            row["documents"] = [docs.setdefault(canonical(d), len(docs)) for d in case["documents"]]
            review = review_catalogue(snapshot(case))
            row["status"] = review.status
            row["reason"] = review.reason
            row["methods"] = {}
            for method in METHODS:
                outcome = marked[method]
                view = outcome["key"]
                if method in VIEWS:
                    public = json.loads(prompts[view][-1]["content"])
                    order = [d["id"] for d in public["documents"]]
                    assert sorted(order) == outcome["visible"]
                elif method == "legacy_rule":
                    order = row["methods"]["legacy"]["visible"]
                elif method == "full_rule":
                    order = [d["id"] for d in case["documents"]]
                else:
                    order = outcome["visible"]
                row["methods"][method] = {
                    "visible": order,
                    "raw": raw.setdefault(outcome["raw"], len(raw)),
                    "key": contexts.setdefault(view, len(contexts)),
                    "local": outcome["metrics"]["local_ok"],
                    "global": outcome["metrics"]["global_ok"],
                    "veto": outcome["veto"],
                }
            rows.append(row)
        suites[name] = {"rows": rows, "totals": summaries[name]}
    depth = []
    for row in sweep():
        choices = {
            key: [entry["added"], raw.setdefault(canonical(entry["decision"]), len(raw))]
            for key, entry in row["decisions"].items()
        }
        depth.append({"correct": row["correct"], "over": row["over_answers"],
                      "gained": len(row["gained"]), "lost": len(row["lost"]), "cases": choices})
    return {"suites": suites, "documents": [json.loads(d) for d in docs], "raw": list(raw),
            "depth": depth}


def export(folder, output):
    data = canonical(payload(folder)).replace("<", "\\u003c")
    template = Path(__file__).with_name("catalogue_view.html").read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(template.replace("__CATALOGUE__", data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=PUBLIC)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    export(args.folder, args.output)
