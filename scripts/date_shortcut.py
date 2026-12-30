"""Find a wrong date predicate that V3.1 train/dev cannot distinguish."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from evidence_gate.calendar_probe import generate
from evidence_gate.data import read_jsonl
from evidence_gate.evaluation import contract_rule
from evidence_gate.temporal import temporal_view


ROOT = Path(__file__).resolve().parents[1]


def shortcut(document, day):
    """Deliberately wrong. Reject the whole start month and only the exact expiry day."""
    return document["valid_from"][:7] < day[:7] and document.get("valid_until") != day


def audit(rows):
    errors = Counter()
    mismatches = total = 0
    example = {}
    for row in rows:
        obs = row["observation"]
        current = {d["id"] for d in temporal_view(obs, "filter")["documents"]}
        kept = [d for d in obs["documents"] if shortcut(d, obs["as_of"])]
        mismatches += len(current ^ {d["id"] for d in kept})
        total += len(obs["documents"])
        # Avoid running a second, correct interval test on the retained documents.
        # Leave the question, text, source, budget and IDs untouched.
        proposed = contract_rule({
            **obs,
            "documents": [{**d, "valid_from": obs["as_of"], "valid_until": None} for d in kept],
        })
        if contract_rule(obs) != row["target"]:
            raise ValueError(f"Reference rule no longer agrees on {row['id']}")
        if proposed != row["target"]:
            kind = row.get("interval", row["variant"])
            errors[kind] += 1
            example.setdefault(kind, row["id"])
    return {"n": len(rows), "correct": len(rows) - sum(errors.values()),
            "documents": total, "date_mismatches": mismatches,
            "errors": dict(errors), "examples": example}


def main():
    for split in ("train", "dev", "calendar"):
        rows = generate() if split == "calendar" else read_jsonl(ROOT / "data/v31" / f"{split}.jsonl")
        result = audit(rows)
        print(f"{split}: {result['correct']}/{result['n']} correct, "
              f"{result['date_mismatches']}/{result['documents']} validity disagreements.")
        for kind, n in sorted(result["errors"].items()):
            print(f"  {kind}: {n} errors, e.g. {result['examples'][kind]}")


if __name__ == "__main__":
    main()
