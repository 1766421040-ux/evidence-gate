"""Post-hoc cutoff sweep on the 162 constructed snapshots, with no model calls."""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import combinations
import re

from catalogue_cases import designed, snapshot
from evidence_gate.agent import retrieve
from evidence_gate.catalogue_probe import target
from evidence_gate.evaluation import contract_rule


def sweep():
    cases = designed()
    previous = set()
    for k in range(1, 17):
        correct = set()
        over_answers = conflicts = 0
        decisions = {}
        for case in cases:
            q = snapshot(case)
            docs = retrieve(q["question"], q["documents"], limit=k)
            ids = [d["id"] for d in docs]
            expected = case["applicable"]
            seen = {key: days for key, days in expected.items() if key in ids}
            result = contract_rule({**q, "documents": docs})
            if result != target(seen):
                raise ValueError(f"Rule and visible key disagree: {case['id']}, k={k}")
            if result == target(expected):
                correct.add(case["id"])
            elif result["action"] == "answer" and target(expected)["action"] == "abstain":
                over_answers += 1
            conflicts += len(set(seen.values())) > 1
            decisions[case["id"]] = {"added": ids[-1], "decision": result}
        yield {
            "k": k, "correct": len(correct), "over_answers": over_answers,
            "conflicts_seen": conflicts, "decisions": decisions,
            "gained": sorted(correct - previous) if k > 1 else [],
            "lost": sorted(previous - correct),
        }
        previous = correct


def tie_audit():
    """Exact expectation if the ties at rank four were broken uniformly at random."""
    pass_sum = over_sum = Fraction(0)
    mixed = always = never = subsets = 0
    words = lambda s: set(re.findall("[a-z0-9]+", s.lower()))
    for case in designed():
        q = snapshot(case)
        terms = words(q["question"])
        ranked = retrieve(q["question"], q["documents"], limit=len(q["documents"]))
        scores = [len(terms & words(d["text"])) for d in ranked]
        above = [d for d, s in zip(ranked, scores) if s > scores[3]]
        tied = [d for d, s in zip(ranked, scores) if s == scores[3]]
        target_all = target(case["applicable"])
        wins = errors = count = 0
        for fill in combinations(tied, 4 - len(above)):
            selection = [*above, *fill]
            output = contract_rule({**q, "documents": selection})
            wins += output == target_all
            errors += output["action"] == "answer" and target_all["action"] == "abstain"
            count += 1
        # Weight each query once. Queries have different numbers of possible top fours.
        pass_sum += Fraction(wins, count)
        over_sum += Fraction(errors, count)
        subsets += count
        always += wins == count
        never += wins == 0
        mixed += 0 < wins < count
    return {"expected_correct": pass_sum, "expected_over": over_sum, "subsets": subsets,
            "always": always, "never": never, "mixed": mixed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="Optional case ID, e.g. Alder-819/split")
    args = parser.parse_args()
    print(" k    correct    gained   lost   over-answer   conflicts seen")
    for item in sweep():
        note = ""
        if args.case:
            if args.case not in item["decisions"]:
                parser.error("unknown control case")
            step = item["decisions"][args.case]
            decision = step["decision"]
            note = f"   +{step['added']}    {decision['action']} {decision['value']}"
        print(f"{item['k']:2} {item['correct']:6}/162 {len(item['gained']):6} {len(item['lost']):6}"
              f" {item['over_answers']:8}/54  {item['conflicts_seen']:7}/36{note}")
    ties = tie_audit()
    print(f"Uniform tie-break at rank 4: {ties['subsets']} subsets across 162 cases, "
          f"{ties['always']} always correct, {ties['never']} never, {ties['mixed']} mixed.")
    print(f"Expected correct: {float(ties['expected_correct']):.2f}/162; "
          f"expected over-answers: {float(ties['expected_over']):.2f}/54.")


if __name__ == "__main__":
    main()
