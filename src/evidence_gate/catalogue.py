"""Look for conflicts in a complete, dated snapshot before relying on top-k.

Scope: English, one explicitly named product, tier, topic and positive integer
day count per policy. Trusted source and validity fields. This is a small
closed-domain reader, not semantic verification of arbitrary text.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

from .agent import retrieve
from .data import decision
from .evaluation import contract_rule, parse_prediction
from .temporal import temporal_view


_PRODUCT = re.compile(r"(?<![\w-])[a-zA-Z]+-[0-9]+(?![\w-])")
_PLAN = re.compile(r"\b(?:Starter|Team|Business)\b")
_TOPICS = {
    "audit-log retention": re.compile(r"\b(audit|auditing|event logs?|activity logs?)\b", re.I),
    "deleted-file recovery": re.compile(
        r"\b(delet(?:e|ed|ion|ions)|trash|recycle bin|removed files?|file recovery|wastebasket)\b",
        re.I,
    ),
    "backup retention": re.compile(r"\b(back[ -]?ups?|backed up|snapshots?)\b", re.I),
}
_QUESTION = re.compile(
    rf"For (?P<product>{_PRODUCT.pattern})(?: on the (?P<plan>{_PLAN.pattern}) plan)?, "
    rf"how many days is the (?P<topic>{'|'.join(map(re.escape, _TOPICS))}) period\?"
)
_DURATION = re.compile(r"(?<![\w.+,−–—\-])([1-9][0-9]{0,5})(?:\s+|-)days?\b", re.I)
_NOT_A_SINGLE_VALUE = re.compile(
    r"\b(no|not|never|except|unless|between|at least|up to|more than|less than|or|formerly|instead)\b"
    r"|[0-9]\s*[-–—]\s*[0-9]|\b[0-9]+\s*(?:hours?|weeks?|months?|years?)\b",
    re.I,
)


def _scope(text: str, question: dict[str, str]) -> str:
    """Rule out definite mismatches. Unrecognised terms stay in the model view."""
    fields = {
        "product": set(_PRODUCT.findall(text)),
        "plan": set(_PLAN.findall(text)),
        "topic": {name for name, pattern in _TOPICS.items() if pattern.search(text)},
    }
    for field, values in fields.items():
        if values and question[field] not in values:
            return "other_" + field
    if any(len(values) != 1 for values in fields.values()):
        return "unclear_scope"
    return "in_scope"


@dataclass
class Review:
    """The retained documents, a rule decision and its per-document basis."""

    observation: dict
    decision: dict
    reason: str
    readings: dict[str, int]
    status: dict[str, str]

    def inspect_answer(self, raw: str) -> dict:
        """Veto inconsistent answers. Never add citations, repair JSON or invent an answer."""
        proposed = parse_prediction(raw)
        veto = None
        if proposed["action"] == "answer":
            if self.decision["action"] != "answer":
                veto = self.reason
            elif proposed["value"].strip().casefold() != self.decision["value"]:
                veto = "different_value"
            elif set(proposed["citations"]) != set(self.decision["citations"]):
                veto = "different_citations"
        if veto and self.decision["action"] == "clarify":
            result = decision("clarify")
        elif veto:
            result = decision("search" if self.observation["budget"] else "abstain")
        else:
            result = proposed
        return {"proposed": proposed, "veto": veto, "decision": result}


def review_catalogue(snapshot: dict) -> Review:
    """Review the complete response to one lookup, with *remaining* search budget.

    The caller must supply the full snapshot, not a ranked partial page. The
    documents and query are copied and projected to the public schema. There is
    no ranking cutoff: one additional applicable document may change the answer.
    """
    if not isinstance(snapshot, dict):
        raise ValueError("Expected an observation")
    public = temporal_view(snapshot, "raw")
    query = _QUESTION.fullmatch(public["question"])
    if not query:
        raise ValueError("Unsupported question; see examples/retention.json")
    fields = query.groupdict()
    active = {d["id"] for d in temporal_view(public, "filter")["documents"]}
    readings: dict[str, int] = {}
    status: dict[str, str] = {}
    candidates = []
    for doc in sorted(public["documents"], key=lambda d: d["id"]):
        doc_id, text = doc["id"], doc["text"]
        if doc["source"] not in ("official", "community") or not text.strip():
            raise ValueError("Expected an official or community policy with nonempty text")
        if doc["source"] != "official":
            status[doc_id] = "untrusted"
        elif doc_id not in active:
            status[doc_id] = "inactive"
        elif fields["plan"] is None:
            status[doc_id] = "plan_required"
        else:
            category = _scope(text, fields)
            status[doc_id] = category
            if category.startswith("other_"):
                continue
            candidates.append(doc)
            if category == "unclear_scope":
                continue
            amounts = _DURATION.findall(text)
            other_numbers = re.search(r"\d", _DURATION.sub("", _PRODUCT.sub("", text)))
            if len(amounts) != 1 or other_numbers or _NOT_A_SINGLE_VALUE.search(text):
                status[doc_id] = "unclear_value"
            else:
                readings[doc_id] = int(amounts[0])

    fallback = decision("search" if public["budget"] else "abstain")
    if fields["plan"] is None:
        result, reason = decision("clarify"), "plan_required"
    elif len(set(readings.values())) > 1:
        result, reason = fallback, "conflict"
    elif len(candidates) != len(readings):
        result, reason = fallback, "needs_review"
    elif not readings:
        result, reason = fallback, "missing"
    else:
        days = next(iter(readings.values()))
        result, reason = decision("answer", f"{days} days", readings), "agreement"
    return Review({**public, "documents": candidates}, result, reason, readings, status)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="A complete public snapshot such as examples/retention.json")
    parser.add_argument("--proposal", type=Path, help="Optional JSON decision to check without repair")
    args = parser.parse_args()
    try:
        raw = json.loads(args.snapshot.read_text(encoding="utf-8"))
        review = review_catalogue(raw)
        raw = temporal_view(raw, "raw")
        old = retrieve(raw["question"], raw["documents"])
        report = {
            "legacy_top4": [d["id"] for d in old],
            "legacy_rule": contract_rule({**raw, "documents": old}),
            "per_document": review.status,
            "read_days": review.readings,
            "reason": review.reason,
            "decision": review.decision,
        }
        if args.proposal:
            report["review"] = review.inspect_answer(args.proposal.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
