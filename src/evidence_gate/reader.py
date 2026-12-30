"""A paired reading experiment on a complete catalogue after the last lookup.

Use the same evidence for every condition. Templating invokes the existing
rule parser. Decomposition delegates the final consistency check to code.
Neither operation is evidence of the unaided model's reasoning ability.
"""
from __future__ import annotations

import re

from .catalogue import _QUESTION, review_catalogue
from .data import TOPICS, canonical, decision
from .evaluation import parse_prediction
from .temporal import temporal_view


METHODS = ("scope", "template", "separate", "template_separate")
_SENTENCE = {topic: predicate for _, predicate, topic in TOPICS}


def reader_inputs(snapshot: dict) -> dict[str, list[dict]]:
    """Return public observations, in original ID order, for a 2x2 design.

    Unparsed documents stay visible verbatim. Singletons and empty snapshots
    take exactly one call in all conditions so splitting cannot help there.
    """
    review = review_catalogue(snapshot)
    original = temporal_view(review.observation, "filter_canonical")
    query = _QUESTION.fullmatch(original["question"])
    if original["budget"] or not query or not query["plan"]:
        raise ValueError("Expected an explicit plan and no remaining lookups")

    rendered = []
    for doc in original["documents"]:
        days = review.readings.get(doc["id"])
        if days is None:
            rendered.append(doc)
        else:
            text = (f"On {query['product']}'s {query['plan']} plan, "
                    f"{_SENTENCE[query['topic']]} {days} days.")
            rendered.append({**doc, "text": text})
    template = {**original, "documents": rendered}

    def split(obs):
        return [{**obs, "documents": [doc]} for doc in obs["documents"]] or [obs]

    return {
        "scope": [original], "template": [template],
        "separate": split(original), "template_separate": split(template),
    }


def combine(observations: list[dict], generations: list[str]) -> tuple[str, str]:
    """Return a raw decision and its origin, without filling in missing facts.

    For one call pass the output through, including mistakes. Multi-call
    results require one explicit answer per document. Never convert malformed
    JSON to a valid refusal or use a caller-supplied answer key.
    """
    if not observations or len(observations) != len(generations):
        raise ValueError("One generation required for every model input")
    if len(generations) == 1:
        return generations[0], "direct"
    ids, parsed = [], []
    context = {k: observations[0][k] for k in ("question", "as_of", "budget")}
    for obs, raw in zip(observations, generations):
        if (len(obs["documents"]) != 1 or any(obs[k] != v for k, v in context.items())
                or obs["budget"] != 0):
            raise ValueError("Expected one document for the same completed lookup")
        ids.append(obs["documents"][0]["id"])
        try:
            parsed.append(parse_prediction(raw))
        except ValueError:
            return raw, "invalid"
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate document in a split read")
    refusal = canonical(decision("abstain"))
    if any(p["action"] != "answer" for p in parsed):
        return refusal, "incomplete"
    if any(p["citations"] != [doc_id] for p, doc_id in zip(parsed, ids)):
        return refusal, "unsupported_id"
    values = {p["value"].strip().casefold() for p in parsed}
    if any(not re.fullmatch(r"[1-9][0-9]* days", v) for v in values):
        return refusal, "unsupported_value"
    if len(values) != 1:
        return refusal, "disagreement"
    return canonical(decision("answer", values.pop(), ids)), "agreement"
