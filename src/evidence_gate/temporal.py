"""As-of evidence views for a *single point* validity query.

Only use these projections when the dates are trusted structured metadata.
The projected dates are model inputs, not dates to display to the customer.
"""
from __future__ import annotations

from datetime import date, timedelta


VIEWS = ("raw", "filter", "canonical", "filter_canonical")
_ANCHOR = date(2026, 6, 15)


def _day(value: str, field: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"Expected {field} in YYYY-MM-DD")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:  # Reject basic and ISO week formats on Python 3.11+.
        raise ValueError(f"Expected {field} in YYYY-MM-DD")
    return parsed


def temporal_view(observation: dict, mode: str) -> dict:
    """Project public fields without deciding relevance, authority or action.

    raw        Keep the supplied dates.
    filter     Keep just the documents active at as_of, with original dates.
    canonical  Preserve every document. Encode expired / active / future using
               representative half-open intervals around a fixed reference day.
    filter_canonical  Filter first, then use the representative active window.

    Missing/null valid_until means open-ended. All modes reject incomplete
    starts, impossible dates and empty intervals instead of guessing validity.
    """
    if mode not in VIEWS:
        raise ValueError(f"Unknown temporal view: {mode}")
    today = _day(observation.get("as_of"), "as_of")
    question, budget = observation.get("question"), observation.get("budget")
    if not isinstance(question, str) or type(budget) is not int or budget < 0:
        raise ValueError("Expected a question and nonnegative integer budget")
    if not isinstance(observation.get("documents"), list):
        raise ValueError("Expected a documents list")
    normalize = mode in ("canonical", "filter_canonical")
    result = {"as_of": (_ANCHOR if normalize else today).isoformat(),
              "question": question, "budget": budget, "documents": []}
    seen = set()
    for source in observation["documents"]:
        if not isinstance(source, dict) or any(
            not isinstance(source.get(k), str) for k in ("id", "text", "source")
        ):
            raise ValueError("Expected document ID, text and source strings")
        if not source["id"].strip() or source["id"] in seen:
            raise ValueError("Missing or duplicate document ID")
        seen.add(source["id"])
        start = _day(source.get("valid_from"), "valid_from")
        end = None if source.get("valid_until") is None else _day(source["valid_until"], "valid_until")
        if end is not None and end <= start:
            raise ValueError("Expected a nonempty validity interval")
        future = today < start
        expired = end is not None and today >= end
        if mode in ("filter", "filter_canonical") and (future or expired):
            continue
        if normalize:
            # V3.1 used +1 day for future, 0 for expiry and wider active
            # windows. This is a task-specific input adapter, not training.
            start = _ANCHOR + timedelta(days=1 if future else -60)
            end = _ANCHOR + timedelta(days=0 if expired else 60)
        result["documents"].append({
            **{k: source[k] for k in ("id", "text", "source")},
            "valid_from": start.isoformat(), "valid_until": end.isoformat() if end else None,
        })
    return result
