"""Connect the existing policy reader to the versioned evidence interface.

Index work is explicit: the optional scope index parses all incoming texts
once. It stores named scopes only; it does not store readings or decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

from .catalogue import _PLAN, _PRODUCT, _QUESTION, _TOPICS, review_catalogue
from .data import canonical, decision
from .temporal import temporal_view
from .witness import Conclusion, Manifest, Page, Reading


@dataclass(frozen=True)
class Scope:
    products: frozenset[str]
    plans: frozenset[str]
    topics: frozenset[str]

    @classmethod
    def extract(cls, text: str) -> Scope:
        return cls(frozenset(_PRODUCT.findall(text)), frozenset(_PLAN.findall(text)),
                   frozenset(k for k, pattern in _TOPICS.items() if pattern.search(text)))

    def allows(self, fields: dict) -> bool:
        # Empty and multi-valued scopes stay in unless a known field excludes
        # this question. This matches the original reader's exclusion rule.
        return all(not names or fields[key] in names for key, names in
                   (("product", self.products), ("plan", self.plans), ("topic", self.topics)))


class PolicyIndex:
    """A private, immutable-by-contract copy of one public catalogue revision."""

    def __init__(self, documents: list[dict], revision: str, *, index_scope: bool):
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("Expected a stable catalogue revision")
        public = temporal_view({"question": "", "as_of": "2000-01-01",
                                "documents": documents, "budget": 0}, "raw")
        docs = public["documents"]
        if any(d["source"] not in ("official", "community") or not d["text"].strip() for d in docs):
            raise ValueError("Malformed policy")
        self._documents = {d["id"]: d for d in docs}
        self._revision = revision
        self._headers = {
            d["id"]: (d["source"], d["valid_from"], d["valid_until"],
                      Scope.extract(d["text"]) if index_scope else None)
            for d in docs
        }
        self.rows_ingested = len(docs)
        self.bytes_ingested = sum(len(d["text"].encode()) for d in docs)
        self.texts_tagged = len(docs) if index_scope else 0

    def query(self, question: str, as_of: str):
        """Return the candidate manifest and a lazy body reader. No target, case ID or amounts."""
        public = temporal_view({"question": question, "as_of": as_of,
                                "documents": [], "budget": 0}, "raw")
        parsed = _QUESTION.fullmatch(question)
        if not parsed or not parsed["plan"]:
            raise ValueError("Expected a complete supported question; clarify a missing plan first")
        fields = parsed.groupdict()
        keys = tuple(sorted(
            k for k, (source, start, end, scope) in self._headers.items()
            if source == "official" and start <= as_of and (end is None or as_of < end)
            and (scope is None or scope.allows(fields))
        ))
        query = canonical([question, as_of])
        manifest = Manifest(query, self._revision, keys, len(keys))

        def fetch(ids: tuple[str, ...]) -> Page:
            output = []
            for key in ids:
                review = review_catalogue({**public, "documents": [self._documents[key]]})
                if review.reason == "agreement":
                    output.append(Reading(key, "match", review.readings[key]))
                elif review.reason == "missing":
                    output.append(Reading(key, "irrelevant"))
                else:
                    output.append(Reading(key, "unknown"))
            return Page(query, self._revision, tuple(output))

        return manifest, fetch


def policy_action(result: Conclusion, *, search_budget: int) -> dict:
    """A pending decision is never counted as proof of a conflict or an empty set."""
    if type(search_budget) is not int or search_budget < 0:
        raise ValueError("Expected a nonnegative search budget")
    if result.reason == "agreement":
        return decision("answer", f"{result.value} days", result.evidence)
    return decision("search" if search_budget else "abstain")
