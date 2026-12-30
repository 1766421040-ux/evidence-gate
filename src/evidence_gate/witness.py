"""Budgeted agreement checks over one immutable, versioned candidate set.

The index supplies identifiers and an exact total (or None when unknown).
A fetch supplies readings only for the requested IDs, in any order. This
module never sees the complete body store or a gold label. Completeness is a
contract with the source, not something inferred from an empty page.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass(frozen=True)
class Manifest:
    query: str
    revision: str
    ids: tuple[str, ...]
    total: int | None

    def __post_init__(self):
        if (type(self.ids) is not tuple or any(not isinstance(k, str) or not k.strip()
                                              for k in (self.query, self.revision, *self.ids))
                or len(set(self.ids)) != len(self.ids)):
            raise ValueError("Expected a query, a revision and distinct nonempty identifiers")
        if self.total is not None and (type(self.total) is not int or self.total < len(self.ids)):
            raise ValueError("The exact count cannot be less than the number of candidates")

    @property
    def closed(self) -> bool:
        return self.total == len(self.ids)


@dataclass(frozen=True)
class Reading:
    key: str
    state: str  # match, irrelevant, unknown
    value: int | None = None

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("Missing identifier")
        if self.state == "match" and type(self.value) is int:
            return
        if self.state in ("irrelevant", "unknown") and self.value is None:
            return
        raise ValueError("A match requires exactly one integer value; all other rows require None")


@dataclass(frozen=True)
class Page:
    query: str
    revision: str
    rows: tuple[Reading, ...]


Fetch = Callable[[tuple[str, ...]], Page]


@dataclass(frozen=True)
class Conclusion:
    reason: str
    value: int | None = None
    # All matching IDs for an agreement, two counterexamples for a conflict.
    evidence: tuple[str, ...] = ()

    @property
    def decided(self):
        return self.reason in ("agreement", "conflict", "missing")


@dataclass(frozen=True)
class Receipt:
    manifest: Manifest
    rows: tuple[Reading, ...]
    conclusion: Conclusion
    pages: int


def _read(manifest: Manifest, fetch: Fetch, ids: tuple[str, ...]) -> tuple[Reading, ...]:
    page = fetch(ids)
    if not isinstance(page, Page) or (page.query, page.revision) != (manifest.query, manifest.revision):
        raise ValueError("Cross-query or stale page; restart from a single snapshot")
    if type(page.rows) is not tuple or not all(isinstance(r, Reading) for r in page.rows):
        raise ValueError("Invalid reading page")
    keyed = {r.key: r for r in page.rows}
    if len(keyed) != len(page.rows) or keyed.keys() != set(ids):
        raise ValueError("Missing, repeated or unsolicited evidence")
    return tuple(keyed[k] for k in ids)


def _finish(manifest: Manifest, rows: tuple[Reading, ...]) -> Conclusion:
    matches = [r for r in rows if r.state == "match"]
    if matches:
        first = matches[0]
        for other in matches[1:]:
            if first.value != other.value:
                return Conclusion("conflict", evidence=(first.key, other.key))
    if len(rows) < len(manifest.ids):
        return Conclusion("budget")
    if not manifest.closed:
        return Conclusion("open_index")
    if any(r.state == "unknown" for r in rows):
        return Conclusion("needs_review")
    if not matches:
        return Conclusion("missing")
    return Conclusion("agreement", matches[0].value, tuple(sorted(r.key for r in matches)))


def audit(manifest: Manifest, fetch: Fetch, *, limit: int | None = None,
          page_size: int = 1, order: Iterable[str] | None = None,
          eager: bool = False) -> Receipt:
    """Read at most limit bodies. A page is always charged in full.

    order must depend only on public metadata. eager=True disables early
    stopping so callers can measure a fixed-prefix or full-scan control.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("Expected a nonnegative document limit or None")
    if type(page_size) is not int or page_size < 1:
        raise ValueError("Expected a positive page size")
    keys = manifest.ids if order is None else tuple(order)
    if len(keys) != len(manifest.ids) or set(keys) != set(manifest.ids):
        raise ValueError("Order must be a permutation of the candidate IDs")
    rows = []
    values = set()
    pages = 0
    cap = len(keys) if limit is None else min(len(keys), limit)
    for start in range(0, cap, page_size):
        batch = _read(manifest, fetch, keys[start:min(start + page_size, cap)])
        pages += 1
        rows.extend(batch)
        values.update(r.value for r in batch if r.state == "match")
        if len(values) > 1 and not eager:
            break
    history = tuple(rows)
    return Receipt(manifest, history, _finish(manifest, history), pages)


def recheck(manifest: Manifest, fetch: Fetch, claim: Conclusion) -> tuple[str, ...]:
    """Verify a *conclusion* against the supplied source, independently of run order.

    This does not validate the claimed runtime, provenance of a remote server,
    or the semantics of the underlying reader. Missing and agreement require
    all candidates. Conflict requires just the two stated witnesses.
    """
    if not isinstance(claim, Conclusion) or not claim.decided:
        raise ValueError("Only definite conclusions can be rechecked")
    if claim.reason == "conflict":
        keys = claim.evidence
        if len(keys) != 2 or len(set(keys)) != 2 or not set(keys).issubset(manifest.ids):
            raise ValueError("Conflict needs two distinct candidate IDs")
    else:
        if not manifest.closed:
            raise ValueError("Cannot check a universal claim without a complete candidate set")
        keys = manifest.ids
    observed = _read(manifest, fetch, keys) if keys else ()
    matched = {r.key: r.value for r in observed if r.state == "match"}
    distinct = set(matched.values())
    if claim.reason == "conflict":
        good = len(distinct) == 2 and claim.value is None
    elif any(r.state == "unknown" for r in observed):
        good = False
    elif claim.reason == "agreement":
        good = (type(claim.value) is int and distinct == {claim.value}
                and claim.evidence == tuple(sorted(matched)))
    else:
        good = not matched and claim == Conclusion("missing")
    if not good:
        raise ValueError("Evidence does not support this conclusion")
    return keys
