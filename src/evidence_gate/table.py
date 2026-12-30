"""Grade the location of a table citation separately from its value.

Coordinates are semantic IDs, never offsets. The caller resolves an emitted
pointer in the *displayed* table and binds it to the original document revision.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Cell:
    source: str
    report: str
    plan: str


@dataclass(frozen=True)
class Table:
    source: str
    reports: tuple[str, ...]
    plans: tuple[str, ...]
    values: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        def label(s):
            return isinstance(s, str) and s and s == s.strip()

        if not label(self.source):
            raise ValueError("missing document revision")
        for axis in (self.reports, self.plans):
            if not axis or not all(map(label, axis)) or len(set(axis)) != len(axis):
                raise ValueError("empty or ambiguous axis")
        if len(self.values) != len(self.reports) or any(
            len(row) != len(self.plans) or not all(map(label, row)) for row in self.values
        ):
            raise ValueError("missing or invalid cells")

    @classmethod
    def from_facts(cls, facts: dict) -> Table:
        rows = facts["rows"]
        return cls(
            facts["source"]["sha256"],
            tuple(row["id"] for row in rows),
            tuple(facts["columns"]),
            tuple(tuple(row["values"]) for row in rows),
        )

    def value(self, cell: Cell) -> str:
        if cell.source != self.source:
            raise ValueError("different document revision")
        return self.values[self.reports.index(cell.report)][self.plans.index(cell.plan)]

    def coordinates(self, order: tuple[str, ...]) -> tuple[Cell, ...]:
        if len(order) != len(self.plans) or set(order) != set(self.plans):
            raise ValueError("expected a permutation of all columns")
        return tuple(Cell(self.source, r, p) for r, p in product(self.reports, order))

    def grade(self, target: Cell, cited: Cell, answer: str) -> dict[str, bool]:
        """Caller errors on stale or absent cells fail closed, even at equal values."""
        expected = self.value(target)
        observed = self.value(cited)
        return {
            "answer": answer == expected,
            "faithful": answer == observed,
            "report": target.report == cited.report,
            "plan": target.plan == cited.plan,
            "location": target == cited,
            "strict": target == cited and answer == expected,
        }
