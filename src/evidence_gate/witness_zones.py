"""A structured transfer task, not a timezone conversion service.

Build an in-memory SQLite catalogue with separate header and body tables.
Storing tiny offsets directly in the index is the obvious full-information
baseline. Separating them here tests a restricted evidence interface only.
"""
from __future__ import annotations

from collections import defaultdict
import sqlite3

from .data import canonical
from .witness import Conclusion, Manifest, Page, Reading


def region_order(keys):
    """Round-robin geographic namespaces without accessing offsets."""
    groups = defaultdict(list)
    for k in sorted(keys):
        groups[k.partition("/")[0]].append(k)
    return tuple(rows[i] for i in range(max(map(len, groups.values()), default=0))
                 for rows in groups.values() if i < len(rows))


def longitude_order(positions: dict[str, int]) -> tuple[str, ...]:
    """Farthest-first by circular longitude, starting at the most distant pair."""
    def distance(a, b):
        d = abs(positions[a] - positions[b])
        return min(d, 360 * 3600 - d)

    if any(type(v) is not int or abs(v) > 180 * 3600 for v in positions.values()):
        raise ValueError("Expected valid longitudes in arcseconds")
    keys = sorted(positions)
    if len(keys) < 2:
        return tuple(keys)
    first, second = max(((a, b) for i, a in enumerate(keys) for b in keys[i+1:]),
                        key=lambda pair: distance(*pair))
    out = [first, second]
    distances = {k: min(distance(k, first), distance(k, second)) for k in keys if k not in out}
    while distances:
        chosen = max(distances, key=distances.get)
        out.append(chosen)
        del distances[chosen]
        for k in distances:
            distances[k] = min(distances[k], distance(k, chosen))
    return tuple(out)


class ZoneIndex:
    """One fixed, local revision with a traceable split between metadata and offsets."""

    def __init__(self, data: dict):
        self._times = frozenset(data["utc"])
        if not self._times or not data["records"] or len(self._times) != len(data["utc"]):
            raise ValueError("The snapshot needs unique instants and a nonempty zone table")
        self._con = sqlite3.connect(":memory:")
        self._version = data["iana"]
        self._con.executescript("""
            CREATE TABLE headers(t TEXT, abbr TEXT, key TEXT, longitude INTEGER,
                                 PRIMARY KEY(t, key));
            CREATE INDEX candidate_lookup ON headers(t, abbr, key, longitude);
            CREATE TABLE offsets(t TEXT, key TEXT, seconds INTEGER, PRIMARY KEY(t, key));
        """)
        for key, longitude, observations in data["records"]:
            for instant, (abbr, offset) in zip(data["utc"], observations, strict=True):
                self._con.execute("INSERT INTO headers VALUES(?,?,?,?)", (instant, abbr, key, longitude))
                self._con.execute("INSERT INTO offsets VALUES(?,?,?)", (instant, key, offset))
        self._con.commit()
        self._con.execute("PRAGMA query_only=ON")

    def close(self):
        self._con.close()

    def query(self, instant: str, abbreviation: str):
        if instant not in self._times:
            raise ValueError("No snapshot at this UTC instant")
        if not isinstance(abbreviation, str) or not abbreviation.isascii() or not abbreviation.isalpha():
            raise ValueError("Use an ASCII alphabetic abbreviation")
        headers = dict(self._con.execute(
            "SELECT key, longitude FROM headers WHERE t=? AND abbr=? ORDER BY key",
            (instant, abbreviation)))
        query = canonical([instant, abbreviation])
        manifest = Manifest(query, self._version, tuple(headers), len(headers))

        def fetch(ids: tuple[str, ...]) -> Page:
            placeholders = ",".join("?" for _ in ids)
            matched = self._con.execute(
                f"SELECT key, seconds FROM offsets WHERE t=? AND key IN ({placeholders})",
                (instant, *ids))
            return Page(query, self._version, tuple(Reading(k, "match", seconds) for k, seconds in matched))

        return manifest, headers, fetch


class CoveringIndex:
    """Separate full-information baseline: store offset and key together at ingestion.

    This has no per-ID body requests, but *does* read every matching index
    entry. It is simpler and preferable for small, cheap, structured values.
    """

    def __init__(self, data: dict):
        self._con = sqlite3.connect(":memory:")
        self._con.execute("CREATE TABLE materialized(t TEXT, abbr TEXT, key TEXT, seconds INTEGER,"
                          " PRIMARY KEY(t, abbr, key)) WITHOUT ROWID")
        self._times = frozenset(data["utc"])
        for key, _, observations in data["records"]:
            self._con.executemany("INSERT INTO materialized VALUES(?,?,?,?)",
                                  ((t, a, key, v) for t, (a, v) in zip(data["utc"], observations, strict=True)))
        self._con.commit()
        self._con.execute("PRAGMA query_only=ON")

    def close(self):
        self._con.close()

    def lookup(self, instant: str, abbr: str):
        if instant not in self._times or not isinstance(abbr, str) or not abbr.isascii() or not abbr.isalpha():
            raise ValueError("Expected a known instant and an ASCII alphabetic abbreviation")
        rows = self._con.execute("SELECT key, seconds FROM materialized WHERE t=? AND abbr=? ORDER BY key",
                                 (instant, abbr)).fetchall()
        if not rows:
            return Conclusion("missing"), 0
        first, offset = rows[0]
        for other, value in rows[1:]:
            if value != offset:
                return Conclusion("conflict", evidence=(first, other)), len(rows)
        return Conclusion("agreement", offset, tuple(k for k, _ in rows)), len(rows)
