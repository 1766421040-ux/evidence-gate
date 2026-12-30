"""Rebuild the 18 typed retention facts from one local Markdown snapshot."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

URL = (
    "https://github.com/MicrosoftDocs/entra-docs/blob/f2abd6066048433ad1957290cb166bc71216f34c/"
    "docs/identity/monitoring-health/reference-reports-data-retention.md"
)
SHA256 = "06bf8cca1cb3cb02a4978b90d48c24e4342dba260e9715167cdcf01b1b74e696"
GRAPH_NOTE = "aeeefa9cf5dd1505fdd0b1cd20732c428a148a71b8ed64f2d1a667f7a633d087"
COLUMNS = ["Free", "P1", "P2"]
TABLES = {
    "Activity reports": {
        "Audit logs": "audit",
        "Sign-ins": "signin",
        "Microsoft Entra multifactor authentication usage": "mfa",
        "Microsoft Graph activity logs*": "graph",
    },
    "Security signals": {"Risky users": "risky_user", "Risky sign-ins": "risky_signin"},
}
VALUES = {
    "Seven days": "7d", "7 days": "7d", "30 days": "30d", "90 days": "90d",
    "NA": "unavailable", "No limit": "unlimited",
    "Must be integrated with storage or analytics tools": "external",
}


def cells(line: str) -> list[str]:
    if not (line.startswith("|") and line.endswith("|") and line.count("|") == 5):
        raise ValueError("expected exactly four columns")
    return [part.strip() for part in line[1:-1].split("|")]


def parse_table(section: str, expected: dict[str, str]) -> list[dict]:
    lines = section.strip().splitlines()
    table = [line for line in lines if line.startswith("|")]
    if len(table) != len(expected) + 2 or table != lines[:len(table)]:
        raise ValueError("unexpected table size or position")
    if cells(table[0]) != ["Report", *(f"Microsoft Entra ID {x}" for x in COLUMNS)]:
        raise ValueError("missing or reordered license")
    if not all(re.fullmatch(r":-{2,}", part) for part in cells(table[1])):
        raise ValueError("invalid header separator")
    rows = []
    for line, (label, key) in zip(table[2:], expected.items()):
        name, *values = cells(line)
        if name != label:
            raise ValueError(f"expected row {key}")
        if key == "graph":
            notes = [line for line in lines[len(table):] if line.startswith("*")]
            if len(notes) != 1 or sha256(notes[0].encode()).hexdigest() != GRAPH_NOTE:
                raise ValueError("missing or changed Graph retention footnote")
        try:
            rows.append({"id": key, "values": [VALUES[v] for v in values]})
        except KeyError as exc:
            raise ValueError(f"unknown retention value in {key}") from exc
    return rows


def extract(raw: bytes) -> dict:
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("source SHA-256 mismatch; use the pinned raw file")
    text = raw.decode("utf-8")
    rows = []
    for heading, expected in TABLES.items():
        parts = text.split(f"\n### {heading}\n")
        if len(parts) != 2:
            raise ValueError(f"expected one section named {heading}")
        section = parts[1].split("\n### ", 1)[0]
        rows.extend(parse_table(section, expected))
    return {"source": {"url": URL, "sha256": SHA256}, "columns": COLUMNS, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="original Markdown file, unchanged")
    parser.add_argument("--check", type=Path, help="compare with the exact exported JSON bytes")
    args = parser.parse_args()
    try:
        data = extract(args.snapshot.read_bytes())
        output = (json.dumps(data, indent=2) + "\n").encode()
        if args.check:
            if args.check.read_bytes() != output:
                raise ValueError("facts file differs from the extracted snapshot")
            print("OK: 2 tables, 6 reports, 18 cells")
        else:
            sys.stdout.buffer.write(output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
