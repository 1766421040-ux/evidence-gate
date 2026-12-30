"""Exercise the parser on invented tables; CI needs no upstream document."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("extract_retention", ROOT / "scripts/extract_retention.py")
retention = module_from_spec(spec)
spec.loader.exec_module(retention)
SAMPLE = """| Report | Microsoft Entra ID Free | Microsoft Entra ID P1 | Microsoft Entra ID P2 |
| :-- | :-- | :-- | :-- |
| Schedule | Seven days | 30 days | 90 days |
| Activity* | NA | No limit | 7 days |

*Fixture note"""
NAMES = {"Schedule": "schedule", "Activity*": "graph"}


def test_fixture(monkeypatch):
    monkeypatch.setattr(retention, "GRAPH_NOTE", sha256(b"*Fixture note").hexdigest())
    assert retention.parse_table(SAMPLE, NAMES) == [
        {"id": "schedule", "values": ["7d", "30d", "90d"]},
        {"id": "graph", "values": ["unavailable", "unlimited", "7d"]},
    ]


@pytest.mark.parametrize(("before", "after", "reason"), [
    ("P1", "P2", "license"),
    (":--", "---", "separator"),
    ("90 days", "90 | days", "four columns"),
    ("Schedule", "Activity*", "expected row"),
    ("7 days |\n", "7 days |\n| Extra |\n", "table size"),
    ("Seven days", "not known", "unknown retention"),
    ("*Fixture note", "", "footnote"),
    ("*Fixture note", "*Other note", "footnote"),
])
def test_reject_drift(before, after, reason, monkeypatch):
    monkeypatch.setattr(retention, "GRAPH_NOTE", sha256(b"*Fixture note").hexdigest())
    with pytest.raises(ValueError, match=reason):
        retention.parse_table(SAMPLE.replace(before, after), NAMES)


def test_fixture_cannot_substitute_for_pinned_bytes():
    with pytest.raises(ValueError, match="SHA-256"):
        retention.extract(SAMPLE.encode())


def test_saved_facts():
    data = json.loads((ROOT / "experiments/retention/facts.json").read_bytes())
    assert data["source"] == {"url": retention.URL, "sha256": retention.SHA256}
    assert data["columns"] == ["Free", "P1", "P2"]
    assert [(row["id"], row["values"]) for row in data["rows"]] == [
        ("audit", ["7d", "30d", "30d"]),
        ("signin", ["7d", "30d", "30d"]),
        ("mfa", ["30d"] * 3),
        ("graph", ["unavailable", "external", "external"]),
        ("risky_user", ["unlimited"] * 3),
        ("risky_signin", ["7d", "30d", "90d"]),
    ]
