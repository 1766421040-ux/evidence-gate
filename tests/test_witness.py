"""Independent contract, cost, and cross-domain tests for bounded evidence."""
from dataclasses import replace
from itertools import permutations, product
import json
from pathlib import Path

import pytest

from evidence_gate.witness import Conclusion, Manifest, Page, Reading, audit, recheck
from evidence_gate.witness_policy import PolicyIndex, policy_action
from evidence_gate.witness_zones import CoveringIndex, ZoneIndex, longitude_order, region_order


ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "experiments/witness/zones.json").read_text())


def provider(states):
    rows = {f"k{i}": Reading(f"k{i}", "match", s) if isinstance(s, int) else Reading(f"k{i}", s)
            for i, s in enumerate(states)}
    manifest = Manifest("look up", "rev", tuple(rows), len(rows))
    trace = []

    def fetch(ids):
        trace.append(ids)
        return Page("look up", "rev", tuple(rows[k] for k in reversed(ids)))

    return manifest, fetch, trace


def test_exhaustive_prefixes_and_real_page_costs():
    # All states, including irrelevant rows, unknown rows and UTC+00:00,
    # for up to four candidates. Independent first conflict and call count.
    for n in range(5):
        for states in product((0, -3600, "irrelevant", "unknown"), repeat=n):
            view, fetch, log = provider(states)
            for limit in range(n + 1):
                first = next((end for end in range(2, limit + 1)
                              if {0, -3600} <= set(states[:end])), None)
                for page in (1, 2, 3):
                    log.clear()
                    result = audit(view, fetch, page_size=page, limit=limit)
                    cost = limit if first is None else min(limit, ((first-1)//page+1)*page)
                    assert len(result.rows) == cost
                    assert tuple(k for group in log for k in group) == view.ids[:cost]
                    assert result.pages == len(log) == (cost + page - 1) // page
                    reason = ("conflict" if first else "budget" if limit < n else
                              "needs_review" if "unknown" in states else
                              "missing" if all(s == "irrelevant" for s in states) else "agreement")
                    assert result.conclusion.reason == reason
                    if result.conclusion.decided:
                        log.clear()
                        checked = recheck(view, fetch, result.conclusion)
                        assert len(checked) == (2 if first else n)


def test_equal_prefix_can_hide_missing_citation_or_conflict():
    histories = []
    for tail in (7, 45):
        m, fetch, _ = provider((7, 7, 7, 7, tail))
        partial = audit(m, fetch, limit=4)
        assert partial.conclusion == Conclusion("budget")
        histories.append(partial)
        complete = audit(m, fetch)
        if tail == 7:
            assert complete.conclusion == Conclusion("agreement", 7, m.ids)
            with pytest.raises(ValueError):
                recheck(m, fetch, Conclusion("agreement", 7, m.ids[:4]))
        else:
            assert complete.conclusion == Conclusion("conflict", evidence=("k0", "k4"))
    assert histories[0] == histories[1]


@pytest.mark.parametrize("total", [None, 3, 100])
def test_open_manifests_can_confirm_conflicts_only(total):
    for values in [(7, 7), ("irrelevant", "irrelevant"), (7, "unknown"), (7, 8)]:
        m, fetch, _ = provider(values)
        m = replace(m, total=total)
        claim = audit(m, fetch).conclusion
        if values == (7, 8):
            assert recheck(m, fetch, claim) == ("k0", "k1")
        else:
            assert claim.reason == "open_index"
            with pytest.raises(ValueError):
                recheck(m, fetch, Conclusion("agreement", 7, m.ids))


def test_duplicate_pages_cross_version_and_failed_reads_never_create_proof():
    m, fetch, _ = provider((3, 9))
    batch = fetch(m.ids)
    for page in [replace(batch, revision="previous"), replace(batch, query="wrong"),
                 replace(batch, rows=batch.rows[:1]), replace(batch, rows=(batch.rows[0],)*2),
                 replace(batch, rows=batch.rows + (Reading("outside", "unknown"),))]:
        with pytest.raises(ValueError):
            audit(m, lambda ids: page, page_size=2)

    def timeout(_):
        raise TimeoutError()

    with pytest.raises(TimeoutError):
        audit(m, timeout)


@pytest.mark.parametrize("bad", [False, -1, 0.5, "2"])
def test_invalid_bound_or_count(bad):
    m, fetch, _ = provider((7, 8))
    with pytest.raises(ValueError):
        audit(m, fetch, limit=bad)
    with pytest.raises(ValueError):
        audit(m, fetch, page_size=bad)
    with pytest.raises(ValueError):
        replace(m, total=bad)
    with pytest.raises(ValueError):
        replace(m, ids=("a", "a"))


def test_only_full_permutation_can_be_scheduled():
    m, fetch, _ = provider((7, 8))
    with pytest.raises(ValueError):
        audit(m, fetch, page_size=0)
    for order in [m.ids[:1], ("k0", "k0"), ("k0", "outside")]:
        with pytest.raises(ValueError):
            audit(m, fetch, order=order)
    for key in (True, 1.3, None):
        with pytest.raises(ValueError):
            Reading("wrong", "match", key)


def test_recheck_refuses_bogus_witness_and_unresolved_claim():
    m, fetch, _ = provider((7, 7, "unknown", 8))
    for claim in [Conclusion("missing"), Conclusion("budget"), Conclusion("agreement", 7, m.ids),
                  Conclusion("conflict", evidence=("k0", "k1")),
                  Conclusion("conflict", evidence=("k0", "k2")),
                  Conclusion("conflict", evidence=("k0", "k0")),
                  Conclusion("conflict", evidence=("k0", "outside"))]:
        with pytest.raises(ValueError):
            recheck(m, fetch, claim)


def test_freeze_public_projection_scope_does_not_read_answer_or_training_key():
    obs = json.loads((ROOT / "examples/retention.json").read_text())
    docs = obs["documents"]
    index = PolicyIndex(docs, "v1", index_scope=True)
    docs[-1]["text"] = docs[0]["text"]
    for d in docs:
        d["answer"] = 7
    same_scope = PolicyIndex(docs, "v1", index_scope=True)
    a, b = (bank.query(obs["question"], obs["as_of"]) for bank in (index, same_scope))
    assert a[0] == b[0]
    assert len(a[0].ids) == 2
    assert audit(*a).conclusion.reason == "conflict"
    assert audit(*b).conclusion.reason == "agreement"
    assert policy_action(audit(*a, limit=1).conclusion, search_budget=1)["action"] == "search"
    assert policy_action(audit(*a, limit=1).conclusion, search_budget=0)["action"] == "abstain"
    assert policy_action(audit(*b).conclusion, search_budget=0)["citations"] == ["doc-110", "doc-114"]


def test_missing_scope_conservative_and_unknown_body_blocks_agreement():
    s = json.loads((ROOT / "examples/retention.json").read_text())
    s["documents"][-1]["text"] = "On Fig-913's Team plan, terms apply for 30 days."
    for indexed in (False, True):
        m, fetch = PolicyIndex(s["documents"], "v1", index_scope=indexed).query(s["question"], s["as_of"])
        assert "doc-114" in m.ids and audit(m, fetch).conclusion.reason == "needs_review"


def test_public_cst_under_same_budget_and_actual_covering_index():
    index = ZoneIndex(DATA)
    covering = CoveringIndex(DATA)
    try:
        when = "2025-01-15T12:00:00Z"
        m, headers, fetch = index.query(when, "CST")
        assert len(headers) == 29
        assert audit(m, fetch, limit=4).conclusion.reason == "budget"
        plan = audit(m, fetch, limit=4, order=region_order(m.ids))
        assert {r.value for r in plan.rows} == {-21600, 28800}
        assert len(plan.rows) == 2
        assert len(audit(m, fetch, limit=4, order=region_order(m.ids), page_size=4).rows) == 4
        claim, n = covering.lookup(when, "CST")
        assert n == 29 and len(recheck(m, fetch, claim)) == 2
        absent = index.query(when, "NotObserved")
        assert audit(absent[0], absent[2]).conclusion.reason == "missing"
        for instant, abbreviation in [("outside", "CST"), (when, "+08")]:
            with pytest.raises(ValueError):
                index.query(instant, abbreviation)
            with pytest.raises(ValueError):
                covering.lookup(instant, abbreviation)
    finally:
        index.close()
        covering.close()


def test_longitude_counterexample_and_integer_boundaries():
    index = ZoneIndex(DATA)
    try:
        m, headers, fetch = index.query("2000-07-15T12:00:00Z", "CDT")
        assert len(audit(m, fetch, order=longitude_order(headers)).rows) == 6
        assert len(audit(m, fetch, order=region_order(m.ids)).rows) == 4
        assert longitude_order({"a": -179*3600, "z": 179*3600, "b": 0})[:2] == ("a", "b")
        with pytest.raises(ValueError):
            longitude_order({"a": 181*3600})
    finally:
        index.close()


def test_exact_random_reads_match_all_orderings(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from witness_probe import chance

    for values in ((2,), (1, 1, 1), (0, 1, 2, 1, 1)):
        for cap in range(0, len(values)+1):
            reads = conflicts = n = 0
            for states in permutations(values):
                m, fetch, _ = provider(states)
                receipt = audit(m, fetch, limit=cap)
                n += 1
                reads += len(receipt.rows)
                conflicts += receipt.conclusion.reason == "conflict"
            expected_reads, detected = chance(values, cap)
            assert expected_reads*n == reads and detected*n == conflicts
