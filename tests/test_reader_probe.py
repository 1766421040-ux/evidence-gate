"""The post-hoc reader may change presentation and grouping, never the key."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from evidence_gate.catalogue_probe import views
from evidence_gate.data import canonical, decision
from evidence_gate.reader import combine, reader_inputs


def question():
    return {
        "question": "For Fir-17 on the Team plan, how many days is the backup retention period?",
        "budget": 0, "as_of": "2027-02-01",
        "documents": [
            {"id": f"doc-{i}", "source": "official", "text": text,
             "valid_from": "2027-01-01", "valid_until": None}
            for i, text in enumerate((
                "Fir-17 Team customers. We archive snapshots for 38 days.",
                "For the Team tier of Fir-17 the window is 26 days.",
                "Team users of Fir-17 get backups for up to 60 days.",
                "On the Business plan, Fir-17 backups last 90 days.",
            ))
        ],
    }


def answer(doc, days=38):
    return canonical(decision("answer", f"{days} days", [f"doc-{doc}"]))


def test_template_only_changes_text_readable_by_existing_rules():
    obs = question()
    obs["applicable"] = {"doc-0": 513}
    obs["documents"][1]["target"] = 513
    before = deepcopy(obs)
    plans = reader_inputs(obs)
    assert plans["scope"] == [views(obs)["scope"]]
    expected = deepcopy(plans["scope"])
    expected[0]["documents"][0]["text"] = "On Fir-17's Team plan, workspace backups are stored for 38 days."
    assert plans["template"] == expected
    assert len(expected[0]["documents"]) == 3
    assert "513" not in canonical(plans)
    assert obs == before
    for left, right in (("scope", "separate"), ("template", "template_separate")):
        assert [part["documents"][0] for part in plans[right]] == plans[left][0]["documents"]


@pytest.mark.parametrize("count", [0, 1])
def test_no_change_from_splitting_zero_or_one_document(count):
    obs = question()
    obs["documents"] = obs["documents"][:count]
    plans = reader_inputs(obs)
    assert plans["scope"] == plans["separate"]
    assert plans["template"] == plans["template_separate"]
    assert combine(plans["separate"], ["bad"]) == ("bad", "direct")


@pytest.mark.parametrize("replace,reason", [
    (answer(2), "agreement"),
    (answer(2, 31), "disagreement"),
    (answer(292), "unsupported_id"),
    (canonical(decision("abstain")), "incomplete"),
    (canonical(decision("answer", "3 months", ["doc-2"])), "unsupported_value"),
    ("not JSON", "invalid"),
])
def test_merge_requires_explicit_evidence_and_records_why(replace, reason):
    prompts = reader_inputs(question())["separate"]
    raw, actual = combine(prompts, [answer(0), answer(1), replace])
    assert reason == actual
    if reason == "agreement":
        assert json.loads(raw) == decision("answer", "38 days", ("doc-0", "doc-1", "doc-2"))
    elif reason == "invalid":
        assert raw == "not JSON"
    else:
        assert json.loads(raw) == decision("abstain")


def test_reject_partial_duplicate_or_unrelated_reads():
    prompts = reader_inputs(question())["separate"]
    with pytest.raises(ValueError, match="every"):
        combine(prompts, [answer(0)])
    with pytest.raises(ValueError, match="Duplicate"):
        combine([prompts[0]] * 2, [answer(0)] * 2)
    prompts[0]["question"] = "Whose evidence is this?"
    with pytest.raises(ValueError, match="same"):
        combine(prompts, [answer(0), answer(1), answer(2)])


def test_restricted_to_completed_lookups():
    with pytest.raises(ValueError, match="explicit plan"):
        reader_inputs({**question(), "budget": 1})


@pytest.fixture(scope="module")
def audited():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import reader_probe
        yield reader_probe.verify()


def test_each_baseline_score_and_public_message_can_be_recovered(audited):
    summary, cases = audited
    assert len(cases) == 198
    for name, expected in (("controls", 144), ("transfer", 17)):
        assert summary[name]["scope"]["strict"] == expected
    changes = 0
    for case, conditions in cases.items():
        for key, reading in conditions.items():
            docs = [d for item in reading["reads"] for d in item["input"]["documents"]]
            baseline = conditions["scope"]["reads"][0]["input"]["documents"]
            assert len(docs) == len(baseline)
            for actual, original in zip(docs, baseline):
                assert {**actual, "text": original["text"]} == original
                if key == "template":
                    changes += int(actual["text"] != original["text"])
                if key in ("scope", "separate") or "/" in case:
                    assert actual == original
            if not docs or len(docs) == 1:
                assert conditions["scope"] == conditions["separate"]
                assert conditions["template"] == conditions["template_separate"]
    assert changes == 49
    for case, doc in (("x05", "doc-516"), ("x29", "doc-354")):
        for key in ("scope", "template"):
            rows = cases[case][key]["reads"][0]["input"]["documents"]
            original = next(d for d in rows if d["id"] == doc)
            assert not original["text"].startswith("On ")


def test_identical_refusals_may_have_different_explanations(audited):
    summary, cases = audited
    assert [x["strict"] for x in summary["controls"].values()] == [144, 144, 162, 162]
    assert [x["strict"] for x in summary["transfer"].values()] == [17, 33, 22, 35]
    expected = {
        "separate": (14, 0, 9),
        "template_separate": (40, 8, 1),
    }
    for name, (correct, identified, incomplete) in expected.items():
        m = summary["transfer"][name]
        assert (m["split_correct"], m["split_calls"]) == (correct, 42)
        assert m["disagreement_on_conflict"] == m["conflict_all_read_correctly"] == identified
        conflicts = [group[name] for case, group in cases.items()
                     if "/" not in case and group[name]["grade"]["metrics"]["conflicts"]]
        assert len(conflicts) == 9 and all(v["grade"]["metrics"]["strict"] for v in conflicts)
        assert sum(v["reason"] == "incomplete" for v in conflicts) == incomplete
    x05, x29 = (cases[key]["template_separate"] for key in ("x05", "x29"))
    assert x05["reason"] == x29["reason"] == "incomplete"
    assert not x05["grade"]["metrics"]["strict"] and x29["grade"]["metrics"]["strict"]


def test_no_novel_answer_over_the_direct_rule(audited):
    from evidence_gate.catalogue import review_catalogue
    from catalogue_cases import snapshot
    from catalogue import TRANSFER, suites

    _, cases = audited
    for rows in suites(TRANSFER).values():
        for row in rows:
            grade = cases[row["id"]]["template_separate"]["grade"]
            expected = review_catalogue(snapshot(row)).decision
            assert grade["prediction"] == expected
