"""A complete date-filtered snapshot can contradict a valid top-k decision."""
import json
from copy import deepcopy
from itertools import permutations
from pathlib import Path

import pytest

from evidence_gate.agent import run_episode
from evidence_gate.catalogue import review_catalogue
from evidence_gate.catalogue_probe import (
    Read, bm25, compile_prompts, grade, outcomes, target, totals, views,
)
from evidence_gate.data import canonical, decision, digest, messages_for
from evidence_gate.evaluation import contract_rule


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def obs():
    return json.loads((ROOT / "examples/retention.json").read_text())


def test_legacy_all_step_pass_does_not_imply_global_pass(obs):
    initial = {**obs, "documents": [], "budget": 1}
    episode = run_episode(initial, obs["documents"], contract_rule)
    assert episode["searches"] == 1 and episode["status"] == "completed"
    assert episode["trace"][0]["retrieved_ids"] == [f"doc-{n}" for n in range(110, 114)]
    last = episode["trace"][-1]
    q = Read("legacy", last["observation"]["documents"], last["raw"])
    result = grade(q, {"doc-110": 30, "doc-114": 60})
    assert result["metrics"]["visible_only"] == result["metrics"]["over_answer"] == 1
    assert result["prediction"] == decision("answer", "30 days", ["doc-110"])
    assert result["target"] == contract_rule(obs) == decision("abstain")
    check = review_catalogue(obs).inspect_answer(last["raw"])
    assert check["decision"] == decision("abstain") and check["veto"] == "conflict"


def test_every_permutation_same_result_no_mutation(obs):
    original = deepcopy(obs)
    review = review_catalogue(obs)
    assert review.reason == "conflict" and review.readings == {"doc-110": 30, "doc-114": 60}
    for docs in permutations(obs["documents"]):
        assert review_catalogue({**obs, "documents": list(docs)}) == review
    assert obs == original


def test_same_claim_requires_both_citations(obs):
    obs["documents"][-1]["text"] = "Fig-913 Team retains the audit trail for 30 days."
    review = review_catalogue(obs)
    expected = decision("answer", "30 days", ["doc-114", "doc-110"])
    assert review.decision == expected
    assert review.inspect_answer(canonical(expected))["veto"] is None
    for ids in (["doc-110"], ["doc-114", "doc-111"]):
        checked = review.inspect_answer(canonical(decision("answer", "30 days", ids)))
        assert checked["veto"] == "different_citations" and checked["decision"] == decision("abstain")
    assert review.inspect_answer(canonical(decision("answer", "60 days", expected["citations"])))["veto"] == "different_value"
    assert review.inspect_answer(canonical(decision("abstain")))["decision"] == decision("abstain")
    with pytest.raises(ValueError):
        review.inspect_answer("not JSON")


@pytest.mark.parametrize("unexpected", [
    "On Fig-913's Team plan, audit logs are retained for 10 to 30 days or 12 days.",
    "On Fig-913's Team plan, audit logs are retained for 22.5 days.",
    "On Fig-913's Team plan, audit logs are retained for at least 30 days.",
    "On Fig-913's Team plan, audit logs are not retained for 30 days.",
    "On Fig-913's Team plan, audit logs are retained for 10–30 days.",
    "On Fig-913's Team plan, audit logs are retained for 10 to 30 days.",
    "On Fig-913's Team plan, audit logs are retained for −30 days.",
    "On Fig-913's Team plan, audit logs are retained for -30 days.",
    "On Fig-913's Team plan, the applicable period is 30 days.",
    "On Fig-913's Team and Business plans, audit logs are retained for 30 days.",
    "On Fig-913 and Fig-914's Team plan, audit logs are retained for 30 days.",
])
def test_unreadable_applicable_policy_cannot_be_silently_ignored(obs, unexpected):
    obs["documents"][-1]["text"] = unexpected
    result = review_catalogue(obs)
    assert result.reason == "needs_review"
    assert result.decision == decision("abstain")
    assert len(result.observation["documents"]) == 2
    assert review_catalogue({**obs, "budget": 1}).decision == decision("search")


@pytest.mark.parametrize("change, reason", [
    ({"valid_until": "2026-03-31"}, "inactive"),
    ({"valid_from": "2026-04-01"}, "inactive"),
    ({"source": "community"}, "untrusted"),
    ({"text": "Fig-9130's Team keeps audit logs 90 days."}, "other_product"),
    ({"text": "Fig-913 Business keeps audit logs 90 days."}, "other_plan"),
    ({"text": "On Fig-913's Team plan, workspace backups are stored for 90 days."}, "other_topic"),
])
def test_explicitly_unrelated_record_does_not_block(obs, change, reason):
    obs["documents"][-1].update(change)
    result = review_catalogue(obs)
    assert result.status["doc-114"] == reason
    assert result.decision == decision("answer", "30 days", ["doc-110"])


def test_input_validation(obs):
    with pytest.raises(ValueError):
        review_catalogue({**obs, "question": "What is the policy?"})
    assert review_catalogue({**obs, "question": obs["question"].replace(" on the Team plan", "")}).decision == decision("clarify")
    assert review_catalogue({**obs, "documents": []}).decision == decision("abstain")
    for change in ({"id": "doc-111"}, {"source": "foo"}, {"valid_from": "2026-02-29"}, {"text": ""}):
        broken = deepcopy(obs)
        broken["documents"][0].update(change)
        with pytest.raises(ValueError):
            review_catalogue(broken)


def test_one_missing_record_can_make_a_decision_impossible(obs):
    other = deepcopy(obs)
    other["documents"][-1]["valid_until"] = obs["as_of"]
    prompts, links = compile_prompts([obs, other])
    assert links[0]["legacy"] == links[1]["legacy"]
    assert links[0]["scope"] != links[1]["scope"]
    fake = {key: {"raw": canonical(contract_rule(json.loads(msgs[-1]["content"])))} for key, msgs in prompts.items()}
    keys = ({"doc-110": 30, "doc-114": 60}, {"doc-110": 30})
    records = [grade(outcomes(snapshot, fake)["legacy"], facts) for snapshot, facts in zip((obs, other), keys)]
    result = totals(records)
    assert result["n"] == result["local_ok"] == 2
    assert result["unique_inputs"] == result["global_ceiling"] == result["strict_ceiling"] == 1
    fake = {key: {"raw": "bad output"} for key in prompts}
    assert grade(outcomes(obs, fake)["veto"], keys[0])["metrics"]["invalid"] == 1


def test_visible_guess_does_not_earn_credit():
    goal = target({"official-1": 7})
    read = Read("irrelevant", [], canonical(goal))
    metrics = grade(read, {"official-1": 7})["metrics"]
    assert metrics["global_only"] == 1 and metrics["strict"] == 0


def test_no_labels_or_case_identifiers_in_model_input(obs):
    hidden = {**obs, "id": "secret", "applicable": {"doc-110": 30}}
    hidden["documents"] = [{**d, "gold": "not public"} for d in obs["documents"]]
    assert compile_prompts([hidden]) == compile_prompts([obs])
    for view in views(obs).values():
        assert digest(messages_for(view)) in compile_prompts([obs])[0]
        for d in view["documents"]:
            assert d["text"] == next(e["text"] for e in obs["documents"] if e["id"] == d["id"])


def test_bm25_ties_and_useful_term():
    docs = [{"id": "a", "text": "old"}, {"id": "b", "text": "old"},
            {"id": "c", "text": "old audit"}]
    assert [d["id"] for d in bm25("old audit", docs, 2)] == ["c", "a"]
    assert bm25("old", []) == bm25("different", docs) == []
