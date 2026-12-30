"""Recompute published decisions without a model or a network connection."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

import pytest

from evidence_gate.catalogue_probe import METHODS, VIEWS
from evidence_gate.data import decision, digest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cli():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT / "scripts"))
        spec = importlib.util.spec_from_file_location("catalogue_cli", ROOT / "scripts/catalogue.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        yield script


@pytest.fixture(scope="module")
def public(cli):
    return cli.verify(cli.PUBLIC)


def test_coverage_and_scores(public):
    data, results, summary, prompts = public
    assert set(data) == {"controls", "transfer"}
    assert len(data["controls"]) == 162 and len(data["transfer"]) == 36
    for suite, rows in data.items():
        assert list(results[suite]) == [r["id"] for r in rows]
        assert tuple(summary[suite]) == METHODS
        for name, scores in summary[suite].items():
            assert scores["n"] == len(rows)
            assert scores["strict"] <= scores["strict_ceiling"] <= scores["global_ceiling"] <= len(rows)
            assert scores["strict"] + scores["visible_only"] == scores["local_ok"]
            assert scores["strict"] + scores["global_only"] == scores["global_ok"]
            assert scores["correct_answer"] + scores["answer_error"] == scores["answered"]
            assert scores["over_answer"] <= scores["answer_error"]
            assert scores["all_present"] <= scores["any_hit"] <= scores["nonempty"]
            assert scores["conflict_seen"] <= scores["conflicts"]
            for base in ("legacy", "bm25", "scope4", "scope"):
                delta = scores["vs_" + base]
                assert scores["strict"] - summary[suite][base]["strict"] == delta["gained"] - delta["lost"]
            for case in results[suite].values():
                if name in VIEWS:
                    assert digest(prompts[case[name]["key"]]) == case[name]["key"]
                if name == "veto":
                    if case[name]["veto"]:
                        assert case["scope"]["prediction"]["action"] == "answer"
                        assert case[name]["prediction"] == decision("abstain")
                    else:
                        assert case[name]["raw"] == case["scope"]["raw"]


def test_catalogue_size_limits_what_an_observer_can_recover(public):
    _, _, summaries, _ = public
    rows = summaries["controls"]
    assert rows["legacy_rule"]["local_ok"] == 162
    assert rows["legacy_rule"]["strict"] == 77
    assert rows["legacy"]["unique_inputs"] == 91 and rows["legacy"]["global_ceiling"] == 130
    for method in ("full_rule", "scope_rule"):
        assert rows[method]["strict"] == 162
    for method in ("legacy", "post", "pre", "official4", "bm25", "scope4"):
        assert rows[method]["strict_by_variant"]["five_same"] == 0
    for method in ("scope", "active_all"):
        assert rows[method]["conflict_seen"] == rows[method]["conflicts"] == 36
    assert rows["scope"]["all_present"] == 144 and rows["bm25"]["all_present"] == 108


def test_pairs_change_exactly_one_amount(public):
    data, *_ = public
    cases = {row["id"]: row for row in data["controls"]}
    for key, left in cases.items():
        if not key.endswith("same"):
            continue
        right = cases[key.removesuffix("same") + "split"]
        assert left["question"] == right["question"]
        assert left["as_of"] == right["as_of"]
        changes = [(a, b) for a, b in zip(left["documents"], right["documents"]) if a != b]
        assert len(changes) == 1
        before, after = changes[0]
        assert {**before, "text": after["text"]} == after
        assert re.sub(r"\d+ days", "", before["text"]) == re.sub(r"\d+ days", "", after["text"])
        assert set(left["applicable"]) == set(right["applicable"])
        assert len(set(left["applicable"].values())) == 1 and len(set(right["applicable"].values())) == 2


def test_distinct_products_and_public_prompt_schema(public):
    data, _, _, prompts = public
    names = {row["question"].split()[1].casefold() for rows in data.values() for row in rows}
    assert len(names) == 54
    for folder in ("main", "v2", "v3", "v31"):
        for split in ("train", "dev", "test"):
            text = (ROOT / "data" / folder / f"{split}.jsonl").read_text(encoding="utf-8").casefold()
            assert not any(name in text for name in names)
    for msg in prompts.values():
        obs = json.loads(msg[-1]["content"])
        assert set(obs) == {"question", "budget", "as_of", "documents"} and obs["budget"] == 0
        for d in obs["documents"]:
            assert set(d) == {"id", "source", "valid_from", "valid_until", "text"}


def test_malformed_and_missing_generation_cannot_disappear(cli, tmp_path):
    path = tmp_path / "fake.jsonl"
    row = dict(sha256="digest", raw="bad format", input_tokens=5, output_tokens=3, hit_generation_limit=False)
    path.write_text(json.dumps(row) + "\n")
    assert cli.read_outputs(path, ["digest"])["digest"]["raw"] == "bad format"
    with pytest.raises(ValueError):
        cli.read_outputs(path, ["digest", "omitted"])
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        cli.read_outputs(path, ["digest"])



def test_increasing_depth_can_hurt_even_when_the_net_score_stays_flat(cli):
    from catalogue_depth import sweep

    first, second, _, fourth, _, sixth, *rest = sweep()
    assert first["correct"] == second["correct"] == 57
    assert len(second["lost"]) == len(second["gained"]) == 17
    assert (first["over_answers"], second["over_answers"]) == (13, 28)
    assert fourth["correct"] == 77
    assert rest[-1]["correct"] == 162
    example = "Alder-819/split"
    assert first["decisions"][example]["decision"] == decision("abstain")
    assert second["decisions"][example]["decision"] == decision("answer", "7 days", ["doc-179"])
    assert sixth["decisions"][example]["decision"] == decision("abstain")



def test_tie_results_weight_each_query_once(cli):
    from fractions import Fraction
    from catalogue_depth import tie_audit

    assert tie_audit() == {
        "expected_correct": Fraction(91339, 1155),
        "expected_over": Fraction(7753, 385),
        "subsets": 15672, "always": 18, "never": 18, "mixed": 126,
    }



def test_standalone_view_embeds_the_verified_grades(cli, public, tmp_path, monkeypatch):
    import export_catalogue

    # Use the verified in-memory records to avoid running the same file audit twice.
    data, outcomes, totals, _ = public
    monkeypatch.setattr(export_catalogue, "verify", lambda folder: public)
    destination = tmp_path / "report.html"
    export_catalogue.export(cli.PUBLIC, destination)
    html = destination.read_text(encoding="utf-8")
    content = html.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert "<" not in content and "__CATALOGUE__" not in html
    parsed = json.loads(content)
    for suite in data:
        assert parsed["suites"][suite]["totals"] == totals[suite]
        for row, original in zip(parsed["suites"][suite]["rows"], data[suite]):
            assert [parsed["documents"][key] for key in row["documents"]] == original["documents"]
            for method, item in row["methods"].items():
                check = outcomes[suite][row["id"]][method]
                assert sorted(item["visible"]) == check["visible"]
                assert item["local"] == check["metrics"]["local_ok"]
                assert item["global"] == check["metrics"]["global_ok"]
                assert parsed["raw"][item["raw"]] == check["raw"]
    assert parsed["depth"][3]["correct"] == totals["controls"]["legacy_rule"]["strict"]
    with pytest.raises(FileExistsError):
        export_catalogue.export(cli.PUBLIC, destination)



def test_transfer_answer_key_against_its_authors_public_conventions(public):
    """Independent check of the authoring format, never supplied to a reader."""
    from collections import Counter
    from datetime import date

    # Vocabulary of the fixture writer, kept separate from the policy under test.
    signals = {
        "audit-log retention": r"\baudit\b",
        "deleted-file recovery": r"\b(?:trash|trashed|recycle bin|removed files|files removed|delet\w+|file removed)\b",
        "backup retention": r"\b(?:backups?|backs up)\b",
    }

    def only(pattern, text):
        value, = re.findall(pattern, text)
        return value

    def scope(text):
        topic, = [name for name, pattern in signals.items() if re.search(pattern, text, re.I)]
        return (only(r"\b[A-Za-z]+-\d{3}\b", text), only(r"\b(?:Starter|Team|Business)\b", text), topic)

    data, *_ = public
    matrix, doc_ids, texts = Counter(), set(), set()
    for row in data["transfer"]:
        product, plan, topic = scope(row["question"])
        found = {}
        t = date.fromisoformat(row["as_of"])
        for d in row["documents"]:
            assert d["id"] not in doc_ids and d["text"] not in texts
            doc_ids.add(d["id"])
            texts.add(d["text"])
            start = date.fromisoformat(d["valid_from"])
            end = date.fromisoformat(d["valid_until"]) if d["valid_until"] else date.max
            if (scope(d["text"]) == (product, plan, topic)
                    and start <= t < end and d["source"] == "official"):
                found[d["id"]] = int(only(r"\b([1-9]\d*) days\b", d["text"]))
        assert found == row["applicable"]
        kind = ("conflict" if len(set(found.values())) > 1 else "agree" if len(found) > 1
                else "single" if found else "missing")
        matrix[(plan, topic, kind)] += 1
    assert len(texts) == 288 and len(matrix) == 36 and set(matrix.values()) == {1}



def test_control_cpu_replay_keeps_device_disagreements_visible(cli):
    from catalogue_device import compare

    report = compare()
    assert report["inputs"] == 24 and report["exact_text"] == 22
    answer, citations = report["changed"]
    assert ("Elm-810/single", "official4") in answer["case_and_method"]
    assert json.loads(answer["cpu"]) == decision("answer", "7 days", ["doc-292"])
    assert json.loads(answer["mps"]) == decision("abstain")
    assert json.loads(citations["cpu"]) == decision("answer", "45 days", ["doc-143", "doc-976"])
    assert json.loads(citations["mps"]) == decision("answer", "45 days", ["doc-143"])
