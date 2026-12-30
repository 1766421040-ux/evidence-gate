"""Semantic cell identities survive column reordering. Values alone do not."""
from dataclasses import replace
from hashlib import sha256
import json
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations
from pathlib import Path

import pytest

from evidence_gate.table import Cell, Table

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("retention", ROOT / "scripts" / "retention.py")
probe = module_from_spec(spec)
spec.loader.exec_module(probe)
TABLE = Table.from_facts(probe.read(probe.DATA / "facts.json"))


def test_external_storage_and_no_fixed_limit_are_not_missing_values():
    graph = [TABLE.value(Cell(TABLE.source, "graph", plan)) for plan in TABLE.plans]
    assert graph == ["unavailable", "external", "external"]
    assert TABLE.value(Cell(TABLE.source, "risky_user", "Free")) == "unlimited"


def test_answer_oracle_still_cites_the_wrong_edition():
    assert probe.first_equal(TABLE) == {
        "trials": 108, "answer": 108, "faithful": 108, "location": 66,
    }


def test_equal_value_and_faithful_copy_can_still_be_wrong():
    a = Cell(TABLE.source, "audit", "P1")
    b = replace(a, plan="P2")
    assert TABLE.grade(a, b, "30d") == {
        "answer": True, "faithful": True, "report": True, "plan": False,
        "location": False, "strict": False,
    }
    assert not TABLE.grade(a, a, "90d")["strict"]
    with pytest.raises(ValueError):
        TABLE.grade(a, replace(a, source="old"), "30d")
    with pytest.raises(ValueError):
        TABLE.grade(a, replace(a, plan="unknown"), "30d")


@pytest.mark.parametrize("change", [
    {"source": ""}, {"reports": ("audit",)*6}, {"plans": ("P1", "P1", "P2")},
    {"values": (("30d",),)*6}, {"values": (("30d", "", "7d"),)*6},
])
def test_ambiguous_or_partial_table_rejected(change):
    with pytest.raises(ValueError):
        replace(TABLE, **change)


def test_layout_changes_only_inline_license_strings():
    with pytest.raises(ValueError):
        TABLE.coordinates(("P1", "P1", "P2"))
    for order in permutations(TABLE.plans):
        head, cells = probe.render(TABLE, order, "header")
        repeated, other = probe.render(TABLE, order, "inline")
        assert cells == other
        assert head.splitlines()[0].split(" | ")[1:] == list(order)
        for i, (letter, cell) in enumerate(cells.items()):
            assert cell.plan == order[i % 3]
            assert cell.report == TABLE.reports[i // 3]
            assert f"[{letter}] {cell.plan} " in repeated
            repeated = repeated.replace(f"[{letter}] {cell.plan} ", f"[{letter}] ")
        assert repeated == head


def simulated():
    # Perfect direct answers. In the first layout only, always confuse P1
    # with P2 when asked about audit logs. Both editions give the same value.
    for req, target, cells in probe.questions(TABLE):
        if req["key"].endswith("-cell"):
            wanted = target
            if "-header-audit-P1-" in req["key"]:
                wanted = replace(target, plan="P2")
            i = list(cells.values()).index(wanted)
        else:
            i = list(probe.VALUES).index(TABLE.value(target))
        scores = [float(n == i) for n in range(len(req["labels"]))]
        yield {
            "key": req["key"], "question": probe.prompt_hash(req), "tokens": 33,
            "scores": scores, "inMenu": True, "rendered": "0"*64,
        }


def test_layout_comparison_counts_the_six_broken_citations_once_each():
    records = list(simulated())
    assert len({r["question"] for r in records}) == len(records) == 432
    audit = probe.summary(list(probe.pairs(TABLE, iter(records))))
    a = audit["header"]
    assert a["rightCell"] == a["both"] == 102
    assert a["rightDirect"] == a["rightValue"] == a["agree"] == 108
    assert a["hidden"] == a["agreeAtRightValue"] == 6
    assert a["allOrders"] == 17 and a["changed"] == 0
    assert audit["inline"]["allOrders"] == 18
    assert audit["inlineVsHeader"] == {"fixed": 6, "lost": 0}


@pytest.mark.parametrize("mode", ("extra", "missing", "duplicate", "nan", "reorder", "partial"))
def test_invalid_record_fails_before_scoring(mode):
    rows = list(simulated())
    if mode == "extra":
        rows.append(rows[0])
    elif mode == "missing":
        rows.pop()
    elif mode == "duplicate":
        rows[2] = rows[0]
    elif mode == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif mode == "partial":
        rows[2]["scores"].pop()
    else:
        rows[-1]["scores"][1] = float("nan")
    with pytest.raises(ValueError):
        list(probe.pairs(TABLE, iter(rows)))


def test_every_possible_answer_and_pointer_against_the_displayed_text():
    """Use the printed layout, not coordinates() or table.value(), as the oracle."""
    checked = 0
    for req, target, cells in probe.questions(TABLE):
        if req["labels"] != probe.POINTERS:
            continue
        lines = req["text"].splitlines()
        order = lines[0].split(" | ")[1:]
        report = lines[7].removeprefix("Report: ")
        plan = lines[8].removeprefix("Edition: ")
        assert (report, plan) == (probe.REPORTS[target.report], target.plan)
        displayed = {}
        for line in lines[1:7]:
            name, *values = line.split(" | ")
            for col, text in zip(order, values, strict=True):
                label, value = text.split("] ")
                displayed[name, col] = label[1:], value.removeprefix(col + " ")
        assert len(displayed) == 18
        _, truth = displayed[report, plan]
        for (name, col), (letter, observed) in displayed.items():
            for answer, text in probe.VALUES.items():
                result = TABLE.grade(target, cells[letter], answer)
                right = (name, col) == (report, plan)
                assert result == {
                    "answer": text == truth, "faithful": text == observed,
                    "location": right, "strict": right and text == truth,
                    "report": name == report, "plan": col == plan,
                }
                checked += 1
    assert checked == 216 * 18 * 6


def test_archived_prompt_hashes_include_chat_template_and_thinking_prefix():
    # Rebuild this checkpoint's two-message template without importing MLX.
    with (probe.DATA / "scores.jsonl").open(encoding="utf-8") as records:
        renderings = set()
        for record, (req, _, _) in zip(map(json.loads, records), probe.questions(TABLE), strict=True):
            prompt = (
                f"<|im_start|>system\n{req['system']}<|im_end|>\n"
                f"<|im_start|>user\n{req['text']}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            assert record["rendered"] == sha256(prompt.encode()).hexdigest()
            renderings.add(record["rendered"])
    assert len(renderings) == 432


def test_archive_and_export_from_saved_logits(tmp_path):
    import os
    import subprocess
    import sys

    pairs = probe.verify(TABLE, probe.DATA)
    assert len(pairs) == 216 and set(probe.summary(pairs)) == {*probe.FORMATS, "inlineVsHeader"}
    by_query = {(r["order"], r["report"], r["plan"]) for r in pairs}
    assert len(by_query) == 108
    for row in pairs:
        actual = Cell(TABLE.source, *row["cited"])
        assert TABLE.value(actual) == row["read"]
        assert row["rightCell"] == (row["cited"] == [row["report"], row["plan"]])
        assert row["rightValue"] == (row["expected"] == row["read"])

    result = tmp_path / "viewer.html"
    command = [sys.executable, "-B", "scripts/export_retention.py", "--output", str(result)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(command, cwd=ROOT, check=True, env=env, timeout=60)
    assert result.read_bytes() == (probe.DATA / "demo.html").read_bytes()
    result.write_text("keep this", encoding="utf-8")
    attempt = subprocess.run(command, cwd=ROOT, capture_output=True, env=env, timeout=60)
    assert attempt.returncode == 2 and result.read_text(encoding="utf-8") == "keep this"


@pytest.mark.parametrize("changed", ("scores.jsonl", "receipt.json", "summary.json"))
def test_changed_artifacts_fail_independently(tmp_path, changed):
    for name in ("scores.jsonl", "receipt.json", "summary.json"):
        payload = (probe.DATA / name).read_bytes()
        if name == changed:
            payload = b"{}\n" if name.endswith(".json") else payload + b"\n"
        (tmp_path / name).write_bytes(payload)
    with pytest.raises(ValueError):
        probe.verify(TABLE, tmp_path)
