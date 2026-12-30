"""Use the actual printed menu to solve every question and check the grader."""
import importlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    menus = importlib.import_module("retention_menu")
finally:
    sys.path.pop(0)
probe = menus.base
TABLE = probe.Table.from_facts(probe.read(probe.DATA / "facts.json"))


def rendered(request):
    from hashlib import sha256

    template = ("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return sha256(template.format(**request).encode()).hexdigest()


def displayed(req):
    return [part.split(" = ") for part in req["text"].splitlines()[-1].split(" / ")]


def perfect_changes():
    for original, target, entry in menus.baseline(TABLE):
        for kind in menus.additions(target):
            if kind == "original":
                yield entry
                continue
            request, _ = menus.design(original, kind)
            truth = probe.VALUES[TABLE.value(target)]
            digit = next(k for k, value in displayed(request) if value == truth)
            yield {"key": request["key"], "question": probe.prompt_hash(request),
                   "tokens": 1, "rendered": rendered(request), "inMenu": True,
                   "scores": [int(k == digit) for k in "123456"]}


def test_order_and_code_independently_vary_with_identical_stems():
    prompts = set()
    for original, _, entry in menus.baseline(TABLE):
        fixed = original["text"].splitlines()[:-1]
        values = [value for k, value in displayed(original)]
        for kind in menus.DESIGNS:
            request, menu = menus.design(original, kind)
            assert request["labels"] == "123456"
            assert request["text"].splitlines()[:-1] == fixed
            if kind == "original":
                assert request == original and rendered(original) == entry["rendered"]
            shown = displayed(request)
            assert [v for _, v in shown] == (values[::-1] if kind in ("order", "both") else values)
            digits = "".join(k for k, _ in shown)
            assert digits == ("654321" if kind in ("code", "order") else "123456")
            assert all(probe.VALUES[menu[k]] == v for k, v in shown)
            prompts.add(rendered(request))
    assert len(prompts) == 4 * 216


def test_repeats_are_excluded_and_all_new_answers_are_graded_by_value():
    records = list(perfect_changes())
    assert len(records) == 660
    rows, drift = menus.replay(TABLE, records)
    assert drift == {"n": 12, "scoreChanges": 0, "choiceChanges": 0,
                     "outsideChanges": 0, "tokenChanges": 0}
    result = menus.summarize(rows, drift)
    for layout, right, matches in (("header", 79, 15), ("inline", 67, 28)):
        counts = result[layout]
        assert counts["robust"] == counts["stable"] == counts["original"]["correct"] == right
        assert counts["original"]["columnMatches"] == {"n": 72, "digit": matches, "position": matches}
        for kind in ("order", "code", "both"):
            assert counts[kind]["correct"] == 108
            assert counts[kind]["vsOriginal"] == {"fixed": 108 - right, "lost": 0, "changed": 108 - right}
            assert counts[kind]["columnMatches"] == {"n": 72, "digit": 0, "position": 0}
    assert result["inlineVsHeader"]["original"]["fixed"] == 10
    assert result["inlineVsHeader"]["original"]["lost"] == 22
    with pytest.raises(ValueError, match="incomplete"):
        menus.replay(TABLE, records[:-1])
    with pytest.raises(ValueError, match="extra"):
        menus.replay(TABLE, records + [records[0]])


def test_ties_are_resolved_by_digit_even_when_the_last_item_is_number_one():
    orig, _, _ = next(menus.baseline(TABLE))
    req, menu = menus.design(orig, "code")
    assert displayed(req)[-1][0] == "1"
    row = {"key": req["key"], "question": probe.prompt_hash(req), "tokens": 1,
           "scores": [1, 0, 0, 0, 0, 1], "rendered": rendered(req), "inMenu": False}
    decision = menus.grade(req, menu, row, "7d")
    assert decision["digit"] == "1" and decision["answer"] == "unlimited"
    assert decision["outside"] and decision["tied"]
    assert not decision["correct"] and not decision["lower"] and decision["upper"]
    with pytest.raises(ValueError, match="template"):
        menus.grade(req, menu, {**row, "rendered": "0" * 64}, "7d")


@pytest.mark.parametrize("kind", menus.DESIGNS)
def test_wrong_position_and_wrong_digit_use_the_same_denominator(kind):
    rows, _ = menus.replay(TABLE, perfect_changes())
    decisions = {}
    for r in rows:
        if r["layout"] != "header":
            continue
        col = r["order"].split("-").index(r["plan"]) + 1
        decisions[r["order"], r["report"], r["plan"]] = {
            kind: {**r["scores"][kind], "digit": str(col)}
        }
    result = menus.column_matches(decisions, kind)
    assert result == dict(n=72, digit=72, position=0 if kind in ("code", "order") else 72)


def test_published_answers_against_the_options_as_printed():
    """Decode the winning digit without using the grader's digit-to-value map."""
    import json

    rows, report = menus.verify(TABLE, menus.DATA)
    primary = probe.verify(TABLE, probe.DATA)
    raw = iter(map(json.loads, (menus.DATA / "scores.jsonl").read_text(encoding="utf-8").splitlines()))
    totals = {layout: dict.fromkeys(menus.DESIGNS, 0) for layout in probe.FORMATS}
    for row, first, (original, target, entry) in zip(rows, primary, menus.baseline(TABLE), strict=True):
        assert row["scores"]["original"]["correct"] == first["rightDirect"]
        assert row["scores"]["original"]["answer"] == first["direct"]
        # Check the repeat, but keep the original measurement for scoring.
        if (target.report, target.plan) == ("signin", "P2"):
            assert next(raw)["rendered"] == rendered(original)
        for kind in menus.DESIGNS:
            req, _ = menus.design(original, kind)
            record = entry if kind == "original" else next(raw)
            assert record["rendered"] == rendered(req)
            digit = str(record["scores"].index(max(record["scores"])) + 1)
            label = dict(displayed(req))[digit]
            assert label == probe.VALUES[row["scores"][kind]["answer"]]
            totals[row["layout"]][kind] += label == probe.VALUES[TABLE.value(target)]
    assert next(raw, None) is None and len(rows) == 216
    assert report["repeats"]["n"] == 12
    for kind, delta in report["inlineVsHeader"].items():
        assert totals["inline"][kind] - totals["header"][kind] == delta["fixed"] - delta["lost"]
        for layout, counts in totals.items():
            info = report[layout][kind]
            assert info["correct"] == counts[kind]
            assert info["columnMatches"]["n"] == 72
            assert report[layout]["robust"] <= counts[kind] <= info["upper"]
            assert info["lower"] <= counts[kind]
            if kind != "original":
                pair = info["vsOriginal"]
                assert counts[kind] - counts["original"] == pair["fixed"] - pair["lost"]
                assert pair["fixed"] + pair["lost"] <= pair["changed"] <= 108


@pytest.mark.parametrize("file", ("receipt.json", "summary.json", "scores.jsonl"))
def test_altered_menu_archive_is_rejected(tmp_path, file):
    import shutil

    for name in ("receipt.json", "summary.json", "scores.jsonl"):
        shutil.copyfile(menus.DATA / name, tmp_path / name)
    (tmp_path / file).write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        menus.verify(TABLE, tmp_path)
