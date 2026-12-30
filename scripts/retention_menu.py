"""Vary the order and numeric labels of the six answers, keeping the table fixed."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import retention as base

DATA = base.DATA / "menus"
DESIGNS = ("original", "order", "code", "both")
CHECK = ("signin", "P2")


def design(request, kind):
    """Map model tokens back to semantic values independently of printed position."""
    if kind not in DESIGNS or request["labels"] != base.DIGITS:
        raise ValueError("expected a value question and a known menu")
    prefix, original = request["text"].rsplit("\n", 1)
    pairs = list(zip(base.DIGITS, base.VALUES, strict=True))

    def render(items):
        return " / ".join(f"{number} = {base.VALUES[value]}" for number, value in items)

    if original != render(pairs):
        raise ValueError("unexpected original menu")
    if kind in ("code", "both"):
        pairs = [(str(7 - int(number)), value) for number, value in pairs]
    if kind in ("order", "both"):
        pairs.reverse()
    key = request["key"] if kind == "original" else f"{request['key']}-{kind}"
    return {**request, "key": key, "text": prefix + "\n" + render(pairs)}, dict(pairs)


def baseline(table):
    base.verify(table, base.DATA)
    with (base.DATA / "scores.jsonl").open(encoding="utf-8") as stream:
        for (request, target, _), record in zip(base.questions(table), map(json.loads, stream), strict=True):
            if request["labels"] == base.DIGITS:
                yield request, target, record


def additions(target):
    if (target.report, target.plan) == CHECK:
        yield "original"
    yield from DESIGNS[1:]


def fixed():
    return {
        "baseline": base.digest(base.DATA / "receipt.json"),
        "protocol": base.digest(base.DATA / "menu-plan.md"),
        "program": base.digest(Path(__file__)),
    }


def grade(req, menu, record, expected):
    digit = base.choice(record, req)
    # This is the exact template for these non-thinking two-turn prompts.
    prompt = (f"<|im_start|>system\n{req['system']}<|im_end|>\n"
              f"<|im_start|>user\n{req['text']}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if record["rendered"] != sha256(prompt.encode()).hexdigest():
        raise ValueError("different chat template")
    scores = record["scores"]
    best = max(scores)
    tied = [menu[k] for k, v in zip(base.DIGITS, scores, strict=True) if v == best]
    return {
        "digit": digit, "answer": menu[digit], "correct": menu[digit] == expected,
        "originalGold": tuple(base.VALUES).index(expected) + 1,
        "tied": len(tied) > 1, "lower": tied == [expected], "upper": expected in tied,
        "outside": not record["inMenu"], "tokens": record["tokens"],
    }


def replay(table, stream):
    rows, drift = [], Counter()
    records = iter(stream)
    for request, target, original in baseline(table):
        expected = table.value(target)
        order, layout, *_ = request["key"].rsplit("-", 4)
        inputs, menu = design(request, "original")
        results = {"original": grade(inputs, menu, original, expected)}
        for kind in additions(target):
            entry = next(records, None)
            if entry is None:
                raise ValueError("incomplete menu run")
            inputs, menu = design(request, kind)
            row = grade(inputs, menu, entry, expected)
            if kind == "original":
                drift["n"] += 1
                drift["scoreChanges"] += entry["scores"] != original["scores"]
                drift["choiceChanges"] += results[kind]["digit"] != row["digit"]
                drift["outsideChanges"] += entry["inMenu"] != original["inMenu"]
                drift["tokenChanges"] += entry["tokens"] != original["tokens"]
            else:
                results[kind] = row
        rows.append({"order": order, "layout": layout, "report": target.report,
                     "plan": target.plan, "expected": expected, "scores": results})
    if next(records, None) is not None:
        raise ValueError("extra menu result")
    return rows, dict(drift)


def flips(pairs):
    fixed = lost = changed = 0
    for before, after in pairs:
        fixed += after["correct"] and not before["correct"]
        lost += before["correct"] and not after["correct"]
        changed += before["answer"] != after["answer"]
    return {"fixed": fixed, "lost": lost, "changed": changed}


def column_matches(scores, kind):
    """Hold the questions fixed while separating printed digits from positions."""
    count = Counter(n=0, digit=0, position=0)
    for (order, _, plan), choices in scores.items():
        column = order.split("-").index(plan) + 1
        answer = choices[kind]
        gold = answer["originalGold"]
        if gold in (column, 7 - column):
            continue
        selected = int(answer["digit"])
        position = 7 - selected if kind in ("order", "code") else selected
        count.update(n=1, digit=int(selected == column), position=int(position == column))
    return dict(count)


def summarize(rows, drift):
    report = {"repeats": drift}
    grouped = {}
    for layout in base.FORMATS:
        scores = {
            (r["order"], r["report"], r["plan"]): r["scores"] for r in rows if r["layout"] == layout
        }
        if len(scores) != 108:
            raise ValueError("missing table positions")
        grouped[layout] = scores
        result = {}
        for kind in DESIGNS:
            counts = {
                field: sum(d[kind][field] for d in scores.values())
                for field in ("correct", "lower", "upper", "tied", "outside", "tokens")
            }
            if kind != "original":
                counts["vsOriginal"] = flips((d["original"], d[kind]) for d in scores.values())
            counts["columnMatches"] = column_matches(scores, kind)
            result[kind] = counts
        result["stable"] = sum(len({a["answer"] for a in d.values()}) == 1 for d in scores.values())
        result["robust"] = sum(all(a["correct"] for a in d.values()) for d in scores.values())
        report[layout] = result
    a, b = (grouped[k] for k in base.FORMATS)
    if a.keys() != b.keys():
        raise ValueError("unpaired questions")
    report["inlineVsHeader"] = {k: flips((a[q][k], b[q][k]) for q in a) for k in DESIGNS}
    return report


def verify(table, folder):
    file = folder / "scores.jsonl"
    if base.read(folder / "receipt.json") != {**fixed(), "scores": base.digest(file)}:
        raise ValueError("menu protocol or scores changed")
    with file.open(encoding="utf-8") as stream:
        rows, drift = replay(table, map(json.loads, stream))
    summary = summarize(rows, drift)
    if (folder / "summary.json").read_text(encoding="utf-8") != base.json_text(summary):
        raise ValueError("menu summary changed")
    return rows, summary


def run(table, folder, model):
    from retention_mlx import local

    lock = fixed()
    requests = [
        design(req, kind)[0] for req, target, _ in baseline(table) for kind in additions(target)
    ]
    if folder.exists():
        raise FileExistsError(folder)
    scorer = local(model, base.read(base.DATA / "model.json"))
    folder.mkdir(parents=True)
    file = folder / "scores.jsonl"
    with file.open("x", encoding="utf-8") as stream:
        for i, req in enumerate(requests, 1):
            row = {"key": req["key"], "question": base.prompt_hash(req), **scorer(req)}
            base.choice(row, req)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
            if i % 55 == 0:
                print(f"{i} of {len(requests)}", flush=True)
    with file.open(encoding="utf-8") as stream:
        result = summarize(*replay(table, map(json.loads, stream)))
    if lock != fixed():
        raise ValueError("menu protocol changed during run")
    (folder / "summary.json").write_text(base.json_text(result), encoding="utf-8")
    receipt = {**lock, "scores": base.digest(file)}
    (folder / "receipt.json").write_text(base.json_text(receipt), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("protocol")
    start = commands.add_parser("run")
    start.add_argument("--model", type=Path, required=True)
    start.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("verify")
    check.add_argument("--folder", type=Path, default=DATA)
    check.add_argument("--case", choices=base.REPORTS)
    check.add_argument("--plan", choices=("Free", "P1", "P2"))
    args = parser.parse_args()
    table = base.Table.from_facts(base.read(base.DATA / "facts.json"))
    if args.action == "protocol":
        count = sum(1 for _, target, _ in baseline(table) for _ in additions(target))
        print(base.json_text({"new": count, **fixed()}))
        return
    if args.action == "run":
        run(table, args.output, args.model)
        print(base.json_text(verify(table, args.output)[1]))
        return
    rows, summary = verify(table, args.folder)
    if not args.case and not args.plan:
        print(base.json_text(summary))
        return
    for r in rows:
        if (args.case and args.case != r["report"]) or (args.plan and args.plan != r["plan"]):
            continue
        forms = [f"{k}={v['digit']}:{v['answer']}" for k, v in r["scores"].items()]
        print(r["report"], r["plan"], r["order"], r["layout"], r["expected"], *forms)


if __name__ == "__main__":
    main()
