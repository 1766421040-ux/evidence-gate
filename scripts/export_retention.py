"""Export the checked-in retention run as one self-contained page."""
import argparse
import json
from pathlib import Path

from retention import DATA, DIGITS, Table, questions, read, summary, verify
import retention_menu as menus


def render():
    facts = read(DATA / "facts.json")
    table = Table.from_facts(facts)
    rows = verify(table, DATA)
    comparisons, totals = menus.verify(table, menus.DATA)
    fields = ("order", "layout", "report", "plan", "expected")
    for row, trial in zip(rows, comparisons, strict=True):
        if (any(row[k] != trial[k] for k in fields)
                or trial["scores"]["original"]["answer"] != row["direct"]):
            raise ValueError("menu run does not match the original question")

    # Each of the twelve tables is shared by 36 requests. Keep the exact
    # question text without embedding hundreds of copies of the same table.
    blocks, endings = {}, {}
    for request, _, _ in questions(table):
        order, layout, report, plan, kind = request["key"].rsplit("-", 4)
        block, ending = request["text"].rsplit("\nReport:", 1)
        key = order + "-" + layout
        item = report + "-" + plan + "-" + kind
        if blocks.setdefault(key, block) != block or endings.setdefault(item, ending) != ending:
            raise ValueError("different prompts share a key")
    # The options are constant across questions. Preserve their printed order.
    value_req = next(q for q, _, _ in questions(table) if q["labels"] == DIGITS)
    options = {k: list(menus.design(value_req, k)[1].items()) for k in menus.DESIGNS}
    payload = {"options": options, "totals": totals,
               "choices": [trial["scores"] for trial in comparisons],
               "facts": facts, "rows": rows, "summary": summary(rows),
               "blocks": blocks, "endings": endings}
    template = (DATA / "viewer.html").read_text(encoding="utf-8")
    if template.count("@@PAYLOAD@@") != 1:
        raise ValueError("expected one data slot")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return template.replace("@@PAYLOAD@@", encoded.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    html = render()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(html)
    print(args.output)


if __name__ == "__main__":
    main()
