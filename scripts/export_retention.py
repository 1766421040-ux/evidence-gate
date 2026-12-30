"""Export the checked-in retention run as one self-contained page."""
import argparse
import json
from pathlib import Path

from retention import DATA, Table, questions, read, summary, verify


def render():
    facts = read(DATA / "facts.json")
    table = Table.from_facts(facts)
    rows = verify(table, DATA)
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
    payload = {"facts": facts, "rows": rows, "summary": summary(rows),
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
