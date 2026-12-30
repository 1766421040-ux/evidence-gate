"""Generate a portable replay, with data separated from the presentation."""
from __future__ import annotations

import argparse
from pathlib import Path

from catalogue_cases import suites
from evidence_gate.catalogue import review_catalogue
from evidence_gate.data import canonical
from evidence_gate.witness_policy import PolicyIndex
from evidence_gate.witness_zones import ZoneIndex
from witness_probe import HERE, ROOT, TRANSFER, rebuild, zone_orders, zone_questions
import json


def pack_policies(rows):
    for item in rows:
        view = {"documents": item["documents"], "budget": 0,
                "as_of": item["as_of"], "question": item["question"]}
        review = review_catalogue(view)
        orders = {}
        for indexed in (False, True):
            index = PolicyIndex(item["documents"], item["id"], index_scope=indexed)
            manifest, _ = index.query(item["question"], item["as_of"])
            orders["scope" if indexed else "date"] = manifest.ids
        docs = {d["id"]: [d["text"], d["source"], d["valid_from"], d["valid_until"],
                          review.status[d["id"]]] for d in item["documents"]}
        yield {"key": item["id"], "day": item["as_of"], "question": item["question"],
               "docs": docs, "orders": orders, "values": review.readings,
               "unknown": sorted(k for k, status in review.status.items() if status.startswith("unclear")),
               "gold": item["applicable"]}


def pack_zones(data):
    store = ZoneIndex(data)
    try:
        for t, abbr, gold in zone_questions(data):
            manifest, headers, fetch = store.query(t, abbr)
            actual = {r.key: r.value for r in fetch(manifest.ids).rows}
            if actual != gold:
                raise ValueError("Bad export: zone reading and source differ")
            yield {"key": abbr, "day": t[:10], "orders": zone_orders(headers),
                   "values": actual, "unknown": [], "longitudes": headers}
    finally:
        store.close()


def render():
    report = rebuild()
    if canonical(report) != canonical(json.loads((HERE / "summary.json").read_text())):
        raise ValueError("Verify the source summary before exporting")
    data = {"zones": list(pack_zones(json.loads((HERE / "zones.json").read_text()))),
            **{name: list(pack_policies(rows)) for name, rows in suites(TRANSFER).items()}}
    script = ROOT / "scripts"
    payload = canonical(data).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return ((script / "witness_template.html").read_text()
            .replace("__ENGINE__", (script / "witness_replay.js").read_text())
            .replace("__PAYLOAD__", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Write a new standalone HTML file. Default: compare with docs.")
    args = p.parse_args()
    page = render().encode("utf-8")
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(page)
    elif (ROOT / "docs/witness.html").read_bytes() != page:
        p.error("The checked-in replay is stale")
    print(f"Verified the source report and {len(page)} bytes of HTML.")
