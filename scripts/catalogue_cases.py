"""Scorer-side fixtures. The policies never receive a fixture ID or an answer key."""
from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import re

from evidence_gate.data import TOPICS, digest
from evidence_gate.temporal import temporal_view


ROOT = Path(__file__).resolve().parents[1]
PLANS = ("Starter", "Team", "Business")
PRODUCTS = (
    "Elm", "Larch", "Walnut", "Pear", "Plum", "Oak", "Holly", "Pine", "Beech",
    "Alder", "Ash", "Lime", "Yew", "Chestnut", "Spruce", "Rowan", "Fir", "Cedar",
)
VARIANTS = ("single", "same", "split", "other_topic", "other_product", "other_plan",
            "missing", "five_same", "five_split")
DAYS = (7, 14, 21, 30, 45, 60, 90, 120, 180)


def designed():
    """18 products, paired changes to a 16-document snapshot per product.

    The answer key is assigned by record roles. Neither the lexical search
    nor the new policy parser is used to build it. ID order and file order
    are fixed before the interventions and are independent of label assignment.
    """
    cases = []
    for i, name in enumerate(PRODUCTS):
        group = f"{name}-{i+810}"
        also = group + "0"  # prefix match is insufficient
        plan, other = PLANS[i % 3], PLANS[(i + 1) % 3]
        topic, away = (i // 3) % 3, (i // 3 + 1) % 3
        prompt = f"For {group} on the {plan} plan, how many days is the {TOPICS[topic][2]} period?"
        days, alt = DAYS[(i * 5) % 9], DAYS[(i * 5 + 4) % 9]
        ids = sorted(range(100, 1000), key=lambda n: digest([group, "id", n]))[:16]
        order = sorted(range(16), key=lambda n: digest([group, "order", n]))
        today = date(2028, 2, 29) + timedelta(days=37 * i)

        def doc(index, *, product=group, tier=plan, subject=topic, value=days,
                start=-80, end=80, source="official"):
            return {
                "id": f"doc-{ids[index]}", "source": source,
                "valid_from": (today + timedelta(days=start)).isoformat(),
                "valid_until": (today + timedelta(days=end)).isoformat(),
                "text": f"On {product}'s {tier} plan, {TOPICS[subject][1]} {value} days.",
            }

        for variant in VARIANTS:
            # The first five positions form the policy family. Unrelated
            # records fill the same positions in every counterfactual.
            documents = [
                doc(0, start=0), doc(1, value=alt, end=0),
                doc(2, end=0), doc(3, value=alt, start=1), doc(4, tier=other, value=alt),
                doc(5, source="community", value=alt),
                doc(6, value=alt, end=-8), doc(7, start=1),
                doc(8, product=also, value=alt), doc(9, product=also, tier=other),
                doc(10, tier=other), doc(11, tier=other, value=alt),
                doc(12, subject=away), doc(13, subject=away, value=alt),
                doc(14, subject=(away + 1) % 3), doc(15, tier=other, subject=away),
            ]
            expected = {0: days}
            if variant in ("same", "split"):
                second = days if variant == "same" else alt
                documents[1] = doc(1, value=second)
                expected[1] = second
            elif variant == "other_topic":
                documents[1] = doc(1, subject=away, value=alt)
            elif variant == "other_product":
                documents[1] = doc(1, product=also, value=alt)
            elif variant == "other_plan":
                documents[1] = doc(1, tier=other, value=alt)
            elif variant == "missing":
                documents[0] = doc(0, end=0)
                expected = {}
            elif variant in ("five_same", "five_split"):
                for j in range(1, 5):
                    expected[j] = alt if j == 4 and variant == "five_split" else days
                    documents[j] = doc(j, value=expected[j])

            cases.append({
                "id": f"{group}/{variant}", "question": prompt, "as_of": today.isoformat(),
                "documents": [documents[j] for j in order],
                "applicable": {documents[j]["id"]: value for j, value in expected.items()},
            })
    return cases


def snapshot(case):
    return {"question": case["question"], "as_of": case["as_of"],
            "documents": case["documents"], "budget": 0}


def audit(cases, expected_products):
    """Structural checks only. Applicability itself comes from the separate key."""
    seen_ids, seen_inputs, products = set(), set(), set()
    for case in cases:
        if set(case) != {"id", "question", "as_of", "documents", "applicable"}:
            raise ValueError("Unexpected fields")
        obs = snapshot(case)
        if case["id"] in seen_ids or digest(obs) in seen_inputs:
            raise ValueError("Duplicate ID or public snapshot")
        seen_ids.add(case["id"])
        seen_inputs.add(digest(obs))
        match = re.fullmatch(r"For ([A-Za-z]+-[0-9]+) on the (Starter|Team|Business) plan, "
                             r"how many days is the (audit-log retention|deleted-file recovery|backup retention) period\?",
                             case["question"])
        if not match:
            raise ValueError("Out-of-contract question")
        products.add(match[1].casefold())
        live = temporal_view(obs, "filter")
        valid = {d["id"]: d["text"] for d in live["documents"] if d["source"] == "official"}
        for key, value in case["applicable"].items():
            if (key not in valid or type(value) is not int or value <= 0 or
                    not re.search(rf"\b{value}\s+days?\b", valid[key], re.I)):
                raise ValueError(f"Missing official, current evidence for {case['id']}/{key}")
    if len(products) != expected_products:
        raise ValueError("Wrong product count")
    return products


def suites(path):
    controls = designed()
    challenge = json.loads(Path(path).read_text(encoding="utf-8"))
    a = audit(controls, len(PRODUCTS))
    b = audit(challenge, 36)
    if len(challenge) != 36 or a & b:
        raise ValueError("The two suites require distinct products")
    return {"controls": controls, "transfer": challenge}
