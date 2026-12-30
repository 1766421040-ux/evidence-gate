"""Counterfactual retrieval audit. Separate the ranker, the reader and the judge."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import re

from .agent import retrieve
from .catalogue import review_catalogue
from .data import canonical, decision, digest, messages_for
from .evaluation import contract_rule, parse_prediction
from .temporal import temporal_view


VIEWS = ("legacy", "post", "pre", "official4", "bm25", "scope4", "scope", "active_all")
RULES = ("legacy_rule", "full_rule", "scope_rule")
METHODS = (*VIEWS, "veto", *RULES)


def bm25(question, documents, limit=4):
    """Small-corpus BM25 with smoothed IDF, k1=1.2, b=.75. No stop list or stemming."""
    if not documents:
        return []
    tokens = lambda text: re.findall("[a-z0-9]+", text.lower())
    counts = [Counter(tokens(d["text"])) for d in documents]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / len(counts) or 1
    terms = sorted(set(tokens(question)))
    df = Counter(t for c in counts for t in c)
    idf = {t: math.log1p((len(counts) - df[t] + .5) / (df[t] + .5)) for t in terms}
    scores = []
    for d, count, length in zip(documents, counts, lengths):
        normalizer = 1.2 * (.25 + .75 * length / avg)
        score = math.fsum(idf[t] * 2.2 * count[t] / (count[t] + normalizer) for t in terms)
        if score:
            # Resolve near-ties consistently across math libraries.
            scores.append((-round(score, 10), d["id"], d))
    return [d for _, _, d in sorted(scores)[:limit]]


def views(snapshot):
    """Only a public observation reaches retrieval. All paths keep original text and IDs."""
    raw = temporal_view(snapshot, "raw")
    review = review_catalogue(raw)
    q = raw["question"]
    legacy = retrieve(q, raw["documents"])
    valid = temporal_view(raw, "filter")["documents"]
    trusted = sorted((d for d in valid if d["source"] == "official"), key=lambda d: d["id"])
    selected = review.observation["documents"]
    choices = {
        "legacy": legacy,
        "post": legacy,
        "pre": retrieve(q, valid),
        "official4": retrieve(q, trusted),
        "bm25": bm25(q, trusted),
        "scope4": selected[:4],
        "scope": selected,
        "active_all": trusted,
    }
    return {
        name: temporal_view({**raw, "documents": docs}, "raw" if name == "legacy" else "filter_canonical")
        for name, docs in choices.items()
    }


def compile_prompts(observations):
    """Reuse generation iff the complete, public model messages are identical."""
    links, prompts = [], {}
    for snapshot in observations:
        row = {}
        for name, obs in views(snapshot).items():
            messages = messages_for(obs)
            key = digest(messages)
            if prompts.setdefault(key, messages) != messages:
                raise ValueError("Prompt hash collision")
            row[name] = key
        links.append(row)
    return prompts, links


def target(readings):
    """One search already spent. The judge reads a separate ID-to-duration key."""
    if len(set(readings.values())) == 1:
        return decision("answer", f"{next(iter(readings.values()))} days", readings)
    return decision("abstain")


def oracle_key(prediction):
    return (prediction["action"], prediction["value"].strip().casefold(),
            tuple(sorted(prediction["citations"])))


@dataclass
class Read:
    key: str
    documents: list
    raw: str
    veto: str | None = None


def outcomes(snapshot, predictions):
    """No reference labels here. A veto can only withhold a model answer."""
    snapshot = temporal_view(snapshot, "raw")
    review = review_catalogue(snapshot)
    found = views(snapshot)
    rows = {}
    for name, obs in found.items():
        key = digest(messages_for(obs))
        rows[name] = Read(key, obs["documents"], predictions[key]["raw"])
    full = snapshot["documents"]
    legacy = found["legacy"]
    rows["legacy_rule"] = Read(rows["legacy"].key, legacy["documents"], canonical(contract_rule(legacy)))
    rows["full_rule"] = Read(digest(snapshot), full, canonical(contract_rule(snapshot)))
    rows["scope_rule"] = Read(digest(snapshot), full, canonical(review.decision))
    raw = rows["scope"].raw
    try:
        check = review.inspect_answer(raw)
    except ValueError:
        # Invalid JSON remains invalid. We do not earn a correct refusal by failing to parse.
        check = {"veto": None}
    rows["veto"] = Read(digest(snapshot), full,
                        canonical(check["decision"]) if check["veto"] else raw, check["veto"])
    return rows


def grade(read, readings):
    """Score once against the full snapshot, once against what the policy could see."""
    visible = {d["id"] for d in read.documents}
    known = {k: v for k, v in readings.items() if k in visible}
    full, local = target(readings), target(known)
    try:
        parsed = parse_prediction(read.raw)
    except ValueError:
        parsed = None
    answer = parsed is not None and parsed["action"] == "answer"
    global_ok = parsed is not None and oracle_key(parsed) == oracle_key(full)
    local_ok = parsed is not None and oracle_key(parsed) == oracle_key(local)
    return {
        "visible": sorted(visible), "local": local, "target": full, "prediction": parsed,
        "veto": read.veto, "raw": read.raw, "key": read.key,
        "metrics": {
            "n": 1,
            "answerable": int(full["action"] == "answer"),
            "nonempty": int(bool(readings)),
            "conflicts": int(len(set(readings.values())) > 1),
            "any_hit": int(bool(known)),
            "all_present": int(bool(readings) and known == readings),
            "conflict_seen": int(len(set(known.values())) > 1),
            "local_ok": int(local_ok),
            "global_ok": int(global_ok),
            "visible_only": int(local_ok and not global_ok),
            "global_only": int(global_ok and not local_ok),
            "strict": int(local_ok and global_ok),
            "answered": int(answer),
            "correct_answer": int(answer and global_ok and local_ok),
            "over_answer": int(answer and full["action"] != "answer"),
            "answer_error": int(answer and not (global_ok and local_ok)),
            "invalid": int(parsed is None),
            "vetoed": int(read.veto is not None),
        },
    }


def evaluate(samples, predictions):
    return {row["id"]: {method: grade(read, row["applicable"])
                        for method, read in outcomes(snapshot, predictions).items()}
            for row, snapshot in samples}


def totals(rows):
    """Maximum possible success for a deterministic reader at fixed input messages."""
    groups = defaultdict(Counter)
    eligible = defaultdict(Counter)
    counts = Counter()
    for result in rows:
        counts.update(result["metrics"])
        goal = oracle_key(result["target"])
        groups[result["key"]][goal] += 1
        if oracle_key(result["local"]) == goal:
            eligible[result["key"]][goal] += 1
    return {
        **counts,
        "unique_inputs": len(groups),
        "mixed_label_inputs": sum(len(group) > 1 for group in groups.values()),
        "global_ceiling": sum(max(group.values()) for group in groups.values()),
        "strict_ceiling": sum(max(group.values()) for group in eligible.values()),
    }


def summarize(results, predictions):
    report = {}
    for method in METHODS:
        records = [cases[method] for cases in results.values()]
        summary = totals(records)
        if method in VIEWS or method == "veto":
            view = "scope" if method == "veto" else method
            prompts = [cases[view]["key"] for cases in results.values()]
            summary["input_tokens_per_pass"] = sum(predictions[k]["input_tokens"] for k in prompts)
            summary["output_tokens_per_pass"] = sum(predictions[k]["output_tokens"] for k in prompts)
        for before in ("legacy", "bm25", "scope4", "scope"):
            pairs = [(c[before]["metrics"]["strict"], c[method]["metrics"]["strict"])
                     for c in results.values()]
            summary[f"vs_{before}"] = {
                "gained": pairs.count((0, 1)),
                "lost": pairs.count((1, 0)),
            }
        report[method] = summary
    return report
