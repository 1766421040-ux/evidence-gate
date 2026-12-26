"""Offline tests for the paired date challenge and its published model loader."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import date, timedelta
import importlib.util
import json
from pathlib import Path

import pytest

from evidence_gate.calendar_probe import audit_design, compile_prompts, generate, summarize
from evidence_gate.data import canonical, digest, messages_for
from evidence_gate.evaluation import contract_rule
from evidence_gate.hf_policy import _check_adapter_metadata
from evidence_gate.temporal import VIEWS, temporal_view
from evidence_gate.training import sha256_file

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe_cli", ROOT / "scripts/calendar_probe.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.fixture(scope="module")
def rows():
    return generate()


def test_new_entities_and_balanced_metadata(rows):
    assert generate() == rows
    assert len(rows) == 1344 and audit_design(rows) == 672
    assert Counter(r["target"]["action"] for r in rows) == {
        "answer": 672, "search": 288, "abstain": 288, "clarify": 96,
    }
    entities = {r["group_id"] for r in rows}
    assert len(entities) == 12
    for folder in ("main", "v2", "v3", "v31"):
        for split in ("train", "dev", "test"):
            text = (ROOT / "data" / folder / f"{split}.jsonl").read_text(encoding="utf-8")
            assert not any(entity in text for entity in entities)
    for view in VIEWS:
        buckets = defaultdict(Counter)
        for row in rows:
            obs = temporal_view(row["observation"], view)
            # Even the active document count must not identify when to answer.
            token = (obs["as_of"], row["wording"], obs["budget"],
                     tuple((d["id"], d["source"], d["valid_from"], d["valid_until"]) for d in obs["documents"]))
            buckets[token][row["target"]["action"] == "answer"] += 1
        assert all(c[True] == c[False] > 0 for c in buckets.values())
    with pytest.raises(ValueError, match="not paired"):
        audit_design(rows[:-1])


def test_dates_and_questions_are_paired_interventions(rows):
    groups = defaultdict(dict)
    for row in rows:
        identity = row["group_id"], row["interval"], row["state"], row["observation"]["budget"]
        groups[identity][row["calendar"], row["wording"]] = row
    assert len(groups) == 12 * 14 * 2
    for group in groups.values():
        assert len(group) == 4
        for row in group.values():
            assert row["target"] == group["control", "original"]["target"]
        for calendar in ("control", "edge"):
            orig, new = (dict(group[calendar, wording]["observation"]) for wording in ("original", "reworded"))
            assert orig.pop("question") != new.pop("question")
            assert orig == new
        before, after = (group[k, "original"]["observation"] for k in ("control", "edge"))
        start, edge = (date.fromisoformat(obs["as_of"]) for obs in (before, after))
        assert start.day == 15 and start.month == edge.month
        assert (edge + timedelta(days=1)).day == 1
        for a, b in zip(before["documents"], after["documents"]):
            assert {k: a[k] for k in ("id", "source", "text")} == {k: b[k] for k in ("id", "source", "text")}
            for key in ("valid_from", "valid_until"):
                if a[key] is None:
                    assert b[key] is None
                else:
                    assert date.fromisoformat(b[key]) - date.fromisoformat(a[key]) == edge - start


def test_public_rule_preserves_historical_targets_across_date_views():
    """Cross-check projection semantics only. Do not score or select a model."""
    seen = 0
    for folder in ("main", "v2", "v3", "v31"):
        for split in ("train", "dev", "test"):
            with (ROOT / "data" / folder / f"{split}.jsonl").open(encoding="utf-8") as dataset:
                for line in dataset:
                    row = json.loads(line)
                    for mode in VIEWS:
                        assert contract_rule(temporal_view(row["observation"], mode)) == row["target"]
                    seen += 1
    assert seen == 10352


def test_public_projection_is_blind_to_labels_and_does_not_mutate(rows):
    source = copy.deepcopy(rows[:2])
    original = compile_prompts(source)
    for row in source:
        for item in (row, row["observation"], *row["observation"]["documents"]):
            item.update(target={"answer": "hidden"}, gold="hidden", split="hidden", variant="hidden")
    previous = copy.deepcopy(source)
    assert compile_prompts(source) == original
    assert source == previous
    assert "hidden" not in canonical(original)
    with pytest.raises(ValueError, match="Duplicate case"):
        compile_prompts([rows[0], rows[0]])


def test_strict_iso_half_open_and_open_horizons(rows):
    obs = copy.deepcopy(rows[0]["observation"])
    obs["as_of"] = "2028-02-29"
    a, b, c = obs["documents"]
    a.update(valid_from="2028-02-29")
    del a["valid_until"]
    b.update(valid_from="2027-07-07", valid_until="2028-02-29")
    c.update(valid_from="2028-03-01", valid_until="2029-01-01")
    raw = temporal_view(obs, "raw")
    assert raw["documents"][0]["valid_until"] is None
    active = temporal_view(obs, "filter")
    assert active["documents"] == raw["documents"][:1]
    assert temporal_view(obs, "filter_canonical") == temporal_view(active, "canonical")
    assert temporal_view(obs, "filter_canonical") == temporal_view(temporal_view(obs, "canonical"), "filter")
    for mode in VIEWS:
        assert contract_rule(temporal_view(obs, mode)) == contract_rule(raw)


@pytest.mark.parametrize("field,bad", [
    ("as_of", "20270228"), ("as_of", "2027-02-29"), ("valid_from", None),
    ("valid_until", "2027-01-01T23:59:59"), ("valid_until", ""), ("valid_until", "1900-01-01"),
    ("budget", True), ("text", {"gold": True}),
])
def test_invalid_metadata_blocks_all_views(rows, field, bad):
    obs = copy.deepcopy(rows[0]["observation"])
    item = obs if field in ("as_of", "budget") else obs["documents"][0]
    item[field] = bad
    for mode in VIEWS:
        with pytest.raises(ValueError):
            temporal_view(obs, mode)


def test_cache_identity_and_exact_replay(rows, tmp_path):
    prompts, links = compile_prompts(rows)
    assert len(prompts) == 2016
    assert [len({l[m] for l in links.values()}) for m in VIEWS] == [1344, 768, 384, 288]
    frequency = Counter(l["filter_canonical"] for l in links.values())
    assert Counter(frequency.values()) == {2: 96, 4: 96, 8: 96}
    expected = {}
    for row in rows:
        for mode, key in links[row["id"]].items():
            assert digest(messages_for(temporal_view(row["observation"], mode))) == key
            assert expected.setdefault(key, row["target"]) == row["target"]

    class FakePolicy:
        def predict_batch(self, batch):
            return [dict(raw=canonical(contract_rule(json.loads(msg[1]["content"]))),
                         input_tokens=46, output_tokens=13, hit_generation_limit=False) for msg in batch]

    path = tmp_path / "fake.jsonl"
    cli.predict(FakePolicy(), prompts, {"batch_size": 8}, path)
    records = cli.read_outputs(path, prompts)
    result = summarize(rows, links, records)
    assert all(v["correct"] == 1344 and v["strict_pairs"] == 672 for v in result.values())
    records[links[rows[0]["id"]]["raw"]]["raw"] = "{}"
    result = summarize(rows, links, records)
    assert result["raw"]["invalid"] == 1 and result["raw"]["strict_pairs"] == 671
    assert result["filter"]["vs_raw"]["fixed"] == [rows[0]["id"]]
    with pytest.raises(ValueError, match="coverage or order"):
        cli.read_outputs(path, list(prompts)[1:])
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0] + "\n" + lines[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate prediction"):
        cli.read_outputs(path, prompts)


@pytest.mark.parametrize("name", ["answer-only-lora", "evidence-lora", "evidence-v2-lora", "evidence-v31-lora"])
def test_real_release_bindings_without_model_download(name):
    path = ROOT / "artifacts" / name
    binding = cli.binding()
    identity = _check_adapter_metadata(path, binding["base_snapshot_sha256"], sha256_file(path / "adapter_model.safetensors"))
    assert identity["adapter_training_binding_verified"] is True
    if name == "evidence-v31-lora":
        assert identity["checkpoint_step"] == 2400


def test_checkpoint_only_record_cannot_replace_export_or_hide_tampering(tmp_path):
    adapter = tmp_path / "artifacts" / "published"
    full = tmp_path / "experiments" / "training" / "full"
    selected = full.with_name("selected")
    for directory in (adapter, full, selected):
        directory.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    disk = {p.name: sha256_file(p) for p in adapter.iterdir()}
    base = {"model_sha256": "base", "data_sha256": "data", "config_sha256": "config"}
    checkpoint = {"format": "evidence-gate-checkpoint-v1", "step": 22, "binding": base, "files": disk}
    (adapter / "checkpoint.json").write_text(canonical(checkpoint))
    log = full / "checkpoint-step-000022.json"
    log.write_text(canonical(checkpoint))
    weights = disk["adapter_model.safetensors"]
    full_summary = {"format": "evidence-gate-training-summary-v1", "optimizer_steps": 22, "binding": base,
                    "adapter_sha256": weights}
    (full / "summary.json").write_text(canonical(full_summary))
    (full / "artifact_manifest.json").write_text(canonical({log.name: sha256_file(log)}))

    def release():
        files = {p.relative_to(tmp_path).as_posix(): sha256_file(p)
                 for directory in (adapter, full, selected) for p in directory.iterdir()}
        (adapter.parent / "manifest.json").write_text(canonical({
            "format": "evidence-gate-release-manifest-v1", "files": files,
        }))
        return _check_adapter_metadata(adapter, "base", weights)

    with pytest.raises(ValueError, match="Missing matching"):
        release()
    (selected / "summary.json").write_text(canonical({"adapter_sha256": weights, "binding": base}))
    exported = selected / "artifact_manifest.json"
    exported.write_text(canonical({"adapter/adapter_config.json": "wrong"}))
    with pytest.raises(ValueError, match="adapter config"):
        release()
    # Neither the top-level checksums nor a matching final-step record
    # can replace an explicit weight binding in the selected export.
    for weight_entry in ({}, {"adapter/adapter_model.safetensors": "wrong"}):
        exported.write_text(canonical({"adapter/adapter_config.json": disk["adapter_config.json"], **weight_entry}))
        with pytest.raises(ValueError, match="adapter weights"):
            release()
    exported.write_text(canonical({f"adapter/{k}": v for k, v in disk.items()}))
    assert release()["adapter_training_binding_verified"] is True
    log.write_text("{}")
    with pytest.raises(ValueError, match="full training checkpoint"):
        release()


def test_read_only_export_escapes_raw_and_preserves_all_pairs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_calendar as exporter

    dest = tmp_path / "calendar.html"
    data = exporter.payload(cli.PUBLIC)
    assert len(data["cases"]) == 1344
    assert all(set(c["views"]) == set(VIEWS) for c in data["cases"])
    for mode in VIEWS:
        assert sum(c["views"][mode][2] for c in data["cases"]) == data["counts"][mode]["correct"]
    data["outputs"].append("</script><script>unsafe</script>")
    monkeypatch.setattr(exporter, "payload", lambda folder: data)
    exporter.export(cli.PUBLIC, dest)
    html = dest.read_text(encoding="utf-8")
    assert "</script><script>unsafe" not in html
    assert "__VERIFIED_DATA__" not in html
    stored = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(stored) == data
    with pytest.raises(FileExistsError):
        exporter.export(cli.PUBLIC, dest)


def test_calendar_repeat_preserves_inputs_and_release_evidence():
    from hashlib import sha256

    def original_hash(record):
        return sha256((json.dumps(record, indent=2) + "\n").encode("utf-8")).hexdigest()

    repeat = cli.read(cli.PUBLIC / "repeat.json")
    old, current = repeat["first_protocol"], cli.read(cli.PUBLIC / "protocol.json")
    first, published = repeat["first_receipt"], cli.read(cli.PUBLIC / "receipt.json")
    assert first["ended_utc"] < published["started_utc"]
    assert original_hash(first) == repeat["first_receipt_sha256"]
    assert original_hash(old) == first["sha256"]["protocol.json"]
    assert sha256_file(cli.PUBLIC / "receipt.json") == repeat["published_receipt_sha256"]
    old_sources, new_sources = old.pop("source_sha256"), current.pop("source_sha256")
    assert old == current and old["unique_messages"] == 2016
    assert set(old_sources) == set(new_sources)
    assert [p for p in old_sources if old_sources[p] != new_sources[p]] == [
        repeat["changed_protocol_source"]
    ] == ["src/evidence_gate/hf_policy.py"]
    for filename, field in (("predictions.jsonl", "predictions_byte_identical"), ("summary.json", "summary_byte_identical")):
        assert repeat[field] is True
        assert sha256_file(cli.PUBLIC / filename) == published["sha256"][filename] == first["sha256"][filename]
    assert repeat["changed_prediction_indexes"] == []
    assert repeat["matching_raw_outputs"] == repeat["unique_prompts_per_execution"] == 2016
