"""What a high score cannot rule out about the original training distribution."""
import importlib.util
from pathlib import Path

from evidence_gate.calendar_probe import generate
from evidence_gate.data import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("date_shortcut", ROOT / "scripts/date_shortcut.py")
shortcut = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shortcut)


def test_bad_rule_is_indistinguishable_on_training_and_development():
    for split, total in (("train", 1920), ("dev", 576)):
        result = shortcut.audit(read_jsonl(ROOT / "data/v31" / f"{split}.jsonl"))
        assert result["n"] == result["correct"] == total
        assert result["documents"] == 3 * total
        assert result["date_mismatches"] == 0


def test_bad_rule_breaks_on_two_specific_dates():
    result = shortcut.audit(generate())
    assert result["correct"] == 960 and result["n"] == 1344
    assert result["errors"] == {"starts_today": 192, "expired_far": 192}
    assert result["date_mismatches"] == 384
