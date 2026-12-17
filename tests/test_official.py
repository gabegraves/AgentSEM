"""Check the public score ledger without needing any official observations."""
import json
import re
from decimal import Decimal
from pathlib import Path

from agentsem.replay import NAMES


def test_official_ledger():
    path = Path(__file__).resolve().parents[1] / "official" / "results.json"
    data = json.loads(path.read_text(), parse_float=Decimal)
    assert set(data) == {"tasks", "totals"}
    rows = data["tasks"]
    assert len(rows) == 9 and {r["task"] for r in rows} == set(NAMES)
    counts = {"attempts", "alarms", "images", "actions"}
    metrics = counts | {"score", "meter_s", "opened_to_verdict_s"}
    fields = metrics | {
        "task", "controller", "error_min", "error_max", "error_unit", "trace_sha256"
    }
    for row in rows:
        assert set(row) == fields
        assert row["controller"] == ("b1871cf" if row["task"] == "cone-angle" else "2aa77a3")
        assert re.fullmatch("[0-9a-f]{64}", row["trace_sha256"])
        assert row["error_unit"] in {"percent", "nm"}
        assert 0 <= row["error_min"] <= row["error_max"]
        assert all(type(row[k]) is int and row[k] >= 0 for k in counts)
        assert row["attempts"] == 1 and row["alarms"] == 0
        assert 0 < row["score"] <= 1000
        assert 0 < row["meter_s"] <= row["opened_to_verdict_s"]
    assert set(data["totals"]) == metrics
    for key in metrics:
        assert data["totals"][key] == sum(row[key] for row in rows)
    assert data["totals"]["score"] == Decimal("8936.92")
