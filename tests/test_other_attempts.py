"""Keep the team's two additional attempts separate from the nine scoring rows."""
import json
import re
from decimal import Decimal
from pathlib import Path


def test_other_attempts_do_not_change_team_total():
    official = Path(__file__).resolve().parents[1] / "official"
    ledger = json.loads((official / "results.json").read_text(), parse_float=Decimal)
    others = json.loads((official / "other_attempts.json").read_text(), parse_float=Decimal)
    pad, pillar = others
    common = {"operator", "task", "accepted", "score", "attempts", "alarms"}
    assert set(pad) == common
    assert set(pillar) == common | {
        "images", "actions", "meter_s", "opened_to_verdict_s", "controller", "trace_sha256"
    }
    assert (pad["operator"], pad["task"], pad["score"]) == ("Sven", "pad-crack", Decimal("977.24"))
    assert (pillar["operator"], pillar["task"], pillar["score"]) == ("agent-2", "cone-angle", 0)
    assert pad["accepted"] is True and pillar["accepted"] is False
    assert pillar["controller"] == "0a0cf7e"
    assert (pillar["images"], pillar["actions"]) == (22, 24)
    assert 0 < pillar["meter_s"] < pillar["opened_to_verdict_s"]
    assert re.fullmatch("[0-9a-f]{64}", pillar["trace_sha256"])

    counted = {row["task"]: row["score"] for row in ledger["tasks"]}
    for row in others:
        assert row["attempts"] == 1 and row["alarms"] == 0
        assert row["score"] < counted[row["task"]]
    assert sum(counted.values()) == ledger["totals"]["score"] == Decimal("8936.92")
    assert ledger["totals"]["attempts"] == len(counted) == 9
