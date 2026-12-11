"""HTTP integration tests for alarm endpoints and cross-window idempotency conflicts."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from typing import Any

from outrigger_span_r.http_api import create_http_server


def _http_json(url: str, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _candidate(pad: str, ts: int, *, shard: str, min_bearing: float) -> dict[str, Any]:
    return {
        "incident_id": "INC-H", "truck_unit": "LADDER-1", "brigade_id": "b",
        "pad_config_id": pad, "survey_ts_ms": ts, "rule_version": "fire-span-v2",
        "shard_id": shard, "slope_deg": 1.0, "wind_moment_knm": 30.0,
        "nominal_span_m": 5.2,
        "jack_slots": [
            {"slot_id": "FL", "active": True, "bearing_kpa": min_bearing, "extension_m": 2.4},
            {"slot_id": "FR", "active": True, "bearing_kpa": min_bearing - 4, "extension_m": 2.4},
        ],
    }


class TestAlarmAndScopeHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)

    def test_cross_window_idempotency_key_returns_409(self) -> None:
        body = {
            "rule_version": "fire-span-v2",
            "idempotency_key": "scope-http-1",
            "window": {"start_ms": 1000, "end_ms": 9000},
            "candidates": [_candidate("CFG-1", 2000, shard="shard-ok", min_bearing=240.0)],
        }
        code1, _ = _http_json(f"{self.base}/ladder/outriggers/rank", "POST", body)
        self.assertEqual(code1, 200)

        collision = dict(body)
        collision["window"] = {"start_ms": 20000, "end_ms": 29000}
        collision["candidates"] = [_candidate("CFG-2", 21000, shard="shard-ok", min_bearing=245.0)]
        code2, err = _http_json(f"{self.base}/ladder/outriggers/rank", "POST", collision)
        self.assertEqual(code2, 409)
        self.assertEqual(err["code"], "idempotency_scope_conflict")

    def test_alarm_opens_is_listed_and_can_be_cleared(self) -> None:
        body = {
            "rule_version": "fire-span-v2",
            "idempotency_key": "alarm-http-1",
            "window": {"start_ms": 1000, "end_ms": 9000},
            "candidates": [_candidate("CFG-CAVITY", 2000, shard="shard-harbor", min_bearing=12.0)],
        }
        code, res = _http_json(f"{self.base}/ladder/outriggers/rank", "POST", body)
        self.assertEqual(code, 200)
        self.assertIn("shard-harbor", res["open_alarm_shards"])
        self.assertEqual(res["held_vetoed_count"], 1)
        self.assertEqual(res["ranked_candidates"], [])

        code, listed = _http_json(f"{self.base}/ladder/alarms?status=open")
        self.assertEqual(code, 200)
        self.assertEqual([a["shard_id"] for a in listed["alarms"]], ["shard-harbor"])

        code, cleared = _http_json(
            f"{self.base}/ladder/alarms/clear",
            "POST",
            {"shard_id": "shard-harbor", "reason": "onsite_inspection"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(cleared["status"], "cleared")

        code, empty = _http_json(f"{self.base}/ladder/alarms?status=open")
        self.assertEqual(code, 200)
        self.assertEqual(empty["alarms"], [])

    def test_clear_unknown_alarm_returns_404(self) -> None:
        code, err = _http_json(
            f"{self.base}/ladder/alarms/clear",
            "POST",
            {"shard_id": "shard-never", "reason": "nope"},
        )
        self.assertEqual(code, 404)
        self.assertEqual(err["code"], "not_found")

    def test_routes_catalog_advertises_alarm_endpoints(self) -> None:
        code, routes = _http_json(f"{self.base}/routes")
        self.assertEqual(code, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/ladder/alarms", paths)
        self.assertIn("/ladder/alarms/clear", paths)


if __name__ == "__main__":
    unittest.main()
