from __future__ import annotations

import unittest

from pan_cryst_align.tow_intake.contracts import IntakeWindow, TowSample
from pan_cryst_align.tow_intake.service import (
    TowIntakeService,
    build_canonical_key,
    format_canonical_key,
)


def _sample(
    sample_id: str,
    ts: int = 1000,
    zone: str = "zone-steam-hp",
    spinneret: str = "spn-01",
    weight: float = 1.0,
    is_padding: bool = False,
    features: dict[str, float | None] | None = None,
) -> TowSample:
    feats = features if features is not None else {
        "steam_temp_c": 175.0,
        "steam_pressure_kpa": 320.0,
        "draw_ratio": 5.2,
        "residence_sec": 30.0,
        "tow_denier": 1.5,
        "moisture_pct": 8.0,
    }
    return TowSample(
        sample_id=sample_id,
        line_id="line-A",
        zone_id=zone,
        spinneret_id=spinneret,
        timestamp_ms=ts,
        features=feats,
        crystallinity_pct=56.0,
        sample_weight=weight,
        is_padding=is_padding,
    )


class TestTowIntakeService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TowIntakeService()

    def test_window_clipping_and_zone_filter(self) -> None:
        samples = [
            _sample("s-before", ts=500, zone="zone-preheat"),
            _sample("s-inside", ts=1500, zone="zone-steam-hp"),
            _sample("s-wrong-zone", ts=1600, zone="zone-relax"),
            _sample("s-after", ts=2500, zone="zone-steam-hp"),
        ]
        win = IntakeWindow(start_ms=1000, end_ms=2000, allowed_zones=("zone-steam-hp",))
        res = self.svc.ingest(samples, window=win, batch_size=4)
        self.assertEqual(res.valid_records, 1)
        self.assertEqual(res.window_clipped, 3)
        self.assertEqual(res.shards[0].active_records()[0].sample.sample_id, "s-inside")

    def test_padding_slots_and_zero_weight_masked_without_changing_digest(self) -> None:
        base = [_sample("s-1", ts=1000), _sample("s-2", ts=1010)]
        padded = base + [
            _sample("PAD_001", ts=1005, is_padding=False),
            _sample("s-pad-flag", ts=1006, is_padding=True),
            _sample("s-zero-w", ts=1007, weight=0.0),
        ]
        clean_res = self.svc.ingest(base, batch_size=10)
        pad_res = self.svc.ingest(padded, batch_size=10)
        self.assertEqual(pad_res.valid_records, 2)
        self.assertEqual(pad_res.padding_masked, 3)
        self.assertEqual(clean_res.shards[0].canonical_digest, pad_res.shards[0].canonical_digest)

    def test_empty_zone_and_all_none_features_masked(self) -> None:
        samples = [
            _sample("s-valid", ts=1000),
            _sample("s-blank-zone", ts=1001, zone=""),
            _sample("s-idle-zone", ts=1002, zone="IDLE"),
            _sample("s-no-feat", ts=1003, features={}),
        ]
        res = self.svc.ingest(samples, batch_size=8)
        self.assertEqual(res.valid_records, 1)
        self.assertEqual(res.empty_zone_masked, 3)

    def test_canonical_sorting_is_order_invariant(self) -> None:
        s1 = _sample("s-a", ts=2000, zone="zone-preheat")
        s2 = _sample("s-b", ts=1000, zone="zone-preheat")
        s3 = _sample("s-c", ts=1500, zone="zone-steam-hp")
        res_a = self.svc.ingest([s1, s2, s3], batch_size=10)
        res_b = self.svc.ingest([s3, s1, s2], batch_size=10)
        self.assertEqual(res_a.canonical_order_keys, res_b.canonical_order_keys)
        self.assertEqual(
            format_canonical_key(build_canonical_key(s2)),
            res_a.canonical_order_keys[0],
        )

    def test_duplicate_sample_id_deduplicated_deterministically(self) -> None:
        samples = [
            _sample("dup-1", ts=1000, spinneret="spn-02"),
            _sample("dup-1", ts=1000, spinneret="spn-01"),
            _sample("uniq-2", ts=1005),
        ]
        res = self.svc.ingest(samples, batch_size=8)
        self.assertEqual(res.valid_records, 2)
        self.assertEqual(res.duplicate_dropped, 1)
        kept = [rec.sample for rec in res.all_records() if rec.active and rec.sample.sample_id == "dup-1"]
        self.assertEqual(kept[0].spinneret_id, "spn-01")

    def test_shard_count_and_payload_parsing(self) -> None:
        raw = [
            {
                "sample_id": f"raw-{i}",
                "line_id": "line-B",
                "zone_id": "zone-steam-hp",
                "spinneret_id": "spn-02",
                "timestamp_ms": 2000 + i,
                "steam_temp_c": 180.0 + i,
                "steam_pressure_kpa": 340.0 + i,
                "draw_ratio": 5.0,
                "residence_sec": 25.0,
                "tow_denier": 1.6,
                "moisture_pct": 8.5,
                "crystallinity_pct": 55.0 + i,
            }
            for i in range(7)
        ]
        parsed = self.svc.parse_samples(raw)
        res = self.svc.ingest(parsed, shard_count=3)
        self.assertEqual(len(res.shards), 3)
        self.assertEqual(sum(sh.valid_count for sh in res.shards), 7)
        with self.assertRaises(ValueError):
            self.svc.partition_micro_batches(res.all_records(), batch_size=0)


if __name__ == "__main__":
    unittest.main()
