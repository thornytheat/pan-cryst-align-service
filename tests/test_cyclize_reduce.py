from __future__ import annotations

import random
import unittest

from pan_cryst_align.cyclize_reduce.service import CyclizeReduceService
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.steam_norm.service import SteamNormService
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService


def _build_norm_records(count: int = 24, rule_version: str = "steam-v1") -> tuple:
    intake = TowIntakeService()
    norm = SteamNormService()
    rng = random.Random(1401)
    samples = [
        TowSample(
            sample_id=f"r-{i:03d}",
            line_id="line-A",
            zone_id=f"zone-{i % 3}",
            spinneret_id=f"spn-{i % 4}",
            timestamp_ms=10000 + i * 100,
            features={
                "steam_temp_c": 165.0 + rng.uniform(-15.0, 15.0),
                "steam_pressure_kpa": 320.0 + rng.uniform(-40.0, 40.0),
                "draw_ratio": 5.0 + rng.uniform(-1.0, 1.5),
                "residence_sec": 26.0 + rng.uniform(-5.0, 5.0),
                "tow_denier": 1.5 + rng.uniform(-0.2, 0.2),
                "moisture_pct": 8.5 + rng.uniform(-1.0, 1.0),
            },
            crystallinity_pct=54.0 + rng.uniform(-6.0, 6.0),
            sample_weight=1.0 + 0.5 * (i % 3),
        )
        for i in range(count)
    ]
    masked = intake.ingest(samples, batch_size=count).all_records()
    return norm.fit_transform(masked, NormRuleSpec(rule_version=rule_version)).records


class TestCyclizeReduceService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CyclizeReduceService()

    def test_large_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        base = 1_000_000_000.0
        shifted = [base + d * 1e-4 for d in deltas]
        res_shifted = self.svc.reduce_scalar_offset_series(shifted)
        res_unshifted = self.svc.reduce_scalar_offset_series([d * 1e-4 for d in deltas])
        self.assertAlmostEqual(res_shifted.variance, res_unshifted.variance, places=16)
        self.assertAlmostEqual(res_shifted.std, res_unshifted.std, places=12)
        self.assertAlmostEqual(res_shifted.mean - base, 3.5e-4, places=7)

    def test_single_micro_merged_shuffled_sharded_five_way_equivalence(self) -> None:
        records = list(_build_norm_records(24))
        dim = 6
        rv = "steam-v1"

        single_shards = [self.svc.reduce_shard(f"s-{i}", [r], rv, dim) for i, r in enumerate(records)]
        st_single = self.svc.finalize_stats(self.svc.merge_moments(single_shards, "m-single"))

        micro_shards = [
            self.svc.reduce_shard(f"mb-{i}", records[i : i + 6], rv, dim)
            for i in range(0, len(records), 6)
        ]
        st_micro = self.svc.finalize_stats(self.svc.merge_moments(micro_shards, "m-micro"))

        st_merged = self.svc.finalize_stats(self.svc.reduce_shard("full", records, rv, dim))

        shuffled = list(records)
        random.Random(99).shuffle(shuffled)
        shuf_shards = [
            self.svc.reduce_shard(f"shf-{i}", shuffled[i : i + 5], rv, dim)
            for i in range(0, len(shuffled), 5)
        ]
        st_shuf = self.svc.finalize_stats(self.svc.merge_moments(list(reversed(shuf_shards)), "m-shf"))

        split_shards = [
            self.svc.reduce_shard(f"sp-{k}", records[k::4], rv, dim) for k in range(4)
        ]
        st_split = self.svc.finalize_stats(self.svc.merge_moments(split_shards, "m-split"))

        for other in (st_micro, st_merged, st_shuf, st_split):
            self.assertEqual(st_single.moments_digest, other.moments_digest)
            self.assertEqual(st_single.active_count, other.active_count)
            self.assertAlmostEqual(st_single.mean_y, other.mean_y, places=12)
            self.assertAlmostEqual(st_single.var_y, other.var_y, places=12)
            for a, b in zip(st_single.mean_x, other.mean_x):
                self.assertAlmostEqual(a, b, places=12)
            for a, b in zip(st_single.var_x, other.var_x):
                self.assertAlmostEqual(a, b, places=12)

    def test_empty_shard_merge_is_identity_element(self) -> None:
        records = list(_build_norm_records(8))
        sh_data = self.svc.reduce_shard("data", records, "steam-v1", 6)
        sh_empty = self.svc.empty_moments("empty", "steam-v1", 6)
        merged = self.svc.merge_moments([sh_empty, sh_data, sh_empty])
        self.assertEqual(sh_data.canonical_digest, merged.canonical_digest)
        self.assertEqual(merged.active_count, 8)

    def test_rule_version_mismatch_in_merge_raises_error(self) -> None:
        recs_v1 = list(_build_norm_records(6, rule_version="steam-v1"))
        recs_v2 = list(_build_norm_records(6, rule_version="steam-v2"))
        sh1 = self.svc.reduce_shard("s1", recs_v1, "steam-v1", 6)
        sh2 = self.svc.reduce_shard("s2", recs_v2, "steam-v2", 6)
        with self.assertRaises(ValueError):
            self.svc.merge_moments([sh1, sh2])

    def test_weight_overrides_exclude_zero_weighted_records(self) -> None:
        records = list(_build_norm_records(6))
        overrides = {records[0].sample_id: 0.0, records[1].sample_id: 0.25}
        sh = self.svc.reduce_shard("w-test", records, "steam-v1", 6, weight_overrides=overrides)
        self.assertEqual(sh.active_count, 5)
        st = self.svc.finalize_stats(sh)
        expected_w = 0.25 + sum(r.base_weight for r in records[2:])
        self.assertAlmostEqual(st.total_weight, expected_w, places=12)

    def test_scalar_offset_order_invariance_with_weights(self) -> None:
        vals = [1e9 + 0.001, 1e9 + 0.004, 1e9 + 0.009, 1e9 + 0.002]
        weights = [1.5, 0.5, 2.0, 1.0]
        r1 = self.svc.reduce_scalar_offset_series(vals, weights)
        r2 = self.svc.reduce_scalar_offset_series(list(reversed(vals)), list(reversed(weights)))
        self.assertEqual(r1.digest, r2.digest)
        self.assertAlmostEqual(r1.variance, r2.variance, places=16)


if __name__ == "__main__":
    unittest.main()
