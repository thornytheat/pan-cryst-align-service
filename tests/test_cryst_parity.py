from __future__ import annotations

import unittest

from pan_cryst_align.cryst_parity.service import (
    CrystParityService,
    generate_synthetic_tow_samples,
)
from pan_cryst_align.cyclize_reduce.service import CyclizeReduceService
from pan_cryst_align.spinneret_gate.contracts import GatePolicy
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.steam_norm.service import SteamNormService
from pan_cryst_align.stretch_accum.service import StretchAccumService
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService


class TestCrystParityService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CrystParityService()
        self.spec = NormRuleSpec(rule_version="steam-v2026.1")

    def test_five_mode_parity_holds_strictly_across_topologies(self) -> None:
        samples = generate_synthetic_tow_samples(count=40, seed=1401)
        report = self.svc.verify_five_mode_parity(
            samples=samples,
            spec=self.spec,
            policy=GatePolicy(),
            ridge_alpha=0.05,
            micro_batch_size=8,
            shard_count=5,
            tolerance=1e-9,
        )
        self.assertTrue(report.all_equivalent)
        self.assertTrue(report.digests_identical)
        self.assertLessEqual(report.max_weight_diff, 1e-9)
        self.assertLessEqual(report.max_moment_diff, 1e-9)
        self.assertEqual(len(report.modes), 5)

    def test_five_mode_parity_with_padding_and_sentinels_injected(self) -> None:
        samples = generate_synthetic_tow_samples(count=28, seed=1402)
        samples.append(
            TowSample(
                sample_id="PAD_EXTRA",
                line_id="line-A",
                zone_id="zone-steam-hp",
                spinneret_id="spn-01",
                timestamp_ms=1_760_000_000_000,
                features={"steam_temp_c": 220.0},
                crystallinity_pct=65.0,
                is_padding=True,
            )
        )
        samples.append(
            TowSample(
                sample_id="sentinel-row",
                line_id="line-A",
                zone_id="zone-steam-hp",
                spinneret_id="spn-02",
                timestamp_ms=1_760_000_000_100,
                features={
                    "steam_temp_c": -999.0,
                    "steam_pressure_kpa": 310.0,
                    "draw_ratio": 5.0,
                    "residence_sec": 28.0,
                    "tow_denier": 1.5,
                    "moisture_pct": 8.0,
                },
                crystallinity_pct=55.0,
            )
        )
        report = self.svc.verify_five_mode_parity(
            samples=samples,
            spec=self.spec,
            micro_batch_size=6,
            shard_count=4,
            tolerance=1e-9,
        )
        self.assertTrue(report.all_equivalent)
        self.assertTrue(report.digests_identical)

    def test_pre_vs_post_residual_reconciliation_improves_rmse_and_conserves_weight(self) -> None:
        samples = generate_synthetic_tow_samples(count=48, seed=1403)
        intake = TowIntakeService().ingest(samples, batch_size=48)
        norm_rep = SteamNormService().fit_transform(intake.all_records(), self.spec)
        sh = CyclizeReduceService().reduce_shard("all", norm_rep.records, self.spec.rule_version, 6)
        stats = CyclizeReduceService().finalize_stats(sh)
        weights = StretchAccumService().fit_closed_form(stats, ridge_alpha=0.02)

        audit = self.svc.reconcile_residuals(
            records=norm_rep.records,
            post_weights=weights,
            expected_total_weight=stats.total_weight,
        )
        self.assertTrue(audit.weight_conserved)
        self.assertLess(audit.post_rmse, audit.pre_rmse * 0.25)
        self.assertGreater(audit.improvement_ratio, 0.75)
        self.assertAlmostEqual(audit.weighted_bias, 0.0, places=5)

    def test_residual_reconciliation_handles_empty_records_safely(self) -> None:
        weights = StretchAccumService().initial_weights("steam-v1", 6)
        audit = self.svc.reconcile_residuals(records=(), post_weights=weights)
        self.assertEqual(audit.sample_count, 0)
        self.assertTrue(audit.weight_conserved)
        self.assertEqual(audit.post_rmse, 0.0)

    def test_benchmark_reports_throughput_p95_and_tracemalloc_memory(self) -> None:
        bench = self.svc.run_benchmark(items=240, batches=8, seed=1404)
        self.assertEqual(bench.items, 240)
        self.assertEqual(bench.batches, 8)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_ms, bench.p50_ms)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        # O(N) scaling check: doubling input should stay well below quadratic (4x)
        self.assertLess(bench.scaling_ratio, 4.5)

    def test_synthetic_generator_is_deterministic(self) -> None:
        a = generate_synthetic_tow_samples(count=12, seed=777)
        b = generate_synthetic_tow_samples(count=12, seed=777)
        self.assertEqual([s.to_dict() for s in a], [s.to_dict() for s in b])


if __name__ == "__main__":
    unittest.main()
