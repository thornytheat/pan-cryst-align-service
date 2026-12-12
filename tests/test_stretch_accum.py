from __future__ import annotations

import math
import unittest

from pan_cryst_align.cyclize_reduce.service import CyclizeReduceService
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.steam_norm.service import SteamNormService
from pan_cryst_align.stretch_accum.contracts import AccumConfig
from pan_cryst_align.stretch_accum.service import StretchAccumService, solve_ridge_from_stats
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService


def _make_stats(count: int, rule_version: str, seed_shift: float = 0.0):
    intake = TowIntakeService()
    norm = SteamNormService()
    reduce = CyclizeReduceService()
    samples = []
    for i in range(count):
        t = 155.0 + (i % 5) * 8.0 + seed_shift
        p = 280.0 + (i % 4) * 35.0
        d = 4.0 + (i % 6) * 0.65
        r = 22.0 + (i % 5) * 4.0
        den = 1.4 + (i % 3) * 0.18
        m = 7.5 + (i % 4) * 0.6
        y = (
            45.0
            + 0.12 * (t - 155.0)
            + 0.025 * (p - 280.0)
            + 2.5 * (d - 4.0)
            + 0.09 * (r - 22.0)
            - 1.2 * (den - 1.4)
            - 0.3 * (m - 7.5)
        )
        samples.append(
            TowSample(
                sample_id=f"acc-{rule_version}-{i:03d}",
                line_id="line-A",
                zone_id="zone-steam-hp",
                spinneret_id="spn-01",
                timestamp_ms=1000 + i * 50,
                features={
                    "steam_temp_c": t,
                    "steam_pressure_kpa": p,
                    "draw_ratio": d,
                    "residence_sec": r,
                    "tow_denier": den,
                    "moisture_pct": m,
                },
                crystallinity_pct=y,
            )
        )
    masked = intake.ingest(samples, batch_size=count).all_records()
    norm_rep = norm.fit_transform(masked, NormRuleSpec(rule_version=rule_version))
    sh = reduce.reduce_shard("s-all", norm_rep.records, rule_version, 6)
    return reduce.finalize_stats(sh), norm_rep.records


class TestStretchAccumService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = StretchAccumService()

    def test_closed_form_ridge_recovers_crystallinity_signal(self) -> None:
        stats, records = _make_stats(36, "steam-v1")
        weights = solve_ridge_from_stats(stats, ridge_alpha=1e-4)
        self.assertEqual(weights.rule_version, "steam-v1")
        max_err = max(
            abs(weights.predict(rec.norm_features) - (rec.target_y or 0.0))
            for rec in records
            if rec.active
        )
        self.assertLess(max_err, 0.05)

    def test_rule_version_switch_auto_resets_pending_gradients_and_isolates_weights(self) -> None:
        cfg = AccumConfig(dim=6, ridge_alpha=0.05, learning_rate=0.1, max_grad_norm=5.0, accum_steps=3)
        st = self.svc.initial_state("steam-v1", 6)
        w = self.svc.initial_weights("steam-v1", 6, intercept=40.0)
        stats_v1, _ = _make_stats(12, "steam-v1")
        stats_v2, _ = _make_stats(12, "steam-v2", seed_shift=10.0)

        r1 = self.svc.accumulate_step(st, w, stats_v1, cfg)
        self.assertFalse(r1.applied_update)
        self.assertEqual(r1.state.pending_steps, 1)
        self.assertNotEqual(r1.state.grad_intercept_dec, "0")

        # Switching to steam-v2 must clear v1 pending gradients instead of mixing them
        r2 = self.svc.accumulate_step(r1.state, r1.weights, stats_v2, cfg, force_step=True)
        self.assertTrue(r2.version_reset_triggered)
        self.assertEqual(r2.previous_rule_version, "steam-v1")
        self.assertEqual(r2.rule_version, "steam-v2")
        self.assertEqual(r2.state.version_reset_count, 1)
        self.assertEqual(r2.weights.rule_version, "steam-v2")

        # Compare against a clean v2-only run starting from fresh state
        fresh_r2 = self.svc.accumulate_step(
            self.svc.initial_state("steam-v2", 6),
            self.svc.initial_weights("steam-v2", 6, intercept=stats_v2.mean_y),
            stats_v2,
            cfg,
            force_step=True,
        )
        self.assertAlmostEqual(r2.weights.intercept, fresh_r2.weights.intercept, places=12)
        for a, b in zip(r2.weights.coefficients, fresh_r2.weights.coefficients):
            self.assertAlmostEqual(a, b, places=12)

    def test_l2_gradient_clipping_caps_update_norm(self) -> None:
        cfg = AccumConfig(dim=6, ridge_alpha=0.05, learning_rate=0.1, max_grad_norm=0.5, accum_steps=1)
        st = self.svc.initial_state("steam-v1", 6)
        w = self.svc.initial_weights("steam-v1", 6, intercept=0.0)
        stats, _ = _make_stats(18, "steam-v1")
        rcpt = self.svc.accumulate_step(st, w, stats, cfg)
        self.assertTrue(rcpt.applied_update)
        self.assertTrue(rcpt.was_clipped)
        self.assertGreater(rcpt.grad_norm_before_clip, 0.5)
        self.assertAlmostEqual(rcpt.grad_norm_after_clip, 0.5, places=6)

    def test_micro_batch_accumulation_matches_merged_batch_gradient_step(self) -> None:
        intake = TowIntakeService()
        norm = SteamNormService()
        reduce = CyclizeReduceService()
        samples = [
            TowSample(
                sample_id=f"mb-{i:02d}",
                line_id="line-A",
                zone_id="zone-steam-hp",
                spinneret_id="spn-01",
                timestamp_ms=2000 + i * 20,
                features={
                    "steam_temp_c": 160.0 + i * 2.5,
                    "steam_pressure_kpa": 290.0 + (i % 5) * 20.0,
                    "draw_ratio": 4.2 + (i % 4) * 0.5,
                    "residence_sec": 24.0 + (i % 3) * 4.0,
                    "tow_denier": 1.5 + (i % 3) * 0.1,
                    "moisture_pct": 8.0 + (i % 4) * 0.4,
                },
                crystallinity_pct=50.0 + i * 0.6,
            )
            for i in range(16)
        ]
        masked = intake.ingest(samples, batch_size=16).all_records()
        recs = norm.fit_transform(masked, NormRuleSpec(rule_version="steam-v1")).records

        cfg_mb = AccumConfig(dim=6, ridge_alpha=0.05, learning_rate=0.12, max_grad_norm=50.0, accum_steps=4)
        st = self.svc.initial_state("steam-v1", 6)
        w = self.svc.initial_weights("steam-v1", 6, intercept=48.0)
        for k in range(4):
            sh = reduce.reduce_shard(f"mb-{k}", recs[k * 4 : (k + 1) * 4], "steam-v1", 6)
            rcpt = self.svc.accumulate_step(st, w, reduce.finalize_stats(sh), cfg_mb)
            st, w = rcpt.state, rcpt.weights

        full_sh = reduce.reduce_shard("full", recs, "steam-v1", 6)
        cfg_full = AccumConfig(dim=6, ridge_alpha=0.05, learning_rate=0.12, max_grad_norm=50.0, accum_steps=1)
        rcpt_full = self.svc.accumulate_step(
            self.svc.initial_state("steam-v1", 6),
            self.svc.initial_weights("steam-v1", 6, intercept=48.0),
            reduce.finalize_stats(full_sh),
            cfg_full,
        )
        self.assertAlmostEqual(w.intercept, rcpt_full.weights.intercept, places=12)
        for a, b in zip(w.coefficients, rcpt_full.weights.coefficients):
            self.assertAlmostEqual(a, b, places=12)

    def test_empty_micro_batch_is_noop(self) -> None:
        reduce = CyclizeReduceService()
        empty_stats = reduce.finalize_stats(reduce.empty_moments("e", "steam-v1", 6))
        cfg = AccumConfig(dim=6, accum_steps=2)
        st = self.svc.initial_state("steam-v1", 6)
        w = self.svc.initial_weights("steam-v1", 6)
        rcpt = self.svc.accumulate_step(st, w, empty_stats, cfg)
        self.assertFalse(rcpt.applied_update)
        self.assertEqual(rcpt.state.pending_steps, 0)

    def test_mismatched_weights_version_raises_value_error(self) -> None:
        cfg = AccumConfig(dim=6, accum_steps=1)
        st = self.svc.initial_state("steam-v1", 6)
        w_wrong = self.svc.initial_weights("steam-v9", 6)
        stats, _ = _make_stats(8, "steam-v1")
        with self.assertRaises(ValueError):
            self.svc.accumulate_step(st, w_wrong, stats, cfg)
        self.assertTrue(math.isfinite(w_wrong.intercept))


if __name__ == "__main__":
    unittest.main()
