from __future__ import annotations

import math
import unittest

from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.steam_norm.service import SteamNormService, is_sentinel_value
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService


def _feats(t: float | None, p: float | None, d: float | None, r: float | None, den: float | None, m: float | None) -> dict[str, float | None]:
    return {"steam_temp_c": t, "steam_pressure_kpa": p, "draw_ratio": d, "residence_sec": r, "tow_denier": den, "moisture_pct": m}


def _make_records(rows: list[tuple[str, dict[str, float | None], float | None]]) -> tuple:
    samples = [
        TowSample(sid, "line-A", "zone-steam-hp", "spn-01", 1000 + i, feats, y)
        for i, (sid, feats, y) in enumerate(rows)
    ]
    return TowIntakeService().ingest(samples, batch_size=32).all_records()


class TestSteamNormService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SteamNormService()
        self.spec = NormRuleSpec(rule_version="steam-v1")

    def test_sentinel_values_and_nan_inf_isolated_from_stats(self) -> None:
        clean_rows = [(f"c-{i}", _feats(160.0 + i * 10, 300.0 + i * 20, 4.0 + i * 0.5, 20.0 + i * 2, 1.4 + i * 0.1, 8.0 + i * 0.5), 50.0 + i * 2) for i in range(4)]
        dirty_rows = clean_rows + [
            ("dirty-1", _feats(-999.0, float("nan"), float("inf"), None, -9999.0, 99999.0), 55.0),
            ("dirty-y", _feats(170.0, 320.0, 4.5, 22.0, 1.5, 8.5), -999.0),
        ]
        clean_rep = self.svc.fit_transform(_make_records(clean_rows), self.spec)
        dirty_rep = self.svc.fit_transform(_make_records(dirty_rows[:5]), self.spec)
        self.assertEqual(dirty_rep.total_sentinels_isolated, 6)
        for ch_c, ch_d in zip(clean_rep.channels, dirty_rep.channels):
            self.assertAlmostEqual(float(ch_c.mean_scaled_dec), float(ch_d.mean_scaled_dec), places=12)
            self.assertAlmostEqual(float(ch_c.std_scaled_dec), float(ch_d.std_scaled_dec), places=12)

        full_dirty = self.svc.fit_transform(_make_records(dirty_rows), self.spec)
        by_id = {r.sample_id: r for r in full_dirty.records}
        self.assertFalse(by_id["dirty-1"].active)
        self.assertFalse(by_id["dirty-y"].active)
        self.assertTrue(is_sentinel_value(float("nan"), self.spec.sentinel_values))

    def test_extreme_magnitude_1e120_and_1e_minus_120_safe_scaling(self) -> None:
        rows = [(f"ext-{i}", _feats(v * 1e120, v * 1e-120, v, 20.0 + v, 1.5 + 0.1 * v, 7.0 + 0.2 * v), 50.0 + v) for i, v in enumerate((1.0, 2.0, 3.0, 4.0, 5.0))]
        report = self.svc.fit_transform(_make_records(rows), self.spec)
        self.assertIn("steam_temp_c", report.extreme_scaled_channels)
        self.assertIn("steam_pressure_kpa", report.extreme_scaled_channels)
        for rec in report.records:
            self.assertTrue(all(math.isfinite(x) for x in rec.norm_features))
            self.assertAlmostEqual(rec.norm_features[0], rec.norm_features[2], places=10)
            self.assertAlmostEqual(rec.norm_features[1], rec.norm_features[2], places=10)

    def test_zero_variance_channel_protected_against_division_by_zero(self) -> None:
        rows = [(f"zv-{i}", _feats(185.0, 310.0 + i * 5, 5.0, 25.0 + i, 1.6, 8.0 + i * 0.2), 52.0 + i) for i in range(5)]
        report = self.svc.fit_transform(_make_records(rows), self.spec)
        for ch in ("steam_temp_c", "draw_ratio", "tow_denier"):
            self.assertIn(ch, report.zero_variance_channels)
        for rec in report.records:
            self.assertEqual((rec.norm_features[0], rec.norm_features[2], rec.norm_features[4]), (0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(x) for x in rec.norm_features))

    def test_clip_z_abs_bounds_extreme_z_scores(self) -> None:
        spec_clipped = NormRuleSpec(rule_version="steam-clip", clip_z_abs=1.5)
        rows = [(f"cl-{i}", _feats(v, 300.0 + i, 4.0 + i * 0.2, 20.0 + i, 1.5 + i * 0.05, 8.0 + i * 0.1), 50.0 + i) for i, v in enumerate((100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 500.0))]
        report = self.svc.fit_transform(_make_records(rows), spec_clipped)
        for rec in report.records:
            self.assertLessEqual(abs(rec.norm_features[0]), 1.5 + 1e-12)

    def test_all_missing_channel_degrades_gracefully(self) -> None:
        rows = [(f"miss-{i}", _feats(None, 300.0 + i * 10, 4.5 + i * 0.3, 22.0 + i, 1.5, 8.0 + i * 0.2), 51.0 + i) for i in range(4)]
        report = self.svc.fit_transform(_make_records(rows), self.spec)
        self.assertEqual(report.channels[0].valid_count, 0)
        self.assertTrue(report.channels[0].zero_variance)
        for rec in report.records:
            self.assertFalse(rec.valid_feature_mask[0])
            self.assertEqual(rec.norm_features[0], 0.0)

    def test_scale_length_mismatch_raises_value_error(self) -> None:
        recs = _make_records([("m-1", _feats(170.0, 300.0, 4.5, 25.0, 1.5, 8.0), 53.0)])
        scales = self.svc.fit_scales(recs, self.spec)
        with self.assertRaises(ValueError):
            self.svc.transform_records(recs, self.spec, scales[:-1])


if __name__ == "__main__":
    unittest.main()
