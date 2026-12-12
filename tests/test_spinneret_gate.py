from __future__ import annotations

import unittest

from pan_cryst_align.spinneret_gate.contracts import GatePolicy
from pan_cryst_align.spinneret_gate.service import SpinneretGateService
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.steam_norm.service import SteamNormService
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService


def _smp(sid: str, spn: str, ts: int, vals: tuple[float, ...], y: float, tag: str = "standard", pad: bool = False) -> TowSample:
    names = ("steam_temp_c", "steam_pressure_kpa", "draw_ratio", "residence_sec", "tow_denier", "moisture_pct")
    return TowSample(sid, "line-A", "zone-steam-hp", spn, ts, dict(zip(names, vals)), y, 1.0, pad, tag)


def _build_norm_batch(extra_samples: list[TowSample]) -> tuple:
    base = [
        _smp(f"std-{i:02d}", f"spn-0{(i % 3) + 1}", 1000 + i * 10,
             (170.0 + (i % 4) * 1.5, 300.0 + (i % 4) * 5.0, 4.8 + (i % 3) * 0.15,
              28.0 + (i % 4) * 0.8, 1.55 + (i % 3) * 0.04, 8.5 + (i % 3) * 0.2),
             54.0 + (i % 4) * 0.7)
        for i in range(18)
    ]
    masked = TowIntakeService().ingest(base + extra_samples, batch_size=64).all_records()
    return SteamNormService().fit_transform(masked, NormRuleSpec(rule_version="steam-v1")).records


class TestSpinneretGateService(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SpinneretGateService()
        self.policy = GatePolicy()

    def test_physical_bound_violation_rejected_with_zero_weight(self) -> None:
        bad = [
            _smp("bad-pressure", "spn-bad", 2000, (175.0, -25.0, 5.0, 28.0, 1.5, 8.5), 55.0),
            _smp("bad-cryst", "spn-bad", 2010, (175.0, 310.0, 5.0, 28.0, 1.5, 8.5), 99.5),
        ]
        res = self.svc.evaluate(_build_norm_batch(bad), self.policy)
        self.assertEqual(res.rejected_bounds_count, 2)
        self.assertEqual(res.weight_map["bad-pressure"], 0.0)
        self.assertEqual(res.weight_map["bad-cryst"], 0.0)
        self.assertIn("spn-bad", res.isolated_spinnerets)

    def test_high_orientation_long_tail_regime_retained_not_clipped(self) -> None:
        high_orient = [
            _smp("ht-tagged", "spn-ht", 2100, (238.0, 680.0, 12.5, 42.0, 1.1, 4.2), 78.0, "high_orientation"),
            _smp("ht-inferred", "spn-ht", 2110, (232.0, 520.0, 10.2, 38.0, 1.2, 4.8), 74.0, "standard"),
        ]
        res = self.svc.evaluate(_build_norm_batch(high_orient), self.policy)
        self.assertEqual(res.long_tail_retained_count, 2)
        self.assertGreaterEqual(res.weight_map["ht-tagged"], self.policy.long_tail_min_weight)
        self.assertGreaterEqual(res.weight_map["ht-inferred"], self.policy.long_tail_min_weight)
        self.assertNotIn("spn-ht", res.isolated_spinnerets)

    def test_standard_outlier_spinneret_downweighted_and_isolated(self) -> None:
        outlier = [_smp(f"out-{k}", "spn-drift", 2200 + k, (248.0, 140.0, 2.1, 120.0, 4.8, 28.0), 41.0) for k in range(2)]
        res = self.svc.evaluate(_build_norm_batch(outlier), self.policy)
        self.assertEqual(res.downweighted_count, 2)
        self.assertLess(res.weight_map["out-0"], 0.5)
        self.assertGreaterEqual(res.weight_map["out-0"], self.policy.outlier_min_weight)
        self.assertIn("spn-drift", res.isolated_spinnerets)

    def test_normal_envelope_samples_accepted_with_full_weight(self) -> None:
        res = self.svc.evaluate(_build_norm_batch([]), self.policy)
        self.assertEqual(res.accepted_count, 18)
        self.assertEqual(res.downweighted_count, 0)
        self.assertEqual(res.rejected_bounds_count, 0)
        self.assertEqual(res.isolated_spinnerets, ())

    def test_policy_loads_from_config_dict(self) -> None:
        pol = GatePolicy.from_config_dict({
            "steam_temp_c": {"min": 100.0, "max": 250.0}, "crystallinity_pct": {"min": 20.0, "max": 90.0},
            "high_orientation_draw_min": 9.0, "outlier_mad_threshold": 4.0, "long_tail_min_weight": 0.88,
        })
        self.assertEqual(pol.bounds.feature_limits["steam_temp_c"], (100.0, 250.0))
        self.assertEqual(pol.bounds.crystallinity_bounds, (20.0, 90.0))
        self.assertEqual(pol.high_orientation_draw_min, 9.0)

    def test_inactive_records_receive_zero_weight_without_decision_entry(self) -> None:
        pad = _smp("PAD_GATE", "spn-01", 2500, (170.0, 300.0, 4.8, 28.0, 1.5, 8.5), 55.0, pad=True)
        res = self.svc.evaluate(_build_norm_batch([pad]), self.policy)
        self.assertEqual(res.weight_map["PAD_GATE"], 0.0)
        self.assertEqual(len(res.decisions), 18)


if __name__ == "__main__":
    unittest.main()
