from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from pan_cryst_align.cyclize_reduce.service import CyclizeReduceService
from pan_cryst_align.spinneret_gate.contracts import GatePolicy
from pan_cryst_align.spinneret_gate.service import SpinneretGateService
from pan_cryst_align.steam_norm.contracts import NormRuleSpec, NormalizedRecord
from pan_cryst_align.steam_norm.service import SteamNormService
from pan_cryst_align.stretch_accum.contracts import CalibrationWeights
from pan_cryst_align.stretch_accum.service import StretchAccumService
from pan_cryst_align.tow_intake.contracts import TowSample
from pan_cryst_align.tow_intake.service import TowIntakeService

from .contracts import BenchmarkReport, FiveModeParityReport, ModeOutcome, ResidualReconciliation


def generate_synthetic_tow_samples(
    count: int = 96, seed: int = 202611, base_ts_ms: int = 1_760_000_000_000, line_id: str = "line-A",
) -> list[TowSample]:
    """Generate deterministic PAN steam-stretching tow telemetry samples."""
    rng = random.Random(seed)
    zones = ("zone-preheat", "zone-steam-hp", "zone-relax")
    spinnerets = ("spn-01", "spn-02", "spn-03", "spn-04", "spn-05", "spn-06")
    samples: list[TowSample] = []
    for idx in range(count):
        temp = 155.0 + 18.0 * (idx % 3) + rng.uniform(-6.0, 6.0)
        pres = 260.0 + 55.0 * (idx % 3) + rng.uniform(-18.0, 18.0)
        draw = 4.2 + 1.1 * (idx % 3) + rng.uniform(-0.45, 0.45)
        res = 28.0 + 6.0 * (idx % 4) + rng.uniform(-2.5, 2.5)
        den = 1.6 + rng.uniform(-0.25, 0.25)
        moist = 9.5 - 1.2 * (idx % 3) + rng.uniform(-0.8, 0.8)
        cryst = max(20.0, min(88.0, (
            42.0 + 0.095 * (temp - 150.0) + 0.022 * (pres - 250.0) + 2.35 * (draw - 4.0)
            + 0.08 * (res - 25.0) - 1.45 * (den - 1.6) - 0.32 * (moist - 9.0) + rng.uniform(-0.35, 0.35)
        )))
        samples.append(TowSample(
            sample_id=f"tow-{idx:05d}", line_id=line_id, zone_id=zones[idx % 3],
            spinneret_id=spinnerets[idx % 6], timestamp_ms=base_ts_ms + idx * 500,
            features={
                "steam_temp_c": round(temp, 4), "steam_pressure_kpa": round(pres, 4),
                "draw_ratio": round(draw, 4), "residence_sec": round(res, 4),
                "tow_denier": round(den, 4), "moisture_pct": round(moist, 4),
            },
            crystallinity_pct=round(cryst, 4), sample_weight=1.0 + 0.25 * (idx % 3),
        ))
    return samples


def _percentile(sorted_vals: Sequence[float], ratio: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = min(len(sorted_vals) - 1, max(0, int(math.ceil(ratio * len(sorted_vals))) - 1))
    return float(sorted_vals[pos])


class CrystParityService:
    """Reconciles crystallinity residuals, verifies 5-mode parity, and benchmarks O(N)."""

    def __init__(self) -> None:
        self._intake = TowIntakeService()
        self._norm = SteamNormService()
        self._reduce = CyclizeReduceService()
        self._gate = SpinneretGateService()
        self._accum = StretchAccumService()

    def reconcile_residuals(
        self, records: Sequence[NormalizedRecord], post_weights: CalibrationWeights,
        pre_weights: CalibrationWeights | None = None,
        weight_overrides: Mapping[str, float] | None = None,
        expected_total_weight: float | None = None,
    ) -> ResidualReconciliation:
        usable = []
        for rec in records:
            if rec.active and rec.target_y is not None:
                w = float(weight_overrides.get(rec.sample_id, rec.base_weight) if weight_overrides is not None else rec.base_weight)
                if w > 0.0:
                    usable.append((rec, w))
        if not usable:
            return ResidualReconciliation(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0.0)

        total_w = sum(w for _, w in usable)
        mean_y = sum(w * (r.target_y or 0.0) for r, w in usable) / total_w
        pre_sq, post_sq, post_abs, max_abs, signed = 0.0, 0.0, 0.0, 0.0, 0.0
        for rec, w in usable:
            y_true = rec.target_y or 0.0
            e_pre = (pre_weights.predict(rec.norm_features) if pre_weights is not None else mean_y) - y_true
            e_post = post_weights.predict(rec.norm_features) - y_true
            pre_sq += w * e_pre * e_pre
            post_sq += w * e_post * e_post
            post_abs += w * abs(e_post)
            signed += w * e_post
            max_abs = max(max_abs, abs(e_post))

        pre_rmse, post_rmse = math.sqrt(pre_sq / total_w), math.sqrt(post_sq / total_w)
        conserved = True if expected_total_weight is None else abs(total_w - expected_total_weight) <= 1e-8
        impr = (pre_rmse - post_rmse) / pre_rmse if pre_rmse > 1e-12 else 0.0
        return ResidualReconciliation(len(usable), total_w, pre_rmse, post_rmse, post_abs / total_w, max_abs, signed / total_w, conserved, impr)

    def _run_topology(
        self, mode_name: str, samples: Sequence[TowSample], spec: NormRuleSpec, policy: GatePolicy,
        ridge_alpha: float, batch_size: int, fixed_shards: int | None = None, reverse_merge: bool = False,
    ) -> tuple[ModeOutcome, tuple[float, ...]]:
        intake = self._intake.ingest(samples, batch_size=batch_size, shard_count=fixed_shards, shard_prefix=mode_name)
        all_masked = intake.all_records()
        norm_rep = self._norm.fit_transform(all_masked, spec)
        gate_res = self._gate.evaluate(norm_rep.records, policy)
        by_id = {r.sample_id: r for r in norm_rep.records}
        sh_moms = [
            self._reduce.reduce_shard(
                sh.shard_id, [by_id[m.sample.sample_id] for m in sh.records if m.sample.sample_id in by_id],
                spec.rule_version, len(spec.feature_names), weight_overrides=gate_res.weight_map,
            )
            for sh in intake.shards
        ]
        if reverse_merge:
            sh_moms.reverse()
        fin = self._reduce.finalize_stats(self._reduce.merge_moments(sh_moms, f"{mode_name}-merged"))
        w = self._accum.fit_closed_form(fin, ridge_alpha=ridge_alpha)
        out = ModeOutcome(mode_name, fin.active_count, fin.total_weight, fin.moments_digest, w.intercept, w.coefficients)
        return out, fin.mean_x + fin.var_x + (fin.mean_y, fin.var_y)

    def verify_five_mode_parity(
        self, samples: Sequence[TowSample], spec: NormRuleSpec, policy: GatePolicy | None = None,
        ridge_alpha: float = 0.05, micro_batch_size: int = 8, shard_count: int = 4,
        tolerance: float = 1e-9, seed: int = 202611,
    ) -> FiveModeParityReport:
        pol = policy or GatePolicy(feature_names=spec.feature_names)
        shuffled = list(samples)
        random.Random(seed).shuffle(shuffled)
        mb = max(2, micro_batch_size)
        runs = [
            self._run_topology("single_record", samples, spec, pol, ridge_alpha, 1),
            self._run_topology("micro_batch", samples, spec, pol, ridge_alpha, mb),
            self._run_topology("merged_batch", samples, spec, pol, ridge_alpha, max(1, len(samples))),
            self._run_topology("shuffled_order", shuffled, spec, pol, ridge_alpha, mb),
            self._run_topology("multi_shard_split", samples, spec, pol, ridge_alpha, mb, max(2, shard_count), True),
        ]
        ref, ref_m = runs[0]
        max_wd, max_md, dig_same, cnt_same = 0.0, 0.0, True, True
        for out, mv in runs[1:]:
            dig_same = dig_same and (out.moments_digest == ref.moments_digest)
            cnt_same = cnt_same and (out.active_count == ref.active_count)
            max_wd = max(max_wd, abs(out.intercept - ref.intercept), *(abs(a - b) for a, b in zip(out.coefficients, ref.coefficients)))
            max_md = max(max_md, *(abs(a - b) for a, b in zip(mv, ref_m)))
        all_eq = cnt_same and dig_same and max_wd <= tolerance and max_md <= tolerance
        return FiveModeParityReport(spec.rule_version, tolerance, all_eq, max_wd, max_md, dig_same, tuple(o for o, _ in runs))

    def _run_timed_pass(self, items: int, batches: int, seed: int) -> tuple[float, list[float]]:
        samples = generate_synthetic_tow_samples(count=items, seed=seed)
        spec = NormRuleSpec(rule_version="steam-bench-v1")
        pol = GatePolicy(feature_names=spec.feature_names)
        bs = max(1, math.ceil(items / max(1, batches)))
        t0 = time.perf_counter()
        intake = self._intake.ingest(samples, batch_size=bs, shard_prefix="bench")
        norm_rep = self._norm.fit_transform(intake.all_records(), spec)
        gate_res = self._gate.evaluate(norm_rep.records, pol)
        by_id = {r.sample_id: r for r in norm_rep.records}
        lats, moms = [], []
        for sh in intake.shards:
            bt0 = time.perf_counter()
            moms.append(self._reduce.reduce_shard(
                sh.shard_id, [by_id[m.sample.sample_id] for m in sh.records if m.sample.sample_id in by_id],
                spec.rule_version, len(spec.feature_names), weight_overrides=gate_res.weight_map,
            ))
            lats.append((time.perf_counter() - bt0) * 1000.0)
        self._accum.fit_closed_form(self._reduce.finalize_stats(self._reduce.merge_moments(moms, "bench-m")), 0.05)
        return (time.perf_counter() - t0) * 1000.0, lats

    def run_benchmark(self, items: int = 600, batches: int = 12, seed: int = 202611) -> BenchmarkReport:
        half_ms, _ = self._run_timed_pass(max(60, items // 2), max(2, batches // 2), seed=seed)
        elapsed_ms, lats = self._run_timed_pass(items, batches, seed=seed + 1)
        tracemalloc.start()
        try:
            self._run_timed_pass(min(items, 200), max(2, min(batches, 6)), seed=seed + 2)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        sl = sorted(lats)
        tp = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return BenchmarkReport(items, len(lats), elapsed_ms, tp, _percentile(sl, 0.50), _percentile(sl, 0.95), peak_bytes / 1024.0, (elapsed_ms / half_ms) if half_ms > 0 else 1.0)
