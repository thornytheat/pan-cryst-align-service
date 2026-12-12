from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cryst_parity.service import CrystParityService, generate_synthetic_tow_samples
from .cyclize_reduce.service import CyclizeReduceService
from .fiber_vault.contracts import CheckpointRecord, CommitReceipt, RetractReceipt, RuleVersionRecord
from .fiber_vault.service import FiberVaultService
from .spinneret_gate.contracts import GatePolicy
from .spinneret_gate.service import SpinneretGateService
from .steam_norm.contracts import NormRuleSpec
from .steam_norm.service import SteamNormService
from .stretch_accum.contracts import AccumConfig, CalibrationWeights
from .stretch_accum.service import StretchAccumService
from .tow_intake.contracts import FEATURE_ORDER, IntakeWindow, TowSample
from .tow_intake.service import TowIntakeService


def _find_config_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in (here.parents[2], here.parents[1], Path.cwd()):
        cfg_dir = parent / "config"
        if cfg_dir.is_dir():
            return cfg_dir
    return None


def load_default_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    defaults: dict[str, Any] = {
        "rule_version": "steam-v2026.1", "feature_names": list(FEATURE_ORDER),
        "sentinel_values": [-999.0, -9999.0, 99999.0], "ridge_alpha": 0.05,
        "default_micro_batch_size": 16, "parity_tolerance": 1e-9,
    }
    limits: dict[str, Any] = {}
    cfg_dir = _find_config_dir()
    if cfg_dir is not None:
        for fname, dst in (("tow_defaults.json", defaults), ("zone_limits.json", limits)):
            fpath = cfg_dir / fname
            if fpath.is_file():
                dst.update(json.loads(fpath.read_text(encoding="utf-8")))
    return defaults, limits


def _spec_from_json(spec_json: str) -> NormRuleSpec:
    d = json.loads(spec_json)
    return NormRuleSpec(
        rule_version=str(d["rule_version"]),
        feature_names=tuple(d.get("feature_names", FEATURE_ORDER)),
        sentinel_values=tuple(float(v) for v in d.get("sentinel_values", (-999.0, -9999.0))),
        variance_floor=float(d.get("variance_floor", 1e-18)),
        extreme_exp_threshold=int(d.get("extreme_exp_threshold", 80)),
        clip_z_abs=d.get("clip_z_abs"),
    )


@dataclass(frozen=True)
class AlignmentOutcome:
    """Complete end-to-end result of aligning and persisting a tow micro-batch."""

    batch_key: str
    line_id: str
    rule_version: str
    intake_summary: dict[str, object]
    norm_summary: dict[str, object]
    gate_summary: dict[str, object]
    stats_summary: dict[str, object]
    weights: CalibrationWeights
    residual_audit: dict[str, object]
    commit_receipt: CommitReceipt

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "line_id": self.line_id, "rule_version": self.rule_version,
            "intake": self.intake_summary, "normalization": self.norm_summary,
            "spinneret_gate": self.gate_summary, "reduction": self.stats_summary,
            "weights": self.weights.to_dict(), "residual_audit": self.residual_audit,
            "commit_receipt": self.commit_receipt.to_dict(),
        }


def _attribution_receipt(
    batch_key: str,
    declared_line: str,
    mode: str,
    entries: Sequence[tuple[str, Sequence[TowSample], CommitReceipt]],
) -> dict[str, object]:
    """Build the deterministic attribution receipt for an adjudicated payload.

    The digest covers every ``sample_line -> committed_line | sample_id``
    assignment in sorted order, so upstream callers can verify exactly which
    samples were attributed to which line without re-sending the payload.
    """
    pairs: list[str] = []
    groups: list[dict[str, object]] = []
    for line_id, samples, receipt in entries:
        for smp in samples:
            pairs.append(f"{smp.line_id.strip()}->{line_id}|{smp.sample_id.strip()}")
        groups.append({
            "line_id": line_id,
            "sample_count": len(samples),
            "source_line_ids": sorted({s.line_id.strip() for s in samples}),
            "batch_key": receipt.batch_key,
            "checkpoint_id": receipt.checkpoint_id,
            "lock_version": receipt.lock_version,
            "rule_version": receipt.rule_version,
            "applied_as_active": receipt.applied_as_active,
            "active_rule_version": receipt.active_rule_version,
        })
    hasher = hashlib.sha256()
    for pair in sorted(pairs):
        hasher.update(pair.encode("utf-8") + b"\n")
    return {
        "batch_key": batch_key,
        "declared_line_id": declared_line,
        "mode": mode,
        "group_count": len(groups),
        "groups": groups,
        "attribution_digest": hasher.hexdigest()[:24],
    }


class PanCrystPipeline:
    """End-to-end orchestrator across intake, norm, gate, reduction, accum, vault, and parity."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._defaults, self._limits = load_default_configs()
        feat_names = tuple(self._defaults.get("feature_names", FEATURE_ORDER))
        sentinels = tuple(float(v) for v in self._defaults.get("sentinel_values", (-999.0, -9999.0)))
        self._default_spec = NormRuleSpec(str(self._defaults.get("rule_version", "steam-v2026.1")), feat_names, sentinels)
        self._gate_policy = GatePolicy.from_config_dict(self._limits) if self._limits else GatePolicy()
        self._ridge_alpha = float(self._defaults.get("ridge_alpha", 0.05))
        self._default_batch_size = int(self._defaults.get("default_micro_batch_size", 16))

        self.intake = TowIntakeService(feature_order=feat_names)
        self.norm = SteamNormService()
        self.gate = SpinneretGateService()
        self.reduce = CyclizeReduceService()
        self.accum = StretchAccumService()
        self.vault = FiberVaultService(db_path=db_path)
        self.parity = CrystParityService()
        if self.vault.get_active_rule() is None:
            self.vault.register_rule(self._default_spec, activate=True)

    def close(self) -> None:
        self.vault.close()

    def active_rule_spec(self, override_version: str | None = None) -> NormRuleSpec:
        if override_version:
            for rec in self.vault.list_rules():
                if rec.rule_version == override_version:
                    return _spec_from_json(rec.spec_json)
            return NormRuleSpec(override_version, self._default_spec.feature_names, self._default_spec.sentinel_values)
        active = self.vault.get_active_rule()
        return self._default_spec if active is None else _spec_from_json(active.spec_json)

    def register_rule(self, spec: NormRuleSpec, activate: bool = True) -> RuleVersionRecord:
        return self.vault.register_rule(spec, activate=activate)

    def list_checkpoints(self, line_id: str | None = None, limit: int = 20) -> list[CheckpointRecord]:
        return self.vault.list_checkpoints(line_id=line_id, limit=limit)

    def retract_late_shard(
        self, retract_key: str, shard_id: str, expected_lock_version: int | None = None,
    ) -> RetractReceipt:
        return self.vault.retract_shard(retract_key, shard_id, expected_lock_version=expected_lock_version)

    def align_samples(
        self, samples: Sequence[TowSample], batch_key: str, line_id: str = "line-A",
        rule_version: str | None = None, window: IntakeWindow | None = None,
        batch_size: int | None = None, expected_lock_version: int | None = None,
        ridge_alpha: float | None = None,
    ) -> AlignmentOutcome:
        spec = self.active_rule_spec(override_version=rule_version)
        eff_batch = self._default_batch_size if batch_size is None else batch_size
        eff_alpha = self._ridge_alpha if ridge_alpha is None else ridge_alpha

        intake_res = self.intake.ingest(samples, window=window, batch_size=eff_batch, shard_prefix=f"{batch_key}-sh")
        norm_rep = self.norm.fit_transform(intake_res.all_records(), spec)
        gate_res = self.gate.evaluate(norm_rep.records, self._gate_policy)
        by_id = {r.sample_id: r for r in norm_rep.records}
        sh_moms = [
            self.reduce.reduce_shard(
                sh.shard_id, [by_id[m.sample.sample_id] for m in sh.records if m.sample.sample_id in by_id],
                spec.rule_version, len(spec.feature_names), weight_overrides=gate_res.weight_map,
            )
            for sh in intake_res.shards
        ]
        merged = (
            self.reduce.merge_moments(sh_moms, f"{batch_key}-merged")
            if sh_moms else self.reduce.empty_moments(f"{batch_key}-empty", spec.rule_version, len(spec.feature_names))
        )
        fin = self.reduce.finalize_stats(merged)
        weights = self.accum.fit_closed_form(fin, ridge_alpha=eff_alpha)

        prev = self.vault.get_active_checkpoint(line_id)
        pre_w = (
            CalibrationWeights(prev.rule_version, prev.intercept, prev.coefficients, eff_alpha, prev.lock_version, prev.moments_digest)
            if prev is not None and prev.rule_version == spec.rule_version else None
        )
        residual = self.parity.reconcile_residuals(
            norm_rep.records, weights, pre_weights=pre_w,
            weight_overrides=gate_res.weight_map, expected_total_weight=fin.total_weight,
        )
        shard_ids = tuple(sh.shard_id for sh in intake_res.shards) or (f"{batch_key}-sh-0000",)
        rcpt = self.vault.commit_checkpoint(batch_key, line_id, weights, fin.active_count, shard_ids, expected_lock_version)
        return AlignmentOutcome(
            batch_key, line_id, spec.rule_version, intake_res.to_summary_dict(), norm_rep.to_summary_dict(),
            gate_res.to_summary_dict(), fin.to_summary_dict(), weights, residual.to_dict(), rcpt,
        )

    def align_payload(self, payload: Mapping[str, object]) -> dict[str, object]:
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list):
            raise ValueError("Request payload must include a 'samples' list")
        samples = self.intake.parse_samples(raw_samples)
        w_cfg = payload.get("window")
        window = None
        if isinstance(w_cfg, Mapping):
            allowed = w_cfg.get("allowed_zones")
            window = IntakeWindow(
                int(w_cfg.get("start_ms", 0)), int(w_cfg.get("end_ms", 9_999_999_999_999)),
                tuple(str(z) for z in allowed) if isinstance(allowed, list) else (),
            )
        rv, bs, elv = payload.get("rule_version"), payload.get("batch_size"), payload.get("expected_lock_version")
        batch_key = str(payload.get("batch_key", "batch-default"))
        declared_line = str(payload.get("line_id", "")).strip()
        rule_version = None if rv is None else str(rv)
        batch_size = None if bs is None else int(bs)
        expected_lock = None if elv is None else int(elv)

        # System-adjudicated attribution boundary: samples are grouped by their
        # own line_id so cross-line payloads can never blend statistics. A
        # uniform batch keeps the declared line for backward compatibility;
        # a mixed payload is split deterministically (sorted line order) and
        # each group is committed to its own line with a derived batch key.
        groups: dict[str, list[TowSample]] = {}
        for smp in samples:
            groups.setdefault(smp.line_id.strip() or declared_line or "line-A", []).append(smp)

        if len(groups) <= 1:
            sole_line = next(iter(groups), "") or declared_line or "line-A"
            effective_line = declared_line or sole_line
            outcome = self.align_samples(
                samples, batch_key, effective_line, rule_version, window, batch_size, expected_lock,
            )
            data = outcome.to_dict()
            data["multi_line"] = False
            data["attribution"] = _attribution_receipt(
                batch_key, effective_line, "single_line",
                [(effective_line, samples, outcome.commit_receipt)],
            )
            return data

        lines_out: dict[str, object] = {}
        entries: list[tuple[str, list[TowSample], CommitReceipt]] = []
        for line_id in sorted(groups):
            grp = groups[line_id]
            outcome = self.align_samples(
                grp, f"{batch_key}@{line_id}", line_id, rule_version, window, batch_size, expected_lock,
            )
            lines_out[line_id] = outcome.to_dict()
            entries.append((line_id, grp, outcome.commit_receipt))
        return {
            "batch_key": batch_key,
            "multi_line": True,
            "attribution": _attribution_receipt(batch_key, declared_line, "split_by_sample_line", entries),
            "lines": lines_out,
        }

    def run_fault_replay(self) -> dict[str, object]:
        """Replay six key numerical, gating, versioning, and transactional fault scenarios."""
        base = generate_synthetic_tow_samples(count=48, seed=202611)
        spec = self.active_rule_spec()
        five = self.parity.verify_five_mode_parity(base, spec, self._gate_policy, self._ridge_alpha, 8, 4, 1e-9)

        off = self.reduce.reduce_scalar_offset_series([1_000_000_000.0 + d * 1e-4 for d in (1, 2, 3, 4, 5)])
        off_ok = abs(off.variance - 2.0e-8) <= 1e-18

        ext_samples = [
            TowSample(
                f"ext-{i}", "line-ext", "zone-steam-hp", "spn-01", 1000 + i,
                {"steam_temp_c": (1.0 + i) * 1e120, "steam_pressure_kpa": (1.0 + i) * 1e-120,
                 "draw_ratio": 5.0, "residence_sec": -999.0 if i == 0 else 20.0 + i,
                 "tow_denier": 1.5 + 0.1 * i, "moisture_pct": 8.0 + 0.2 * i},
                crystallinity_pct=50.0 + i,
            )
            for i in range(6)
        ]
        ext_norm = self.norm.fit_transform(self.intake.ingest(ext_samples, batch_size=6).all_records(), spec)
        ext_ok = (
            "steam_temp_c" in ext_norm.extreme_scaled_channels
            and "steam_pressure_kpa" in ext_norm.extreme_scaled_channels
            and "draw_ratio" in ext_norm.zero_variance_channels
            and ext_norm.total_sentinels_isolated == 1
        )

        padded = list(base) + [
            TowSample("PAD_SLOT_001", "line-A", "zone-preheat", "spn-01", 1_760_000_000_000, {"steam_temp_c": 9999.0}, 99.0, is_padding=True),
            TowSample("empty-zone-001", "line-A", "", "spn-01", 1_760_000_000_000, {}, None),
        ]
        clean_res = self.align_samples(base, "replay-clean", "line-replay")
        pad_res = self.align_samples(padded, "replay-padded", "line-replay")
        pad_ok = (
            clean_res.weights.moments_digest == pad_res.weights.moments_digest
            and pad_res.intake_summary["padding_masked"] == 1
            and pad_res.intake_summary["empty_zone_masked"] == 1
        )

        cfg = AccumConfig(dim=len(spec.feature_names), accum_steps=3, max_grad_norm=2.0)
        in_v1 = self.intake.ingest(base[:12], batch_size=12).all_records()
        m_v1 = self.reduce.finalize_stats(self.reduce.reduce_shard("s1", self.norm.fit_transform(in_v1, NormRuleSpec("steam-v1")).records, "steam-v1", cfg.dim))
        m_v2 = self.reduce.finalize_stats(self.reduce.reduce_shard("s2", self.norm.fit_transform(in_v1, NormRuleSpec("steam-v2")).records, "steam-v2", cfg.dim))
        step1 = self.accum.accumulate_step(self.accum.initial_state("steam-v1", cfg.dim), self.accum.initial_weights("steam-v1", cfg.dim), m_v1, cfg)
        step2 = self.accum.accumulate_step(step1.state, step1.weights, m_v2, cfg, force_step=True)
        ver_ok = step1.state.pending_steps == 1 and step2.version_reset_triggered and step2.rule_version == "steam-v2"

        ret_target = pad_res.commit_receipt.shard_ids[0]
        ret_rcpt = self.retract_late_shard("retract-replay-001", ret_target)
        restored = self.vault.get_active_checkpoint("line-replay")
        ret_ok = restored is not None and restored.moments_digest == clean_res.weights.moments_digest and ret_rcpt.new_lock_version == pad_res.commit_receipt.lock_version + 1

        return {
            "all_passed": all((five.all_equivalent, off_ok, ext_ok, pad_ok, ver_ok, ret_ok)),
            "five_mode_parity": {"passed": five.all_equivalent, "max_weight_diff": five.max_weight_diff, "max_moment_diff": five.max_moment_diff, "digests_identical": five.digests_identical},
            "large_offset_cancellation": {"passed": off_ok, "variance": off.variance, "expected_variance": 2.0e-8},
            "extreme_scale_and_sentinel": {"passed": ext_ok, "extreme_channels": list(ext_norm.extreme_scaled_channels), "zero_variance_channels": list(ext_norm.zero_variance_channels), "sentinels_isolated": ext_norm.total_sentinels_isolated},
            "padding_empty_masking": {"passed": pad_ok, "clean_digest": clean_res.weights.moments_digest, "padded_digest": pad_res.weights.moments_digest},
            "version_upgrade_isolation": {"passed": ver_ok, "previous_rule_version": step2.previous_rule_version, "active_rule_version": step2.rule_version, "version_reset_count": step2.state.version_reset_count},
            "late_shard_retraction": {"passed": ret_ok, "retracted_shard": ret_target, "restored_checkpoint": ret_rcpt.restored_checkpoint_id, "new_lock_version": ret_rcpt.new_lock_version},
        }
