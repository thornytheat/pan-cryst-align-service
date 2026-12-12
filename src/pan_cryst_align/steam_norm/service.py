from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from pan_cryst_align.tow_intake.contracts import MaskedRecord

from .contracts import ChannelScale, NormBatchReport, NormRuleSpec, NormalizedRecord

DEC_PRECISION = 56


def is_sentinel_value(value: float | None, sentinels: Sequence[float]) -> bool:
    """Return True when value is missing, non-finite, or matches a sensor sentinel."""
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return True
    return any(math.isclose(value, s, rel_tol=1e-9, abs_tol=1e-9) for s in sentinels)


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _choose_scale_exponent(values: Sequence[float], threshold: int) -> tuple[int, bool]:
    max_abs = max((abs(v) for v in values), default=0.0)
    if max_abs == 0.0:
        return 0, False
    _, exp = math.frexp(max_abs)
    return (exp, True) if abs(exp) >= threshold else (0, False)


def _rescale(value: float, scale_exp: int) -> float:
    return float(value) if scale_exp == 0 else math.ldexp(float(value), -scale_exp)


class SteamNormService:
    """Versioned steam-zone feature normalizer with sentinel and extreme-scale guards."""

    def __init__(self, precision: int = DEC_PRECISION) -> None:
        self._precision = precision

    def fit_scales(self, records: Sequence[MaskedRecord], spec: NormRuleSpec) -> tuple[ChannelScale, ...]:
        active = [r for r in records if r.active]
        scales: list[ChannelScale] = []
        for col, fname in enumerate(spec.feature_names):
            valid_vals: list[float] = []
            sent_cnt = 0
            for rec in active:
                val = rec.ordered_values[col] if col < len(rec.ordered_values) else None
                if is_sentinel_value(val, spec.sentinel_values):
                    sent_cnt += 1
                else:
                    valid_vals.append(float(val))  # type: ignore[arg-type]

            if not valid_vals:
                scales.append(ChannelScale(fname, 0, sent_cnt, "0", "1", 0, True, False))
                continue

            scale_exp, extreme = _choose_scale_exponent(valid_vals, spec.extreme_exp_threshold)
            with localcontext() as ctx:
                ctx.prec = self._precision
                dec_vals = [_dec(_rescale(v, scale_exp)) for v in valid_vals]
                anchor = dec_vals[0]
                n_dec = Decimal(len(dec_vals))
                mean_dec = anchor + sum((v - anchor for v in dec_vals), Decimal(0)) / n_dec
                var_dec = sum(((v - mean_dec) ** 2 for v in dec_vals), Decimal(0)) / n_dec
                zero_var = var_dec <= Decimal(repr(spec.variance_floor))
                std_dec = Decimal(1) if zero_var else var_dec.sqrt()
            scales.append(ChannelScale(
                fname, len(valid_vals), sent_cnt, str(mean_dec), str(std_dec), scale_exp, zero_var, extreme,
            ))
        return tuple(scales)

    def transform_records(
        self, records: Sequence[MaskedRecord], spec: NormRuleSpec, scales: Sequence[ChannelScale],
    ) -> NormBatchReport:
        if len(scales) != len(spec.feature_names):
            raise ValueError("Scale count must match spec feature_names length")
        out: list[NormalizedRecord] = []
        with localcontext() as ctx:
            ctx.prec = self._precision
            means = [Decimal(ch.mean_scaled_dec) for ch in scales]
            stds = [Decimal(ch.std_scaled_dec) for ch in scales]
            clip = Decimal(repr(spec.clip_z_abs)) if spec.clip_z_abs is not None else None
            for rec in records:
                smp = rec.sample
                nf: list[float] = []
                nd: list[str] = []
                vm: list[bool] = []
                valid_feats = 0
                for col, ch in enumerate(scales):
                    raw = rec.ordered_values[col] if col < len(rec.ordered_values) else None
                    if not rec.active or is_sentinel_value(raw, spec.sentinel_values):
                        vm.append(False)
                        nf.append(0.0)
                        nd.append("0")
                        continue
                    vm.append(True)
                    valid_feats += 1
                    if ch.zero_variance:
                        z = Decimal(0)
                    else:
                        z = (_dec(_rescale(float(raw), ch.scale_exp)) - means[col]) / stds[col]  # type: ignore[arg-type]
                        if clip is not None:
                            z = max(-clip, min(clip, z))
                    nd.append(str(z))
                    nf.append(float(z))

                t_raw = smp.crystallinity_pct
                t_ok = not is_sentinel_value(t_raw, spec.sentinel_values)
                ty = float(t_raw) if (t_ok and t_raw is not None) else None
                ty_dec = str(_dec(ty)) if ty is not None else None
                is_act = bool(rec.active and valid_feats > 0 and t_ok)
                out.append(NormalizedRecord(
                    rec.canonical_key_str, smp.sample_id, smp.line_id, smp.zone_id, smp.spinneret_id,
                    smp.timestamp_ms, spec.rule_version, is_act, tuple(nf), tuple(nd), tuple(vm),
                    ty, ty_dec, rec.effective_weight if is_act else 0.0, smp.regime_tag, rec.ordered_values,
                ))
        return NormBatchReport(
            rule_version=spec.rule_version, channels=tuple(scales), records=tuple(out),
            total_sentinels_isolated=sum(c.sentinel_count for c in scales),
            zero_variance_channels=tuple(c.feature_name for c in scales if c.zero_variance),
            extreme_scaled_channels=tuple(c.feature_name for c in scales if c.extreme_scaled),
        )

    def fit_transform(self, records: Sequence[MaskedRecord], spec: NormRuleSpec) -> NormBatchReport:
        return self.transform_records(records, spec, self.fit_scales(records, spec))
