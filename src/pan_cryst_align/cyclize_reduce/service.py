from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
from typing import Mapping, Sequence

from pan_cryst_align.steam_norm.contracts import NormalizedRecord

from .contracts import ReducedSufficientStats, ScalarOffsetSummary, ShardMoments

REDUCE_PRECISION = 50
QUANT_GRID = Decimal("1e-12")


def _dec(val: str | float | int | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(val) if isinstance(val, str) else Decimal(repr(float(val)))


def _qstr(val: Decimal) -> str:
    q = val.quantize(QUANT_GRID, rounding=ROUND_HALF_EVEN)
    return format(Decimal("0.000000000000") if q == 0 else q, "f")


def _digest_centered(
    rule_version: str, active_count: int, total_w: Decimal,
    mean_x: Sequence[Decimal], var_x: Sequence[Decimal], mean_y: Decimal, var_y: Decimal,
    xtx: Sequence[Sequence[Decimal]], xty: Sequence[Decimal],
) -> str:
    h = hashlib.sha256()
    mx_s = ",".join(_qstr(v) for v in mean_x)
    vx_s = ",".join(_qstr(v) for v in var_x)
    h.update(f"rv={rule_version}|n={active_count}|w={_qstr(total_w)}|mx={mx_s}|vx={vx_s}|".encode("utf-8"))
    h.update(f"my={_qstr(mean_y)}|vy={_qstr(var_y)}|".encode("utf-8"))
    for row in xtx:
        h.update((",".join(_qstr(v) for v in row) + ";").encode("utf-8"))
    h.update(("xty=" + ",".join(_qstr(v) for v in xty)).encode("utf-8"))
    return h.hexdigest()[:20]


def _rebase(
    m: ShardMoments, target_ax: Sequence[Decimal], target_ay: Decimal,
) -> tuple[Decimal, list[Decimal], list[list[Decimal]], list[Decimal], Decimal, Decimal]:
    dim = m.dim
    w = Decimal(m.total_weight_dec)
    dx = [Decimal(m.anchor_x_dec[j]) - target_ax[j] for j in range(dim)]
    dy = Decimal(m.anchor_y_dec) - target_ay
    sx = [Decimal(v) for v in m.sum_wx_shifted_dec]
    sxx = [[Decimal(v) for v in row] for row in m.sum_wxx_shifted_dec]
    sxy = [Decimal(v) for v in m.sum_wxy_shifted_dec]
    sy, syy = Decimal(m.sum_wy_shifted_dec), Decimal(m.sum_wyy_shifted_dec)

    n_sx = [sx[j] + w * dx[j] for j in range(dim)]
    n_sxx = [[sxx[r][c] + dx[r] * sx[c] + sx[r] * dx[c] + w * dx[r] * dx[c] for c in range(dim)] for r in range(dim)]
    n_sy = sy + w * dy
    n_syy = syy + Decimal(2) * dy * sy + w * dy * dy
    n_sxy = [sxy[j] + dx[j] * sy + sx[j] * dy + w * dx[j] * dy for j in range(dim)]
    return w, n_sx, n_sxx, n_sxy, n_sy, n_syy


class CyclizeReduceService:
    """Deterministic multi-zone shard reducer using anchor-shifted Decimal(prec=50) math."""

    def __init__(self, precision: int = REDUCE_PRECISION) -> None:
        self._precision = precision

    def empty_moments(self, shard_id: str, rule_version: str, dim: int) -> ShardMoments:
        z = tuple("0" for _ in range(dim))
        return ShardMoments(shard_id, rule_version, dim, 0, "0", z, "0", z, tuple(z for _ in range(dim)), z, "0", "0", "0" * 20)

    def _center_and_pack(
        self, shard_id: str, rule_version: str, dim: int, count: int, total_w: Decimal,
        ax: Sequence[Decimal], ay: Decimal, sx: Sequence[Decimal], sxx: Sequence[Sequence[Decimal]],
        sxy: Sequence[Decimal], sy: Decimal, syy: Decimal,
    ) -> tuple[ShardMoments, list[Decimal], list[Decimal], Decimal, Decimal, list[list[Decimal]], list[Decimal]]:
        mean_x = [ax[j] + sx[j] / total_w for j in range(dim)]
        mean_y = ay + sy / total_w
        raw = ShardMoments(
            shard_id, rule_version, dim, count, str(total_w), tuple(str(v) for v in ax), str(ay),
            tuple(str(v) for v in sx), tuple(tuple(str(v) for v in r) for r in sxx),
            tuple(str(v) for v in sxy), str(sy), str(syy), "",
        )
        _, _, cxx, cxy, _, cyy = _rebase(raw, mean_x, mean_y)
        var_x = [max(Decimal(0), cxx[j][j] / total_w) for j in range(dim)]
        var_y = max(Decimal(0), cyy / total_w)
        digest = _digest_centered(rule_version, count, total_w, mean_x, var_x, mean_y, var_y, cxx, cxy)
        packed = ShardMoments(
            shard_id, rule_version, dim, count, str(total_w), tuple(str(v) for v in mean_x), str(mean_y),
            tuple("0" for _ in range(dim)), tuple(tuple(str(v) for v in r) for r in cxx),
            tuple(str(v) for v in cxy), "0", str(cyy), digest,
        )
        return packed, mean_x, var_x, mean_y, var_y, cxx, cxy

    def reduce_shard(
        self, shard_id: str, records: Sequence[NormalizedRecord], rule_version: str, dim: int,
        weight_overrides: Mapping[str, float] | None = None,
    ) -> ShardMoments:
        canonical = sorted(
            (r for r in records if r.active and r.target_y_dec is not None),
            key=lambda r: r.canonical_key_str,
        )
        usable = []
        for rec in canonical:
            w = _dec(weight_overrides.get(rec.sample_id, rec.base_weight) if weight_overrides is not None else rec.base_weight)
            if w > 0:
                usable.append((rec, w))
        if not usable:
            return self.empty_moments(shard_id, rule_version, dim)

        with localcontext() as ctx:
            ctx.prec = self._precision
            ax = [Decimal(v) for v in usable[0][0].norm_features_dec]
            ay = Decimal(usable[0][0].target_y_dec or "0")
            tw, sy, syy = Decimal(0), Decimal(0), Decimal(0)
            sx = [Decimal(0) for _ in range(dim)]
            sxx = [[Decimal(0) for _ in range(dim)] for _ in range(dim)]
            sxy = [Decimal(0) for _ in range(dim)]
            for rec, w in usable:
                dx = [Decimal(rec.norm_features_dec[j]) - ax[j] for j in range(dim)]
                dy = Decimal(rec.target_y_dec or "0") - ay
                tw += w
                sy += w * dy
                syy += w * dy * dy
                for r in range(dim):
                    wdr = w * dx[r]
                    sx[r] += wdr
                    sxy[r] += wdr * dy
                    for c in range(dim):
                        sxx[r][c] += wdr * dx[c]
            packed, *_ = self._center_and_pack(shard_id, rule_version, dim, len(usable), tw, ax, ay, sx, sxx, sxy, sy, syy)
        return packed

    def merge_moments(self, shards: Sequence[ShardMoments], merged_shard_id: str = "merged") -> ShardMoments:
        non_empty = [sh for sh in shards if not sh.is_empty()]
        if not non_empty:
            if shards:
                return self.empty_moments(merged_shard_id, shards[0].rule_version, shards[0].dim)
            raise ValueError("Cannot merge an empty sequence of shards")
        rv, dim = non_empty[0].rule_version, non_empty[0].dim
        for sh in non_empty[1:]:
            if sh.rule_version != rv or sh.dim != dim:
                raise ValueError(f"Incompatible shard metadata: {sh.rule_version}/{sh.dim} vs {rv}/{dim}")

        with localcontext() as ctx:
            ctx.prec = self._precision
            ref_ax = [Decimal(v) for v in non_empty[0].anchor_x_dec]
            ref_ay = Decimal(non_empty[0].anchor_y_dec)
            cnt, tw, sy, syy = 0, Decimal(0), Decimal(0), Decimal(0)
            sx = [Decimal(0) for _ in range(dim)]
            sxx = [[Decimal(0) for _ in range(dim)] for _ in range(dim)]
            sxy = [Decimal(0) for _ in range(dim)]
            for sh in non_empty:
                w, bsx, bsxx, bsxy, bsy, bsyy = _rebase(sh, ref_ax, ref_ay)
                cnt += sh.active_count
                tw += w
                sy += bsy
                syy += bsyy
                for r in range(dim):
                    sx[r] += bsx[r]
                    sxy[r] += bsxy[r]
                    for c in range(dim):
                        sxx[r][c] += bsxx[r][c]
            packed, *_ = self._center_and_pack(merged_shard_id, rv, dim, cnt, tw, ref_ax, ref_ay, sx, sxx, sxy, sy, syy)
        return packed

    def finalize_stats(self, moments: ShardMoments) -> ReducedSufficientStats:
        dim = moments.dim
        if moments.is_empty():
            zf, zs = tuple(0.0 for _ in range(dim)), tuple("0" for _ in range(dim))
            return ReducedSufficientStats(
                moments.rule_version, dim, 0, 0.0, zf, zf, 0.0, 0.0,
                tuple(zs for _ in range(dim)), zs, zs, "0", "0", moments.canonical_digest,
            )
        with localcontext() as ctx:
            ctx.prec = self._precision
            tw = Decimal(moments.total_weight_dec)
            ax = [Decimal(v) for v in moments.anchor_x_dec]
            ay = Decimal(moments.anchor_y_dec)
            sx = [Decimal(v) for v in moments.sum_wx_shifted_dec]
            sxx = [[Decimal(v) for v in r] for r in moments.sum_wxx_shifted_dec]
            sxy = [Decimal(v) for v in moments.sum_wxy_shifted_dec]
            sy, syy = Decimal(moments.sum_wy_shifted_dec), Decimal(moments.sum_wyy_shifted_dec)
            packed, mx, vx, my, vy, cxx, cxy = self._center_and_pack(
                moments.shard_id, moments.rule_version, dim, moments.active_count, tw, ax, ay, sx, sxx, sxy, sy, syy,
            )
        return ReducedSufficientStats(
            moments.rule_version, dim, moments.active_count, float(tw),
            tuple(float(v) for v in mx), tuple(float(v) for v in vx), float(my), float(vy),
            tuple(tuple(str(v) for v in r) for r in cxx), tuple(str(v) for v in cxy),
            tuple(str(v) for v in mx), str(my), str(tw), packed.canonical_digest,
        )

    def reduce_scalar_offset_series(
        self, values: Sequence[float | Decimal], weights: Sequence[float] | None = None,
    ) -> ScalarOffsetSummary:
        """Compute exact anchor-shifted mean/variance resistant to 1e9+delta cancellation."""
        w_list = list(weights) if weights is not None else [1.0] * len(values)
        if len(w_list) != len(values):
            raise ValueError("weights length must match values length")
        pairs = sorted(((_dec(v), _dec(w)) for v, w in zip(values, w_list) if w > 0), key=lambda p: p[0])
        if not pairs:
            return ScalarOffsetSummary(0, 0.0, 0.0, 0.0, 0.0, "0", "0", "0" * 16)
        with localcontext() as ctx:
            ctx.prec = self._precision
            anchor = pairs[0][0]
            tw, s1, s2 = Decimal(0), Decimal(0), Decimal(0)
            for val, w in pairs:
                d = val - anchor
                tw += w
                s1 += w * d
                s2 += w * d * d
            m_shift = s1 / tw
            mean_d = anchor + m_shift
            var_d = max(Decimal(0), (s2 / tw) - m_shift * m_shift)
            std_d = var_d.sqrt() if var_d > 0 else Decimal(0)
            digest = hashlib.sha256(f"{len(pairs)}|{_qstr(mean_d)}|{_qstr(var_d)}".encode("utf-8")).hexdigest()[:16]
        return ScalarOffsetSummary(len(pairs), float(tw), float(mean_d), float(var_d), float(std_d), str(mean_d), str(var_d), digest)
