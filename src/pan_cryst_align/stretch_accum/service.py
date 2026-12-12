from __future__ import annotations

from decimal import Decimal, localcontext
import math

from pan_cryst_align.cyclize_reduce.contracts import ReducedSufficientStats

from .contracts import AccumConfig, AccumStepReceipt, CalibrationWeights, GradientAccumState

SOLVE_PRECISION = 50


def _solve_linear_decimal(matrix: list[list[Decimal]], rhs: list[Decimal]) -> list[Decimal]:
    n = len(rhs)
    aug = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < Decimal("1e-42"):
            continue
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pval = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pval
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [Decimal(0) if abs(aug[i][i]) < Decimal("1e-42") else aug[i][n] for i in range(n)]


def solve_ridge_from_stats(
    stats: ReducedSufficientStats, ridge_alpha: float = 0.05, step_count: int = 1,
) -> CalibrationWeights:
    """Solve exact Ridge crystallinity regression from reduced centered sufficient stats."""
    dim = stats.dim
    if stats.active_count == 0 or Decimal(stats.total_weight_dec) <= 0:
        return CalibrationWeights(stats.rule_version, 0.0, tuple(0.0 for _ in range(dim)), ridge_alpha, step_count, stats.moments_digest)

    with localcontext() as ctx:
        ctx.prec = SOLVE_PRECISION
        total_w = Decimal(stats.total_weight_dec)
        reg = Decimal(repr(float(ridge_alpha))) * total_w
        mat = [[Decimal(stats.xtx_centered_dec[r][c]) for c in range(dim)] for r in range(dim)]
        for i in range(dim):
            mat[i][i] += reg
        rhs = [Decimal(stats.xty_centered_dec[i]) for i in range(dim)]
        beta = _solve_linear_decimal(mat, rhs)
        mean_x = [Decimal(v) for v in stats.mean_x_dec]
        intercept_dec = Decimal(stats.mean_y_dec) - sum((beta[i] * mean_x[i] for i in range(dim)), Decimal(0))

    return CalibrationWeights(
        stats.rule_version, float(intercept_dec), tuple(float(v) for v in beta),
        ridge_alpha, step_count, stats.moments_digest,
    )


class StretchAccumService:
    """Rule-version-locked micro-batch gradient accumulator with L2 clipping."""

    def __init__(self, precision: int = SOLVE_PRECISION) -> None:
        self._precision = precision

    def initial_state(self, rule_version: str, dim: int, resets: int = 0) -> GradientAccumState:
        return GradientAccumState(rule_version, 0, "0", "0", tuple("0" for _ in range(dim)), resets, 0.0)

    def initial_weights(
        self, rule_version: str, dim: int, ridge_alpha: float = 0.05, intercept: float = 55.0,
    ) -> CalibrationWeights:
        return CalibrationWeights(rule_version, intercept, tuple(0.0 for _ in range(dim)), ridge_alpha, 0, "0" * 20)

    def fit_closed_form(self, stats: ReducedSufficientStats, ridge_alpha: float = 0.05) -> CalibrationWeights:
        return solve_ridge_from_stats(stats, ridge_alpha=ridge_alpha, step_count=1)

    def _batch_gradient(
        self, weights: CalibrationWeights, stats: ReducedSufficientStats, ridge_alpha: float,
    ) -> tuple[Decimal, list[Decimal], Decimal]:
        dim = stats.dim
        with localcontext() as ctx:
            ctx.prec = self._precision
            tw = Decimal(stats.total_weight_dec)
            if tw <= 0:
                return Decimal(0), [Decimal(0) for _ in range(dim)], Decimal(0)
            b0 = Decimal(repr(weights.intercept))
            beta = [Decimal(repr(v)) for v in weights.coefficients]
            mx = [Decimal(v) for v in stats.mean_x_dec]
            xtx = [[Decimal(stats.xtx_centered_dec[r][c]) for c in range(dim)] for r in range(dim)]
            xty = [Decimal(stats.xty_centered_dec[i]) for i in range(dim)]
            alpha = Decimal(repr(float(ridge_alpha)))
            grad_b0 = tw * (b0 + sum((beta[i] * mx[i] for i in range(dim)), Decimal(0)) - Decimal(stats.mean_y_dec))
            grad_beta = [
                sum((xtx[j][k] * beta[k] for k in range(dim)), Decimal(0)) - xty[j] + mx[j] * grad_b0 + alpha * tw * beta[j]
                for j in range(dim)
            ]
            return grad_b0, grad_beta, tw

    def accumulate_step(
        self, state: GradientAccumState, weights: CalibrationWeights,
        micro_stats: ReducedSufficientStats, config: AccumConfig, force_step: bool = False,
    ) -> AccumStepReceipt:
        dim = micro_stats.dim
        version_reset, prev_ver = False, None
        st, w = state, weights

        if micro_stats.rule_version != state.rule_version:
            version_reset, prev_ver = True, state.rule_version
            st = self.initial_state(micro_stats.rule_version, dim, resets=state.version_reset_count + 1)
            w = self.initial_weights(
                micro_stats.rule_version, dim, config.ridge_alpha,
                intercept=micro_stats.mean_y if micro_stats.active_count > 0 else 55.0,
            )
        elif w.rule_version != micro_stats.rule_version:
            raise ValueError(f"Weights rule version {w.rule_version} != {micro_stats.rule_version}")

        if micro_stats.active_count == 0:
            return AccumStepReceipt(st.rule_version, version_reset, prev_ver, False, 0.0, 0.0, False, w, st)

        gb0, gbeta, bw = self._batch_gradient(w, micro_stats, config.ridge_alpha)
        with localcontext() as ctx:
            ctx.prec = self._precision
            acc_w = Decimal(st.pending_weight_dec) + bw
            acc_gb0 = Decimal(st.grad_intercept_dec) + gb0
            acc_gbeta = [Decimal(st.grad_coeffs_dec[j]) + gbeta[j] for j in range(dim)]
            next_pending = st.pending_steps + 1

            if not (force_step or next_pending >= config.accum_steps):
                nxt = GradientAccumState(
                    st.rule_version, next_pending, str(acc_w), str(acc_gb0),
                    tuple(str(v) for v in acc_gbeta), st.version_reset_count, st.last_clipped_norm,
                )
                return AccumStepReceipt(st.rule_version, version_reset, prev_ver, False, 0.0, 0.0, False, w, nxt)

            avg_gb0 = acc_gb0 / acc_w
            avg_gbeta = [v / acc_w for v in acc_gbeta]
            sq_norm = avg_gb0 * avg_gb0 + sum((v * v for v in avg_gbeta), Decimal(0))
            norm_before = float(sq_norm.sqrt()) if sq_norm > 0 else 0.0
            max_n = float(config.max_grad_norm)
            if max_n > 0.0 and norm_before > max_n:
                scale = Decimal(repr(max_n)) / sq_norm.sqrt()
                avg_gb0 *= scale
                avg_gbeta = [v * scale for v in avg_gbeta]
                norm_after, clipped = max_n, True
            else:
                norm_after, clipped = norm_before, False

            lr = Decimal(repr(config.learning_rate))
            new_b0 = Decimal(repr(w.intercept)) - lr * avg_gb0
            new_beta = [Decimal(repr(w.coefficients[j])) - lr * avg_gbeta[j] for j in range(dim)]
            if not math.isfinite(float(new_b0)) or any(not math.isfinite(float(v)) for v in new_beta):
                raise ArithmeticError("Non-finite parameter update encountered")

        upd_w = CalibrationWeights(
            st.rule_version, float(new_b0), tuple(float(v) for v in new_beta),
            config.ridge_alpha, w.step_count + 1, micro_stats.moments_digest,
        )
        flushed = GradientAccumState(
            st.rule_version, 0, "0", "0", tuple("0" for _ in range(dim)),
            st.version_reset_count, norm_after,
        )
        return AccumStepReceipt(
            st.rule_version, version_reset, prev_ver, True,
            round(norm_before, 8), round(norm_after, 8), clipped, upd_w, flushed,
        )
