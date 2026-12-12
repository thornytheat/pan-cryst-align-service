# 接口与数据契约规范 (`pan_cryst_align`)

## 1. 丝束采样数据契约 (`TowSample`)

标准特征顺序固定为 6 维：
1. `steam_temp_c`：蒸汽牵伸区温度（°C），物理合理区间 `[95.0, 260.0]`
2. `steam_pressure_kpa`：饱和蒸汽表压（kPa），物理合理区间 `[110.0, 950.0]`
3. `draw_ratio`：多区累计牵伸比，物理合理区间 `[1.05, 18.0]`
4. `residence_sec`：丝束驻留时间（s），物理合理区间 `[0.5, 180.0]`
5. `tow_denier`：原丝线密度（dtex/denier），物理合理区间 `[0.4, 6.0]`
6. `moisture_pct`：原丝含水率（%），物理合理区间 `[0.1, 35.0]`

目标字段：
- `crystallinity_pct`：XRD/DSC 测得结晶度百分比，物理合理区间 `[15.0, 92.0]`

元数据字段：
- `sample_id`（字符串，批次内唯一标识；以 `PAD_`、`DUMMY_`、`EMPTY_` 开头视为填充槽）
- `line_id`（产线标识，如 `line-A`）
- `zone_id`（牵伸温区标识，如 `zone-preheat`、`zone-steam-hp`、`zone-relax`；空串或 `IDLE` 视为空区）
- `spinneret_id`（喷丝头编号，如 `spn-01`）
- `timestamp_ms`（采样毫秒时间戳）
- `sample_weight`（正实数，默认 `1.0`；`<= 0` 或非有限数视为填充掩码）
- `is_padding`（布尔值，默认 `false`）
- `regime_tag`（工艺工况标记：`standard` 或 `high_orientation`）

## 2. 数值与事务不变量

1. **五态批不变性**：同一有效样本集在单条（`batch_size=1`）、微批、全量合批、随机乱序、多区硬分片五种拓扑下，最终中心矩摘要 `moments_digest` 必须完全一致，且回归截距与系数最大绝对偏差 `<= 1e-9`。
2. **大偏置抗抵消**：对 `1e9 + delta` 级偏移序列，方差误差严格受控，避免双精度平方差失真。
3. **极端量级与零方差安全**：`1e120` 与 `1e-120` 通道归一化后无 `NaN`/`Inf` 且无量纲分布与原尺度等价；恒定通道输出 `0.0`。
4. **规则版本隔离**：不同 `rule_version` 的分片禁止直接合并；梯度累积器检测到规则换版时必须立即清零挂起梯度并重置基线权重。
5. **幂等与并发锁**：
   - 相同 `batch_key` + 相同负载哈希重复提交返回 `replayed=true` 与原回执，不递增 `lock_version`。
   - 相同 `batch_key` + 不同负载哈希返回 `409 Conflict`（`idempotency_conflict`）。
   - `expected_lock_version` 与库内当前版本号不匹配返回 `409 Conflict`（`optimistic_lock_conflict`）。
6. **规则时序防倒灌**：每条规则在首次注册时获得单调递增的 `rule_seq`。提交检查点时，若提交权重的 `rule_seq` 小于当前激活检查点所属规则的 `rule_seq`，该提交以 `stale` 状态落库审计（`applied_as_active=false`，回执携带留任的 `active_rule_version`），**绝不顶替新版结果**；同版本或更新版本正常生效。
7. **跨线归属裁定**：`align` 负载按样本自身 `line_id` 确定性分组。单组保持声明产线兼容语义；多组时按产线字典序拆分为独立子批，各自以 `{batch_key}@{line_id}` 派生键提交，响应携带 `attribution` 核对回执（含逐组 `sample_count`、`source_line_ids`、`checkpoint_id` 与集合级 `attribution_digest`）。任何样本不会被丢弃或跨线混合。
8. **乱序更正唯一性**：撤回分片仅使其所属检查点及其派生恢复副本（`origin_checkpoint_id` 链）递归失效，随后从**最新仍有效**（`active`/`superseded`）的检查点恢复激活状态。最终激活结果只取决于已撤回分片集合，与撤回到达顺序无关；`stale` 检查点永不作为恢复来源。

## 3. HTTP API 规范

### `GET /healthz`
- `200 OK`：`{"status": "ok", "service": "pan_cryst_align", "journal_mode": "wal", "active_rule_version": "steam-v2026.1"}`

### `GET /routes`
- `200 OK`：返回所有已注册端点的 `method`、`path`、`summary` 列表。

### `POST /api/v1/tow/align`
请求体示例：
```json
{
  "batch_key": "lineA-20261210-001",
  "line_id": "line-A",
  "rule_version": "steam-v2026.1",
  "batch_size": 16,
  "expected_lock_version": 0,
  "samples": [
    {
      "sample_id": "tow-00001",
      "line_id": "line-A",
      "zone_id": "zone-steam-hp",
      "spinneret_id": "spn-01",
      "timestamp_ms": 1760000000000,
      "features": {
        "steam_temp_c": 175.0,
        "steam_pressure_kpa": 340.0,
        "draw_ratio": 5.4,
        "residence_sec": 30.0,
        "tow_denier": 1.55,
        "moisture_pct": 8.2
      },
      "crystallinity_pct": 56.4
    }
  ]
}
```
响应 `200 OK`：包含 `intake`、`normalization`、`spinneret_gate`、`reduction`、`weights`、`residual_audit` 与 `commit_receipt`，并附加：
- `multi_line`：是否触发了跨线拆分；
- `attribution`：归属核对回执（`mode`、`group_count`、逐组 `groups`、`attribution_digest`）；
- 跨线拆分时报文改为 `lines: {line_id: <单线结果>}` 映射，各组结果结构与单线一致。

`commit_receipt` 额外字段：`applied_as_active`（旧规则提交为 `false`）与 `active_rule_version`（提交后实际留任/生效的规则版本）。

### `GET /api/v1/tow/checkpoints?line_id=line-A&limit=20`
- `200 OK`：按 `lock_version` 倒序返回检查点数组与总数。

### `POST /api/v1/tow/retract`
请求体：`{"retract_key": "ret-001", "shard_id": "lineA-20261210-001-sh-0000", "expected_lock_version": 1}`
- `200 OK`：返回原子回滚后的 `restored_checkpoint_id` 与递增后的 `new_lock_version`。
- `404 Not Found`：目标分片不存在或已撤回。
- `409 Conflict`：乐观锁版本冲突。

### `POST /api/v1/tow/rules`
请求体：`{"rule_version": "steam-v2026.2", "activate": true, "sentinel_values": [-999.0, -9999.0]}`
- `201 Created`：返回持久化后的规则记录（含单调递增的 `rule_seq`）。

### 并发与可用性保证
- 服务基于 `ThreadingHTTPServer` 多线程处理；持久层单连接由可重入锁串行化事务，并发上报叠加在线换版不会产生 `5xx` 或连接中断。
- 未预期的内部异常一律映射为 JSON `500`（`internal_error` / `storage_error`），处理线程与监听套接字永不崩溃。

## 4. CLI 接口规范

- `python3 -m pan_cryst_align demo [--db PATH] [--count N]`
- `python3 -m pan_cryst_align bench [--items N] [--batches B] [--seed S]`
- `python3 -m pan_cryst_align fault-replay [--db PATH]`
- `python3 -m pan_cryst_align serve [--host HOST] [--port PORT] [--db PATH]`

## 5. 二期契约预留说明

- `POST /api/v1/tow/align` 后续可平滑新增可选字段 `shadow_rule_version` 用于旁路残差对比而不影响现有返回结构。
- `POST /api/v1/tow/retract` 后续可支持可选 `mode: "rollback" | "incremental_subtract"` 参数，默认保持当前原子回滚语义。
