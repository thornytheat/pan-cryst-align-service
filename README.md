> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 聚丙烯腈原丝蒸汽牵伸结晶度微批分片聚合与数值对齐 (`pan_cryst_align`)

面向聚丙烯腈（PAN）碳纤维原丝多区蒸汽牵伸产线的批不变统计聚合与结晶度回归校准服务。项目完全基于 **Python 3.11 标准库**实现（零第三方依赖），将丝束采样批次转化为多区牵伸环化结晶度回归权重、残差对账报告与可审计的 SQLite WAL 检查点。

## 本机纯 Python 快速验证与 CLI 探测

无需任何虚拟环境或外部依赖安装，直接在项目根目录运行测试套件与内置命令行诊断工具：

```bash
# 运行完整单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若本机已安装 pytest，也可直接运行
PYTHONPATH=src pytest -q

# 运行端到端演示（合成多区蒸汽牵伸批次 + 五态等价验证）
PYTHONPATH=src python3 -m pan_cryst_align demo

# 运行 O(N) 吞吐量、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m pan_cryst_align bench --items 600 --batches 12

# 运行故障回放（五态等价、大偏置精度、极端量级、掩码隔离、换版清零、迟到分片撤回）
PYTHONPATH=src python3 -m pan_cryst_align fault-replay

# 启动本机 HTTP API 服务
PYTHONPATH=src python3 -m pan_cryst_align serve --host 127.0.0.1 --port 8080 --db ./fiber_vault.sqlite3
```

## 系统模块与分层边界

源码采用 `src/pan_cryst_align/` 包布局，七个物理独立的业务子包组成严格无环依赖图（DAG），跨模块仅通过各自的 `contracts.py` 与 `service.py` 门面协作：

- `tow_intake`：多区丝束采样接入、时间窗与温区裁剪、填充槽/空区掩码隔离、规范总序键构建与微批分片切分。
- `steam_norm`：版本化蒸汽温压/牵伸比特征归一化、传感器哨兵值（`-999` / `NaN` / `Inf`）隔离、极端量级（`1e120` / `1e-120`）指数重标定与零方差通道保护。
- `cyclize_reduce`：多牵伸槽分片确定性归约，基于规范排序与锚点平移高精度 `Decimal(prec=50)` 中心矩合并，确保单条、微批、合批、乱序、分片五种拓扑严格等价。
- `spinneret_gate`：蒸汽牵伸物理上下界拦截、基于稳健中位绝对偏差的离群喷丝头降权隔离，以及高取向高牵伸长尾工况权重保留裁决。
- `stretch_accum`：规则版本锁定的微批梯度累积、换版自动清零隔离、L2 梯度范数裁剪，以及带 Ridge 正则的结晶度闭式回归求解。
- `fiber_vault`：SQLite WAL 事务持久层，管理规则版本表（含单调 `rule_seq` 时序）、丝束检查点快照、幂等提交回执、乐观锁版本号与迟到分片原子撤回回滚。单连接由可重入锁串行化，多线程并发上报叠加在线换版零崩溃；旧规则提交以 `stale` 落库审计、绝不顶替新版激活检查点；撤回按 `origin` 派生链递归失效并从最新有效检查点确定性恢复，乱序更正结果唯一。
- `cryst_parity`：批前/批后结晶度残差对账、五态等价对拍校验与线性扩展吞吐/P95/内存基准。

## HTTP API 与配置文件

服务基于标准库 `http.server.ThreadingHTTPServer` 暴露以下 JSON 端点：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 探活检查，返回服务状态、SQLite 日志模式与当前激活规则版本 |
| `GET` | `/routes` | 返回全部可用路由清单 |
| `POST` | `/api/v1/tow/align` | 接收丝束微批采样数据，执行归一化、门控、分片归约、回归校准与事务提交；跨线混投按样本 `line_id` 自动拆分并附 `attribution` 归属核对回执 |
| `GET` | `/api/v1/tow/checkpoints` | 按产线 `line_id` 查询历史与当前有效检查点列表 |
| `POST` | `/api/v1/tow/retract` | 按 `retract_key` 与 `shard_id` 撤回迟到分片并原子回滚检查点 |
| `POST` | `/api/v1/tow/rules` | 注册或切换版本化蒸汽归一化规则 |

默认参数与蒸汽牵伸区物理边界分别位于 [config/tow_defaults.json](config/tow_defaults.json) 与 [config/zone_limits.json](config/zone_limits.json)，架构设计与接口契约详见 [docs/DESIGN.md](docs/DESIGN.md) 和 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器化部署

如需在隔离容器中运行 HTTP API 服务（宿主机端口映射 `18540 -> 8080`），可使用项目自带的单容器配置：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18540/healthz
```
