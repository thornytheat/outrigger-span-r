# 接口契约与数值规范 (`outrigger_span_r`)

## 1. 输入数据契约 (`OutriggerCandidate`)

每条消防云梯车候选支腿构型记录包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `incident_id` | `str` | 警情编号（规范排序第一主键） |
| `truck_unit` | `str` | 云梯车编队编号（规范排序第二主键） |
| `brigade_id` | `str` | 所属消防中队标识 |
| `pad_config_id` | `str` | 支腿展开构型方案编号（规范排序第三主键） |
| `survey_ts_ms` | `int` | 现场勘察毫秒时间戳（规范排序第四主键） |
| `rule_version` | `str` | 绑定的安全规则代次（如 `fire-span-v1`、`fire-span-v2`） |
| `jack_slots` | `list[JackPadReading]` | 液压支腿槽位数组，支持 `active=false` 或 `is_padding=true` 占位槽 |
| `slope_deg` | `float \| None` | 地面倾角（度），支持缺失与哨兵码隔离 |
| `wind_moment_knm` | `float \| None` | 阵风倾覆力矩（kN·m），支持缺失与哨兵码隔离 |
| `nominal_span_m` | `float` | 额定满展跨距（米） |
| `lane_profile` | `str` | 道路形态：`avenue` / `courtyard` / `narrow_alley` / `bridge_deck` |
| `asymmetric_allowed` | `bool` | 是否经现场指挥确认允许单侧不对称展开 |
| `counter_moment_ratio` | `float` | 抗倾覆安全系数（窄巷保护要求 `>= 1.35`） |
| `target_safety_rank` | `float` | 标注或复核安全评分目标，裁剪至 `[0.0, 1.0]` |
| `shard_id` | `str` | 分队上传分片标识，用于异常分片隔离与迟到撤回 |

## 2. 特征维度与安全阈值

标准化特征向量固定 5 维，与 `config/span_profiles.json` 对齐：

1. `bearing_kpa`：有效激活支腿平均承载压应力（kPa）
2. `slope_deg`：地面倾角（deg）
3. `wind_moment_knm`：阵风倾覆力矩（kN·m）
4. `span_ratio`：有效激活支腿平均双侧展开跨距比
5. `pad_utilization`：有效激活支脚垫板面积利用率

默认哨兵值集合为 `{-999.0, -9999.0, -99999.0}`，安全阈值位于 `config/bearing_limits.json`：
- 空洞塌陷硬否决：`min_active_bearing_kpa < 22.0`
- 倾角硬否决：`abs(slope_deg) >= 11.0`
- 耦合塌陷倾角硬否决：`min_active_bearing_kpa < 48.0` 且 `abs(slope_deg) >= 8.5`
- 阵风力矩硬否决：`wind_moment_knm > 260.0`
- 窄巷单侧不对称保护：`lane_profile == "narrow_alley"`、`asymmetric_allowed == true`、`min_active_bearing_kpa >= 120.0`、`abs(slope_deg) <= 4.2`、`counter_moment_ratio >= 1.35`，受保护权重不低于 `0.45`。

## 3. HTTP API 规范

服务默认监听 `8080`，宿主机容器映射端口 `18561`。

### `GET /healthz`
返回 `200 OK`，包含 `status`、`service`、`journal_mode`、`active_rule_version`、`active_revision`。

### `GET /routes`
返回 `200 OK` 与全部注册端点元数据列表。

### `POST /ladder/outriggers/rank`
请求体：
```json
{
  "rule_version": "fire-span-v2",
  "batch_id": "dispatch-2026-01",
  "idempotency_key": "idem-dispatch-01",
  "micro_batch_size": 4,
  "expected_revision": 1,
  "window": {"start_ms": 1710000000000, "end_ms": 1710000060000},
  "candidates": []
}
```
返回 `200 OK`，包含 `idempotent_replay`、`new_revision`、`rational_digest`、`updated_weights`、`vetoed_count`、`protected_narrow_alley_count`、`quarantined_shards`、`reconciliation` 与 `ranked_candidates`。
- 重复 `idempotency_key`（同一勘察窗）返回 `200 OK` 且 `idempotent_replay: true`，不重复步进权重。
- 同一 `idempotency_key` 复用于**不同勘察窗**返回 `409 Conflict`（`code=idempotency_scope_conflict`），不会再静默返回旧窗榜单；并发撞号下只有一单提交成功，其余走幂等重放或冲突。
- 过时 `expected_revision` 返回 `409 Conflict`。
- 样本 `rule_version` 不一致返回 `422 Unprocessable Entity`。
- 携带 `window` 时，响应额外给出 `window_anchor_revision`、`window_active_sample_count`、`window_new_sample_count`、`window_suppressed_duplicate_count`、`held_candidates`、`admitted_to_board_count`、`held_vetoed_count`、`held_missing_under_alarm_count`、`released_narrow_alley_count` 与 `open_alarm_shards`。被扣留（held）构型不会出现在 `ranked_candidates` 中，训练权重为 0。
- 同窗拆批、乱序、重试：每个规范键样本在窗口账本中只计一次，整窗从锚点检查点重放为单步，权重、`rational_digest` 与榜单与一次性整批提交逐位一致。

### `GET /ladder/alarms?rule_version=...&status=open|cleared`
返回分片安全告警清单。硬否决（塌陷、倾角、耦合尖峰、风载）会在所属分片上打开持久 `open` 告警；告警未排清期间，该分片内含缺失/哨兵补全通道的构型被系统扣留，不得进榜或参与训练。

### `POST /ladder/alarms/clear`
请求体：`{"shard_id": "shard-brigade-harbor", "reason": "onsite_investigation_cleared", "rule_version": "fire-span-v2"}`。
现场排清后关闭该分片当前 `open` 告警；对不存在或无未决告警的分片返回 `404 Not Found`。排清仅对之后新勘察窗进入的样本生效，历史窗口的扣留记录保留用于审计。


### `GET /ladder/journal?limit=20`
返回当前 WAL 摘要、安全规则列表、近期批次幂等回执与权重检查点。

### `POST /ladder/shards/retract`
请求体：`{"shard_id": "shard-brigade-harbor", "reason": "sensor_recalibration"}`。
标记分片撤回并从锚点检查点重放剩余有效分片，返回 `restored_weights` 与 `new_revision`。

### `POST /ladder/rules`
请求体：`{"rule_version": "fire-span-v3", "weights": [0.4, -0.5, -0.3, 0.5, 0.25], "expected_revision": 0}`。
新建规则或按乐观锁更新既有规则，版本冲突返回 `409 Conflict`。

## 4. CLI 命令规范

- `python3 -m outrigger_span_r demo [--db PATH]`：运行演示并输出五态一致性报告 JSON。
- `python3 -m outrigger_span_r bench [--sites N] [--batch-size K] [--rule-version VER]`：输出包含 `throughput`、`p50_ms`、`p95_ms`、`peak_kb` 的基准 JSON。
- `python3 -m outrigger_span_r fault-replay [--db PATH]`：回放空洞、哨兵、窄巷保护与分片撤回回滚校验。
- `python3 -m outrigger_span_r serve [--host HOST] [--port PORT] [--db PATH]`：启动 HTTP 服务。

## 5. 二期扩展接口约定

- 规则代次扩展可通过 `POST /ladder/rules` 携带自定义 `baselines` 与 `scales` 注册新代次，无需停机。
- 审计对账模块 `ChassisAuditService` 预留 `reconcile_rankings` 与 `verify_five_mode_parity` 公开契约，二期可直接对接多车协同离线回测任务。
