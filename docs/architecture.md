# 架构设计

## 1. 总体分层

```text
agents/                多 Agent 编排（决策、通信、协作）
        │ 统一接口 EVChargingSimulator
simulation/            平台适配器（EV2Gym / ACN-Sim）
        │ 原生 API
第三方仿真平台          EV2Gym / ACN-Sim
```

- `algorithms/`：不含 Agent 的基线/优化算法，用于对照。
- `evaluation/`：指标计算与统一评测。
- `experiments/`：实验一/二/三的入口配置与记录。
- `agentarts/`：华为 AgentArts 接入层（后续阶段实现）。

## 2. 统一仿真接口（`simulation/interface.py`）

| 方法 | 作用 | 返回 |
| --- | --- | --- |
| `reset(seed=None)` | 初始化/重置环境 | `SimState` |
| `get_state()` | 获取车辆、充电桩、充电站、变压器状态 | `SimState` |
| `step(actions)` | 执行一个仿真周期；`actions` 为每端口目标功率（kW，正充负放） | `StepResult` |
| `get_metrics()` | 获取累计评价指标 | `Metrics` |

状态字段分为：`vehicles`、`chargers`、`stations`、`transformers`、时间信息。
统一字段名、单位（kW、kWh、比例为 0–1）、ID 规则与步长单位由适配器负责转换。

### 2.1 两个平台字段差异

| 统一字段 | EV2Gym | ACN-Sim |
| --- | --- | --- |
| 车辆状态 / SOC | `EV.get_soc()`、`current_capacity` | `EV._battery._soc`、`energy_delivered` |
| 充电桩功率 | `EV_Charger.current_power_output` | `EVSE.current_pilot` / `charging_rates` |
| 站点功率 | 按 `EV_Charger` 聚合 | 按 `EVSE` 聚合 |
| 变压器/总功率约束 | `Transformer.max_power`，仅统计过载不拦截动作 | `ChargingNetwork.add_constraint`，调度须可行 |
| 放电（V2G） | 支持（`v2g_enabled`） | 不支持，统一接口中标记为模拟字段 |
| 电池退化 | 支持 | 不支持，标记为模拟字段 |
| 多站点 | 支持多站/多变压器拓扑 | 无原生多站点，需多个 `Simulator` 实例 |
| 数据来源 | 内嵌统计分布与价格数据 | ACN-Data（可离线合成事件） |

### 2.2 明确标记的模拟参数

以下字段两个平台不原生提供，必须由显式模型产生，并在 `SimState.simulated_fields`
与实验记录中标注，不得伪装成平台真实输出：

- Agent 侧：`agent_id`、消息数、通信延迟、决策延迟、故障状态（属于 AgentArts/Agent 仿真层）。
- EV2Gym：站点总功率预算（平台只做事后过载统计，需在适配器/算法层强制执行）。
- ACN-Sim：放电功率（V2G）、电池退化、用户满意度覆盖值。

## 3. 适配器计划

- `simulation/ev2gym_adapter.py`：以 EV2Gym 为主平台的主适配器（待实验一定案后实现）。
- `simulation/acnsim_adapter.py`：次级/对照适配器（ACN-Sim 的约束检查适合做基线校验）。
- `configs/`：每个实验一份 YAML，显式记录种子、场景、平台与版本。

## 4. 实验二、三的开放问题

多 Agent 架构与最终算法尚未确定，先根据 `docs/literature_review.md` 的调研结论
再定稿，不在 P0 阶段擅自写死。
