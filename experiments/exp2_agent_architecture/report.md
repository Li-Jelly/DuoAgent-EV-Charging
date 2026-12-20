# 实验二报告：扁平式 vs 分层式多 Agent 架构对比

日期：2026-12-20  
项目：https://github.com/Li-Jelly/DuoAgent-EV-Charging （分支 `feature/exp2-agent-architecture`）  
目录：`experiments/exp2_agent_architecture/`

## 1. 摘要与结论

在 EV2Gym 单充电站（5 端口、11 辆 EV、8 kW 变压器）场景下，配对运行 **flat（5 个 Charger Agent）** 与 **hierarchical（5 个 Charger Agent + 1 个 Station Manager Agent）** 两种架构，各 10 个随机种子（0–9），共 20 次完整仿真。

核心结论：

1. **调度效果完全相同**：由于两种架构使用同一本地请求、同一共享分配内核和同一安全层，10 个 seed 下两种架构的动作序列哈希完全一致（`same_actions_hash=true, max_action_diff=0`），所有调度效果指标逐 seed 相同。需求满足率均为 **0.7506 ± 0.0837**，未满足电量均为 **41.77 ± 15.15 kWh**，完全满足车辆比例均为 **0.4836 ± 0.1199**，功率约束违反均为 **0**。
2. **分层架构运行开销显著更低**：平均单步决策耗时 flat **6.024 ms** vs hierarchical **1.473 ms**（flat 约为 hierarchical 的 **4.09 倍**）；总决策耗时 0.578 s vs 0.141 s；内核调用 5 次/步 vs 1 次/步；总内核耗时 0.501 s vs 0.112 s（约 **4.49 倍**）。
3. **分层架构通信开销约为扁平架构的 1/2 ~ 1/3**：每步消息数 **20 vs 10**；每步传输数据量 **6938 vs 2372 bytes**（约 **2.92 倍**）；全程消息 1920 vs 960 条，字节 666 KB vs 228 KB。
4. **架构选择取决于规模与约束**：本实验规模（5 个充电桩）下，分层架构以增加 1 个 Manager Agent 和中心串行依赖为代价，换取更低的协调/计算/通信开销；扁平架构无单点、Agent 数更少，但全对全通信随桩数按 O(N²) 增长、且每个 Agent 重复运行分配内核。本实验**不预设分层一定更好**，详见第 6 节适用场景。

## 2. 实验环境与控制变量

| 项目 | 取值 |
| --- | --- |
| EV2Gym | 本地 `/home/ljj/sim-validation/EV2Gym`，commit `55ef368`（v2.0.0） |
| Python | 3.10.22（独立 venv：`/home/ljj/sim-validation/venv-ev2gym`） |
| 依赖版本 | numpy 1.24.0、pandas 2.0.0、scipy 1.15.3、gymnasium 1.0.0 |
| 场景配置 | **复用** `experiments/exp1_dynamic_allocation/config.yaml`（单站 5 端口、11 EV、8 kW 变压器、24 h、15 min 步长、`spawn_multiplier=80`、V2G 关闭、无不可控负荷/光伏） |
| 随机种子 | 配对 seed 0,1,...,9（每 seed 下两种架构各自重建环境并 `reset(seed)`） |
| 每轮时长 | 96 步 × 15 min = 24 h |
| 运行方式 | 同一台机器、同一 Python 进程顺序执行；无额外 CPU/内存分配 |

**与实验一的区别（重要）**：实验二为满足“Charger Agent 仅获取本地车辆/充电桩状态”，共享内核只对**当前已连接车辆**做滚动时域 LP（myopic active-EV horizon），不读取未来到达车辆信息；因此绝对满足率低于实验一的全景 RH-LP（实验一 seed 0 约 0.7088，本实验 seed 0 为 0.6166）。两种架构使用**同一个**内核实现，比较仍严格公平。

## 3. 架构设计

详细设计、消息格式、流程图（Mermaid）见 `design.md`，流程图另见 `architecture_diagram.png`。

### 3.1 统一接口与共享组件

- `Agent` 抽象基类：`send() / receive()`（通过 `MessageBus` 序列化为 JSON 字节）
- `ChargerAgent`：观察自己端口/车辆 → 生成 `LocalRequest`（`requested_kw` 由本地车辆和充电桩约束决定）→ 在收到的预算内执行 `apply_budget()`
- `StationManagerAgent`（仅分层）：汇总 5 份 `state_report` → 调用共享内核 → 向 5 个 ChargerAgent 下发 `budget_grant`
- `SharedAllocationKernel`（两种架构共用）：滚动时域 LP，SciPy `linprog`（HiGHS），约束包括全站 8 kW 上限（预留 0.01 kW 数值余量）和每车剩余电量需求
- `apply_power_limit`（两种架构共用）：与实验一相同的变压器安全层（预测功率 + 二分缩放），实测违反 0 次

### 3.2 架构 A：扁平式

1. 5 个 ChargerAgent 各自观察本地状态并构造 `power_request`
2. 每个 Agent 向其余 4 个 Agent 发送 `power_request`（全对全，5×4 = **20 条/步**）
3. 每个 Agent 收到全部 5 份请求后，各自调用**同一共享内核**计算分配，并只执行自己端口的预算
4. 动作经统一安全层后交给 EV2Gym

Agent 数量：**5**；每步内核调用：**5 次**；无中心管理器。

### 3.3 架构 B：分层式

1. 5 个 ChargerAgent 各自观察本地状态，向 Station Manager 发送 `state_report`（**5 条/步**）
2. Manager 汇总 5 份报告，调用**一次**共享内核，得到 5 个端口预算
3. Manager 向 5 个 ChargerAgent 发送 `budget_grant`（**5 条/步**）
4. 每个 ChargerAgent 在预算范围内完成局部调度

Agent 数量：**6**（5 Charger + 1 Manager）；每步内核调用：**1 次**。

## 4. 指标与计时定义

- **调度效果**：总需求满足率 = 总交付电量 / 总请求电量；未满足电量 = 总请求 − 总交付；车辆完全满足比例 = 最终电量达到目标电量的车辆数 / 11；充电桩平均利用率 = 有实际充电电流的端口-步数 / (5×96)；功率约束违反次数 = 实际站功率 > 8 kW + 0.001 kW 的步数。
- **单步决策耗时 `decision_time_ms`**：`architecture.decide(env)` 的墙钟时间，包含状态观察、消息 JSON 序列化/反序列化、内核调用、局部预算执行；**不包含** EV2Gym `env.step` 和安全层。
- **底层优化算法时间 `kernel_time_ms`**：`SharedAllocationKernel.allocate` 内部墙钟（flat 每步 5 次之和，hierarchical 每步 1 次）。
- **协调时间 `coordination_time_ms`**：`decision_time - kernel_time`（观察 + 消息 + 局部动作执行）。
- **平均决策延迟** `mean_decision_latency_ms`：从观测开始到全部端口动作就绪的按步平均墙钟，口径与 `mean_decision_time_ms` 相同，报告显式说明，避免误读。
- **仿真运行时间**：`env_step_time_ms`（仅 `env.step`）和 `simulation_wall_time_s`（含环境构建、决策、安全层和步进）单独记录，**不计入**决策耗时。
- **通信开销**：每条消息通过 `MessageBus.send` 序列化为 JSON bytes（含 `from/to/type/step/payload` 信封），统计消息数、字节数、按类型统计；不是估算值，而是实际序列化后的字节数。

## 5. 结果

### 5.1 配对有效性检查（seed 0–9）

- 两种架构 `scenario_signature` 逐 seed 完全一致（11 辆 EV 的到达/离开步与到达电量相同）。
- 两种架构 `actions_hash` 逐 seed 完全一致，**`max_action_diff = 0`**。
- 两种架构 `constraint_violation_steps = 0`，`safety_projection_steps = 0`，峰值功率均为 **7.9902 kW**（8 kW 上限内）。
- 元数据见 `run_metadata.json` 的 `paired_checks`。

### 5.2 指标汇总（10 seeds，均值 ± 样本标准差）

数据来源：`metrics_aggregate.csv`；逐 seed 数据见 `metrics_summary.csv`（20 行）和 `flat/metrics_summary.csv`、`hierarchical/metrics_summary.csv`。

| 指标 | Flat（5 Charger Agents） | Hierarchical（Manager + 5 Chargers） | 差值/倍率（Flat − Hier） |
| --- | ---: | ---: | ---: |
| 需求满足率 | 0.7506 ± 0.0837 | 0.7506 ± 0.0837 | 0（完全相同） |
| 未满足电量 (kWh) | 41.77 ± 15.15 | 41.77 ± 15.15 | 0 |
| 车辆完全满足比例 | 0.4836 ± 0.1199 | 0.4836 ± 0.1199 | 0 |
| 充电桩平均利用率 | 0.1637 ± 0.0219 | 0.1637 ± 0.0219 | 0 |
| 峰值功率 (kW) | 7.9902 ± 0.0000 | 7.9902 ± 0.0000 | 0 |
| 功率约束违反次数 | 0 ± 0 | 0 ± 0 | 0 |
| Agent 数量 | 5 | 6 | -1 |
| 单步决策耗时均值 (ms) | **6.024 ± 1.041** | **1.473 ± 0.267** | 约 **4.09×** |
| 单步决策耗时中位数 (ms) | 6.706 ± 0.852 | 1.515 ± 0.182 | — |
| 单步决策耗时 P95 (ms) | 9.608 ± 0.984 | 2.725 ± 0.351 | — |
| 单步决策耗时最大值 (ms) | 11.326 ± 2.024 | 3.368 ± 0.525 | — |
| 平均决策延迟 (ms) | 6.024 ± 1.041 | 1.473 ± 0.267 | 同单步决策耗时口径 |
| 全程累计决策耗时 (s) | **0.5783 ± 0.0999** | **0.1414 ± 0.0257** | 约 **4.09×** |
| 单步平均内核时间 (ms) | 5.219 ± 0.992 | 1.162 ± 0.237 | 约 **4.49×** |
| 全程累计内核时间 (s) | 0.5010 ± 0.0952 | 0.1116 ± 0.0227 | 约 **4.49×** |
| 单步平均协调时间 (ms) | 0.805 ± 0.058 | 0.311 ± 0.039 | 约 **2.59×** |
| 全程累计协调时间 (s) | 0.0773 ± 0.0056 | 0.0299 ± 0.0037 | 约 **2.59×** |
| 每步消息数 | **20** | **10** | 2× |
| 全程消息总数 | 1920 | 960 | 2× |
| 每步传输字节数 (bytes) | **6938 ± 23** | **2372 ± 6** | 约 **2.92×** |
| 全程传输字节数 | 666,044 ± 2,228 | 227,746 ± 554 | 约 **2.92×** |
| 每步内核调用次数 | 5 | 1 | 5× |
| 全程内核调用次数 | 480 | 96 | 5× |
| 仿真 env.step 总耗时 (s) | 0.0147 ± 0.0011 | 0.0136 ± 0.0017 | 同一仿真器，差异为噪声 |
| 整轮墙钟时间 (s) | 4.015 ± 0.138 | 3.531 ± 0.068 | 含约 3.4 s 环境初始化，不用于架构比较 |

### 5.3 图表

- `architecture_comparison.png`：调度效果（满足率、未满足电量、完全满足比例、利用率）与决策耗时、通信量对比
- `efficiency_comparison.png`：总决策/内核/协调耗时、每步消息/字节/内核调用次数对比
- `architecture_diagram.png`：两种架构流程图（见 `design.md` 的 Mermaid 版本）
- `raw_results.csv`：1920 行逐 step 原始数据，字段包含：
  `architecture, seed, step, n_agents, n_connected, n_charging, station_power_kw, transformer_limit_kw, raw_requested_power_kw, safety_projected, constraint_violation, served_energy_step_kwh, messages_sent, bytes_sent, kernel_calls, kernel_time_ms, decision_time_ms, coordination_time_ms, filter_time_ms, env_step_time_ms, port_requests_kw, port_budgets_kw, port_actions, port_safe_actions, port_socs, port_states`
  即每个时间步的状态（`port_states`、SOC）、请求预算、Agent 决策动作、消息/内核消耗与各类耗时均有原始记录。
- 每架构独立子目录：`flat/{raw_results.csv, metrics_summary.csv, run.log}`、`hierarchical/{raw_results.csv, metrics_summary.csv, run.log}`。

逐 seed 满足率范围：两种架构均为 **0.6166–0.8529**（配对完全一致，差异来自 seed 对应的场景不同，而不是架构）。

## 6. 分析

1. **调度效果无差异，是设计使然的可验证结果**：两种架构共享同一个本地请求生成逻辑、同一个共享 LP 内核、同一安全层；扁平架构通过全对全交换使每个 Agent 都获得完整请求集，分层架构由 Manager 汇总同一请求集，两者求解同一确定性优化问题，因此动作逐位相同。这说明在本实验设定下，**架构改变的是信息流与计算组织方式，不是优化结果本身**；比较架构价值应看效率与通信开销。
2. **计算效率：分层约快 4.1 倍**。flat 的平均决策时间 6.024 ms 中，内核占 5.219 ms（86.6%），因为 5 个 ChargerAgent 各自重复调用同一 LP 求解；分层只由 Manager 调用 1 次（内核占比 78.9%）。协调时间（观察、消息、局部执行）flat 0.805 ms vs hierarchical 0.311 ms，约 2.59 倍，但绝对量远小于内核时间。
3. **通信开销：分层明显更低**。flat 全对全每步 20 条消息、6938 bytes；分层星型每步 10 条消息（5 上报 + 5 下发）、2372 bytes，消息量是 flat 的 50%，字节量约 34%。随着端口数 N 增大，flat 全对全消息数按 N(N−1) 增长，分层按约 2N 增长，差距会进一步扩大；但分层每步的吞吐与 Manager 串行处理能力绑定，Manager 是单点瓶颈/单点故障。
4. **协调开销的绝对规模**：在本机 Python 进程中，flat 的协调时间 0.805 ms/步、hierarchical 0.311 ms/步；虽然分层按时延、通信量更优，但 20 次运行均在同机顺序执行，机器负载和环境初始化（约 3.4 s）会主导整轮墙钟，因此本报告主要使用“决策时间内核/协调时间”进行架构比较，不把整轮墙钟当作架构优劣指标。
5. **功率约束**：两种架构 0 次违反、峰值 7.9902 kW；因为共享内核在优化中已 enforcing 7.99 kW 目标上限，安全层未触发投影（0 步），证明约束在两种架构下同样真实生效。

## 7. 适用场景与局限

### 适用场景（基于本实验数据，不预设好坏）

- **小型充电站、低桩数、无中心节点偏好**：扁平架构少 1 个 Agent、无 Manager 单点，且 N=5 时 20 条消息/步开销可接受；如果希望避免中心故障或部署对等节点，可优先扁平。
- **桩数较多、带宽/时延受限、需要统一预算管理**：分层架构消息与字节量更低（本实验约 1/2 与 1/3），计算重复少（内核调用 1 次/步），随 N 增大扩展性更好；代价是 Manager 串行瓶颈与单点故障风险。
- **对决策延迟敏感**：本实验中分层单步决策耗时约为扁平的 1/4；若单步时隙较短或算力受限，分层更有优势。

### 局限

- 只测试了单站、5 端口、同一配置和 10 个 seed；未测试多站、不同 N、不同网络时延/丢包/带宽。
- 两种架构调度结果完全一致是“同内核 + 全信息共享”设计的结果；若扁平架构进一步限制为局部信息或使用近似协商，调度效果可能不同，但那是另一项实验。
- 通信字节数为进程内 JSON 序列化后的字节数，不含真实网络协议开销（TCP/IP、重传、排队）；决策耗时为单机墙钟时间，绝对值依赖硬件与 Python 运行时，跨环境只宜比较相对倍率。
- Manager 的串行处理时间按顺序累加；未建模并发、故障恢复或消息丢失。
- 未训练任何强化学习模型；未改变充电优化算法本身。

## 8. 复现

```bash
cd /home/ljj/DuoAgent-EV-Charging
/home/ljj/sim-validation/venv-ev2gym/bin/python -u \
  experiments/exp2_agent_architecture/run_experiment.py \
  --ev2gym-root /home/ljj/sim-validation/EV2Gym \
  --seeds 0,1,2,3,4,5,6,7,8,9
```

脚本会重新生成：`raw_results.csv`、`metrics_summary.csv`、`metrics_aggregate.csv`、`architecture_comparison.png`、`efficiency_comparison.png`、`architecture_diagram.png`、`run_metadata.json` 以及 `flat/`、`hierarchical/` 下各自的原始数据、汇总与 `run.log`。
