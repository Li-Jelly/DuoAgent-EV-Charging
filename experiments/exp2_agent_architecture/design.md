# 实验二设计说明：扁平式 vs 分层式多 Agent 架构

## 1. 共同抽象

所有 Agent 实现统一接口（`agents.py` 中的 `Agent`）：

- `send(recipient, msg_type, payload, step)`：通过 `MessageBus` 发送消息
- `receive()`：取回自己的邮箱消息
- `observe(env)` / 动作执行等由具体子类实现

### 1.1 ChargerAgent（端口 Agent）

每个充电桩（端口）一个 ChargerAgent：

- 只观察自己端口上的车辆和充电桩状态（连接状态、当前电量、电池容量、目标电量、最大功率、到达/离开步、SOC）
- 生成 `LocalRequest`：`requested_kw = min(EV 最大充电功率, 充电桩最大功率, 剩余电量 / 时间步长)`
- 收到功率预算后，在预算范围内完成局部调度：`allowed_kw = min(budget_kw, requested_kw)`，再转换为 EV2Gym 归一化动作并裁剪到本地约束

### 1.2 StationManagerAgent（仅分层架构）

- 汇总 5 个 ChargerAgent 的 `state_report`
- 调用**同一个**共享分配内核 `SharedAllocationKernel.allocate`
- 将每个端口的功率预算通过 `budget_grant` 发回各 ChargerAgent

### 1.3 SharedAllocationKernel（底层调度算法，两种架构共用）

两种架构调用**同一个** `SharedAllocationKernel`（`shared_allocator.py`），源自实验一的 RH-LP：

- 变量：当前已连接车辆在未来各时段的目标充电功率（myopic active-EV horizon，只看当前已连接车辆，不泄露未来到达车辆信息）
- 约束：每个时段全站功率 ≤ 变压器上限 − 0.01 kW；每辆车累计充电 ≤ 剩余需求
- 目标：最大化交付电量（权重 100），电价与离开紧迫度仅作微小 tie-break
- 求解器：SciPy `linprog`（HiGHS），在**同一台机器、同一环境、同一 Python 进程内顺序执行**，不额外分配计算资源

### 1.4 统一安全层

两种架构的动作都经过与实验一相同的 `apply_power_limit` 安全层（基于 EV2Gym 公式预测功率并二分缩放），再送入 `env.step`。这保证两者在相同功率约束下比较。

## 2. 架构 A：扁平式多 Agent

流程：

1. 5 个 ChargerAgent 各自观察本地端口/车辆，生成 `LocalRequest`
2. 每个 ChargerAgent 把 `power_request` 发给其余 4 个 ChargerAgent（全对全，每步 5×4 = 20 条消息）
3. 每个 ChargerAgent 收到全部 5 份请求，**各自独立调用**共享分配内核，得到相同分配结果，并只执行自己端口的预算
4. 5 个动作经过统一安全层后交给 EV2Gym

```mermaid
flowchart LR
    S[(EV2Gym env)] --> C0[ChargerAgent 0]
    S --> C1[ChargerAgent 1]
    S --> C2[ChargerAgent 2]
    S --> C3[ChargerAgent 3]
    S --> C4[ChargerAgent 4]
    C0 <-->|power_request| C1
    C0 <-->|power_request| C2
    C0 <-->|power_request| C3
    C0 <-->|power_request| C4
    C1 <-->|power_request| C2
    C1 <-->|power_request| C3
    C1 <-->|power_request| C4
    C2 <-->|power_request| C3
    C2 <-->|power_request| C4
    C3 <-->|power_request| C4
    C0 --> K0[Shared kernel]
    C1 --> K1[Shared kernel]
    C2 --> K2[Shared kernel]
    C3 --> K3[Shared kernel]
    C4 --> K4[Shared kernel]
    K0 --> S
    K1 --> S
    K2 --> S
    K3 --> S
    K4 --> S
```

特点：无中心管理器；每步 20 条点对点消息；每个 Agent 都调用一次内核（每步 5 次）。

## 3. 架构 B：分层式多 Agent

流程：

1. 5 个 ChargerAgent 各自观察本地端口/车辆，生成 `LocalRequest`
2. 每个 ChargerAgent 将 `state_report` 发给 StationManagerAgent（每步 5 条消息）
3. Station Manager 汇总 5 份报告，调用**一次**共享分配内核，得到各端口预算
4. Manager 向 5 个 ChargerAgent 发送 `budget_grant`（每步 5 条消息）
5. 每个 ChargerAgent 在自己预算范围内执行局部调度
6. 5 个动作经过统一安全层后交给 EV2Gym

```mermaid
flowchart LR
    S[(EV2Gym env)] --> C0[ChargerAgent 0]
    S --> C1[ChargerAgent 1]
    S --> C2[ChargerAgent 2]
    S --> C3[ChargerAgent 3]
    S --> C4[ChargerAgent 4]
    C0 -->|state_report| M[Station Manager Agent]
    C1 -->|state_report| M
    C2 -->|state_report| M
    C3 -->|state_report| M
    C4 -->|state_report| M
    M --> K[Shared kernel]
    K --> M
    M -->|budget_grant| C0
    M -->|budget_grant| C1
    M -->|budget_grant| C2
    M -->|budget_grant| C3
    M -->|budget_grant| C4
    C0 --> S
    C1 --> S
    C2 --> S
    C3 --> S
    C4 --> S
```

特点：1 个 Station Manager + 5 个 Charger Agent；每步 10 条消息；Manager 每步调用 1 次内核。

流程图图片见 `architecture_diagram.png`。

## 4. 控制变量与公平性

| 控制项 | 处理方式 |
| --- | --- |
| 仿真环境与场景 | 直接复用实验一 `experiments/exp1_dynamic_allocation/config.yaml`（单站 5 端口、11 EV、8 kW、24 h、8 kW 变压器） |
| 随机种子 | 配对使用 seed 0–9；每个 seed 下两种架构各自新建 EV2Gym 并 `reset(seed)`，程序断言两者 `scenario_signature` 一致 |
| 车辆/桩参数 | 完全沿用同一 YAML，未修改 |
| 底层分配算法 | 两种架构调用同一个 `SharedAllocationKernel` 类/同一份代码 |
| 本地策略 | 两种架构使用同一个 `ChargerAgent` 类和相同的 `LocalRequest` 构造逻辑 |
| 安全约束 | 同一个 `apply_power_limit` 安全层，同一个 8 kW 上限 |
| 硬件/时间步 | 同一台机器、同一 Python 环境顺序运行；`timescale=15min`、96 步 |
| 计算资源 | 不增加额外资源；扁平架构的多次内核调用是其中间无管理器的固有协议开销，而非分配了额外 CPU |

## 5. 指标与计时口径

- **调度效果**：总需求满足率、未满足电量、车辆完全满足比例、充电桩平均利用率、功率约束违反次数、峰值功率。
- **运行效率**（分别记录，不混为一谈）：
  - 单步决策耗时 `decision_time_ms`：从 `architecture.decide(env)` 开始到返回所有端口动作的墙钟时间，包含状态观察、消息 JSON 序列化/反序列化、内核调用、局部预算执行。
  - 底层优化算法计算时间 `kernel_time_ms`：`SharedAllocationKernel.allocate` 内部墙钟（扁平每步 5 次之和，分层每步 1 次）。
  - 协调开销 `coordination_time_ms = decision_time - kernel_time`：消息与 Agent 逻辑开销。
  - 仿真运行时间 `env_step_time_ms` / `simulation_wall_time_s`：EV2Gym `env.step` 或整轮运行墙钟，单独记录，不混入决策时间。
  - 平均决策延迟 `mean_decision_latency_ms`：按步平均的“观测开始 → 最终动作就绪”时间（与 `mean_decision_time_ms` 同口径，报告里明确说明）。
- **通信开销**：
  - 每条消息经 `MessageBus.send` 序列化为 JSON bytes（含 `from/to/type/step/payload` 信封），统计消息条数与字节数（全部/每步/按类型）。
  - `Agent 数量`：扁平 5（5 个 Charger Agent）；分层 6（5 个 Charger Agent + 1 个 Station Manager Agent）。
  - `协调开销`：消息数/步、字节数/步、内核调用次数/步、协调耗时占比。

## 6. 预期与边界

- 本实验不设计新的充电调度算法；由于两种架构共享同一底层内核、相同本地请求和相同约束，**调度效果在理论上应一致**；差异应主要体现在通信量、内核调用次数和决策耗时。
- 不预设分层一定更好：分层的 Manager 可能成为串行瓶颈/单点，扁平架构在节点数增大时通信量按 O(N²) 增长，各有适用场景。
