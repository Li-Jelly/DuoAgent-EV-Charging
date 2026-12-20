# 公平 Agent 架构对比：问题、数学模型与实现方案

## 1. 对现有实验二代码的检查

现有 `experiments/exp2_agent_architecture/`：

- `protocol.py`：`LocalRequest`、`AllocationContext`、`MessageBus`（JSON 序列化消息）。
- `shared_allocator.py`：`SharedAllocationKernel`，对**当前已连接车辆**求滚动时域 LP（myopic active-EV horizon）；`apply_power_limit` 是统一 8 kW 安全层。
- `agents.py`：
  - `FlatArchitecture`：N 个 ChargerAgent 全对全交换 `power_request`，**每个 Agent 各自调用一次完整全局 LP**（N 次/步）——即本实验的 **Flat-Naive**。
  - `HierarchicalArchitecture`：N 个 ChargerAgent 向 1 个 StationManagerAgent 上报 `state_report`；Manager 调用**一次**全局 LP；下发 `budget_grant`——即 **Hierarchical**。
- 实验二的问题：Flat-Naive 的“重复 N 次全局 LP”并不是真正扁平分布式协商，其高计算开销不代表所有扁平式架构；因此本实验新增真正的 Flat-Distributed。

## 2. 三种架构（保持同一底层优化问题）

- **Flat-Naive**：沿用实验二 FlatArchitecture，每个 ChargerAgent 在同一请求集上重复运行全局 LP（N 次/步）。
- **Hierarchical**：沿用实验二 HierarchicalArchitecture，Manager 汇总并运行全局 LP（1 次/步），下发预算。
- **Flat-Distributed**：每个 ChargerAgent 只保存并求解自己的局部变量 x_i；通过 Agent 间消息协商达成与全局 LP 相同的分配；**不调用**全局 LP。

三者共用：
- 同一 EV2Gym 场景配置（按规模缩放参数，见第 5 节）
- 同一 `LocalRequest` 本地请求生成逻辑
- 同一功率约束：分配上下文预先预留 0.04 kW，内核再留 0.01 kW，即目标上限 `L_target = transformer_limit - 0.05 kW`（吸收 EV2Gym 电量取整误差，保证实际不越限）
- 同一安全层 `apply_power_limit`

## 3. 统一底层优化问题

对当前 step t，活跃车辆集合 A（已连接、剩余需求 > 0、最大功率 > 0），每个 i∈A 的决策向量 x_i = (x_{i,t},...,x_{i,dep_i-1})：

- 时间步长 dt = timescale/60（本实验 0.25 h）
- E_i = desired_capacity - current_capacity（kWh）
- P_i = min(max_ac_charge_power, requested_kw, cs_max_power)（kW）
- w_i = 100 + 0.01 / max(1, dep_i - t)
- c_{i,s} = dt × (price_s − w_i)（费用系数，越小越优）

全局问题（与实验二 SharedAllocationKernel 完全一致）：

```text
minimize   Σ_i Σ_{s=t}^{dep_i-1}  c_{i,s} · x_{i,s}
subject to 0 ≤ x_{i,s} ≤ P_i                           (每个 i, s)
           Σ_{s=t}^{dep_i-1} dt · x_{i,s} ≤ E_i         (每个 i)
           Σ_i x_{i,s} ≤ L_s,  L_s = transformer_limit - 0.01   (每个 s)
```

Flat-Naive / Hierarchical 用 SciPy `linprog`（HiGHS）精确求解该 LP（目标、边界、约束完全一致）。

## 4. Flat-Distributed 的 ADMM 协商

### 4.1 数学模型

将局部变量 x_i 与局部副本 y_i 分离，写为：

```text
minimize   Σ_i Σ_s c_{i,s} x_{i,s}
subject to x_i ∈ C_i  (局部盒约束 + 能量约束)
           x_i = y_i
           Σ_i y_i,s ≤ L_s
```

其中 C_i = {x: 0 ≤ x_s ≤ P_i, Σ_s dt x_s ≤ E_i}， L = (L_s) 为每个未来时段的站功率上限向量，N = 活跃车辆数。

增广拉格朗日（缩放对偶 u_i，罚参数 ρ）导出的 ADMM 迭代：

1. **x 更新**（每个 Agent 本地做，可用闭式/二分求解）：
   ```text
   x_i^{k+1} = argmin_{x_i∈C_i}  c_i^T x_i + (ρ/2) ||x_i - (y_i^k - u_i^k)||²
   ```
   令 a_t = (y_i^k - u_i^k)_t、d_t = dt（能量约束乘子 μ ≥ 0）：
   ```text
   x_t(μ) = clip( a_t - (c_t + μ·d_t)/ρ, 0, P_i )
   ```
   若 μ=0 时能量 Σ dt x_t ≤ E_i，则取 μ=0；否则对 μ 二分（本实现 30 次）使能量约束取等。每步只解自己的小规模一维对偶，不使用全局 LP。
2. **信息交互（环上聚合）**：活跃 Agent 按 port 排序组成逻辑环：
   - reduce 阶段：每个 Agent 将自己的 a_i = x_i + u_i 发给下一跳，下一跳加上自己的 a_i 再转发；N-1 条消息后最后一个 Agent 得到 Σ a_i；
   - broadcast 阶段：将汇总向量沿环回传；N-1 条消息。
   - 全部消息经 `MessageBus` JSON 序列化（含发送者/接收者/类型/step/payload），字节数为实际序列化长度；不使用共享内存直接传对象。
3. **y 更新**（每 Agent 相同公式，等价于欧氏投影到 {Σ y ≤ L}）：
   ```text
   excess_s = max(0, Σ_j a_{j,s} - L_s)
   y_i^{k+1} = a_i - excess / N
   ```
4. **u 更新**：u_i^{k+1} = u_i^k + x_i^{k+1} - y_i^{k+1}。
5. **收敛检查**：每个 Agent 计算局部残差
   - primal: r_i = ||x_i - y_i||_∞
   - dual: s_i = ρ ||y_i^{k+1} - y_i^k||_∞
   经环上标量 max 聚合（每轮另 N-1 reduce + N-1 broadcast 条小消息）得到全局 R=max(max_i r_i, max_i s_i)；当 R ≤ tol 时所有 Agent 同时停止。记录每步迭代次数、最终残差、是否达到最大迭代次数。
6. **自适应 ρ 与热启动**：
   - 残差平衡：若 primal > 10×dual，ρ ← min(50, 2ρ)；若 dual > 10×primal，ρ ← max(0.05, ρ/2)；按 λ=ρu 不变同步缩放 u。
   - 同一个 EV 跨步热启动：将上一步的 x/u 计划左移一个时间步并保留（不同 EV/新到达 EV 从零开始）。
   - 初始 ρ=1.0；`tol=1e-2` kW（10 W 绝对残差，相对于 kW 级功率很小）；`max_iter=300`。

### 4.2 收敛条件说明

- 全局问题为线性目标 + 多面体约束，是闭正常凸函数；C_i 非空紧致；`Σ y ≤ L` 为仿射不等式。ADMM 对两个块（x_i 与 y/u）在标准凸条件下收敛；本实验为每个 step 的在线问题设置有限 horizon，并用统一停止阈值与最大迭代上限。
- 实际收敛情况由数据记录：`admm_converged_rate`、`admm_iterations_mean/max`、`admm_max_iter_hit_steps`、`admm_final_residual_*`。不会用减少迭代或放宽容差来制造 Flat-Distributed 的优势（它仍是三者中最慢的，见报告）。

### 4.3 通信协议计数

- 每轮向量环：2(N_active−1) 条消息，每条承载长度 T = max_dep−step 的浮点向量（JSON 浮点列表）。
- 每轮残差环：2(N_active−1) 条消息，每条两个标量（primal, dual）。
- 每步总消息数 = 迭代次数 × 4(N_active−1)（N_active=1 时为 0）；每步总字节数 = MessageBus 实际序列化字节累计。
- 无中心 Manager；只有发起/结束环的确定性顺序，所有活跃 Agent 地位对等。

## 5. 规模扩展与场景参数

以实验一配置（5 端口、11 车、8 kW 变压器）为基点，按端口数线性缩放（保持每端口物理意义一致）：

| 端口数 N | 变压器上限 1.6N (kW) | 充电站最大电流 6.4N (A) | 站最大 AC 功率约 4.434N (kW) | 车辆数（seed 0 实际） |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 8 | 32 | 22.2 | 11 |
| 10 | 16 | 64 | 44.3 | 21 |
| 20 | 32 | 128 | 88.7 | 38 |
| 40 | 64 | 256 | 177.4 | 87 |

- 其余参数（EV 50 kWh、11 kW、24 h、96 步、spawn_multiplier=80、15 min 步长、V2G 关、无不可控负荷/光伏）保持不变。
- 车辆由 EV2Gym 的 `EV_spawner` 根据端口占用率与到达分布自然生成（`spawn_multiplier` 固定 80）；实际车辆数按 scale 与 seed 记录在 `main_metrics_summary.csv`。
- 同样本按 seed 配对：每个 seed 下三种架构各自新建 EV2Gym 并 `reset(seed)`，断言 `scenario_signature` 一致。

## 6. 指标定义

**调度质量**
- 需求满足率 = Σ(EV 最终电量 − 到达电量) / Σ(desired_capacity − 到达电量)
- 未满足电量 = 总请求 − 总交付（kWh）
- 车辆完全满足比例 = 交付电量 ≥ 请求电量 − 0.001 的车辆数 / 总车辆数
- **公平性**：
  - `fairness_jains_index` = (Σ s_i)² / (n Σ s_i²)，其中 s_i = min(1, 交付电量_i / 请求电量_i)；取值 1/n–1，1 为完全公平。
  - `fairness_min_satisfaction` = min_i s_i。
- 功率约束违反次数 = 实际站功率 > 当前 transformer limit + 0.001 kW 的步数；峰值功率单独记录。

**运行开销**（严格区分）
- `decision_time_ms`：`architecture.decide(env)` 整段墙钟，含观测、消息 JSON 序列化/反序列化、本地/全局优化求解和预算执行。
- `local_compute_time_ms`：优化内核计算：Flat-Naive 为 N 次全局 LP 调用时间之和；Hierarchical 为 Manager 的 1 次全局 LP 时间；Flat-Distributed 为所有 Agent 每轮本地 QP 求解与更新计时之和。
- `coordination_time_ms` = decision_time − local_compute_time（观测、消息收发、协调逻辑；对 Flat-Distributed 包含环通信序列化）。
- `env_step_time_ms`：EV2Gym `env.step`，单独计时，不混入决策时间。
- `messages_per_step` / `bytes_per_step`：MessageBus 实际序列化消息条数与字节数。
- `optimizer_iterations`：Flat-Naive/Hierarchical 记录精确 LP 调用次数（`exact_lp_calls`）；Flat-Distributed 记录 ADMM 迭代次数（`admm_iterations`）。同时分别列出，避免混淆。

## 7. 失效测试设计

- **Charger Agent 失效**：在 step=48 选当前第一个有车连接的端口，将其 ChargerAgent 标记为失效并持续到结束；失效 Agent 不再观察/发送/接收/求解，动作恒为 0；其他 Agent 继续正常运行。
  - Flat-Naive：其余 Agent 继续全对全 + 全局 LP（跳过失败端口请求）。
  - Flat-Distributed：其余活跃 Agent 继续环上 ADMM（N_active 减少）；失败端口不参与环消息。
  - Hierarchical：其余 ChargerAgent 继续上报；Manager 只对健康端口分配并下发预算；失败端口 action=0。
- **Manager 失效**（仅 Hierarchical 有 Manager）：在 step=48 后 Manager 停止处理；ChargerAgent 仍尝试上报但没有 budget，动作采用 fail-closed = 0（安全但服务中断）。记录消息、功率、满足率、违反次数。
- 失效测试同时包含 no-failure 基线（同 scale/seed），便于计算服务损失。所有失效测试仍断言功率约束违反 0（安全运行）。
