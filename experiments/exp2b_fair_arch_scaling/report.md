# 公平 Agent 架构对比实验报告（含规模扩展与失效测试）

日期：2026-12-20  
项目：https://github.com/Li-Jelly/DuoAgent-EV-Charging （分支 `feature/exp2-fair-scaling`）  
目录：`experiments/exp2b_fair_arch_scaling/`

## 1. 核心结论（先回答重点问题）

1. **分层架构相较真正的扁平分布式协商（Flat-Distributed），在计算和通信上仍然有显著优势，而且优势随规模扩大**：
   - 决策耗时：5 端口时 Hierarchical 1.32 ms/步 vs Flat-Distributed 14.16 ms/步（约 **10.7×**）；40 端口时 4.47 ms vs 188.98 ms（约 **42.3×**）。
   - 通信：每步消息数 10 vs 210（5 端口，约 21×），80 vs 3871（40 端口，约 **48×**）；每步字节数约 2.4 KB vs 43.7 KB（5 端口，约 18×），19.1 KB vs 985.5 KB（40 端口，约 **51×**）。
   - 即便对比旧实验二的 Flat-Naive（重复全局 LP），Hierarchical 在 40 端口时决策耗时低约 **33.6×**、消息少约 **19.5×**、字节少约 **28.6×**。
2. **Flat-Distributed 不是“更快的扁平架构”**：它通过本地 ADMM + 环上向量消息协商，确实避免了每个 Agent 重复运行全局 LP，但在当前场景下迭代次数和消息量使其**总决策耗时与通信量甚至高于 Flat-Naive**（尤其 N≥10）；这与“扁平 Naive 的重复全局 LP 开销”是两种不同的成本来源，不能把旧 Flat-Naive 的结论推广到所有扁平架构。
3. **调度质量**：Flat-Naive 与 Hierarchical 使用同一全局 LP，调度指标逐 seed 完全一致；Flat-Distributed 为近似 ADMM 解，需求满足率略高 0.2–1.4 个百分点，但**车辆完全满足比例显著更低**（它把能量摊得更平均），**Jain 公平性指数显著更高**；三种架构约束违反均为 **0**。
4. **容错**：单充电桩 Agent 失效时，三种架构都能继续安全运行，服务损失很小（0 次约束违反），Flat 两种架构与 Hierarchical 的 Charger 失效路径表现接近；**Manager 失效是 Hierarchical 独有的单点故障**：fail-closed 下系统仍安全（0 违反），但剩余时段所有充电停止，满足率跌到约 0.24–0.27（仅失效前已充部分）。Flat 架构没有 Manager，不受此类单点影响。

## 2. 对现有代码的检查与公平性控制

先检查了 `experiments/exp2_agent_architecture/` 现有代码：

- `SharedAllocationKernel.allocate`：对当前活跃车辆求解滚动时域 LP（myopic active-EV horizon），SciPy HiGHS。
- `FlatArchitecture`（Flat-Naive）：N 个 ChargerAgent 全对全发 `power_request`，**每个 Agent 各调用一次全局 LP**（N 次/步）。
- `HierarchicalArchitecture`：ChargerAgent 上报 `state_report`，Manager 调用**一次**全局 LP，发送 `budget_grant`。
- 实验二已经证明 Flat-Naive 与 Hierarchical 调度结果逐动作相同；旧实验缺少真正的扁平分布式协商，因此不能据此断言“所有扁平架构都慢”。

本实验新增实验目录，未覆盖实验二任何文件/数据。三种架构的控制变量：

| 控制项 | 处理 |
| --- | --- |
| 场景与随机种子 | 每 scale 下三种架构各自新建 EV2Gym 并 `reset(seed)`，断言 `scenario_signature` 一致（12/12 检查通过） |
| 底层优化目标 | 三者使用同一个线性目标（价格 + 微小紧迫度权重）、同一局部约束和同一站功率上限 |
| 局部请求逻辑 | Flat-Naive / Hierarchical 沿用实验二 `ChargerAgent.observe`；Flat-Distributed 复用同一 `LocalRequest` 构造 |
| 安全约束 | 统一 `apply_power_limit` 安全层；分配上下文额外预留 0.04 kW（加上内核自身 0.01 kW，共 0.05 kW 余量）吸收 EV2Gym 电量取整误差，实测约束违反 0 |
| 计算资源 | 同一台机器、同一 Python 进程顺序执行，无额外 CPU/内存分配 |
| 求解精度 | Flat-Naive/Hierarchical 为精确 LP（HiGHS）；Flat-Distributed 为 ADMM，统一停止阈值 `tol=1e-2` kW（primal 与 dual 残差最大值）且记录迭代次数、收敛率与残差，不通过减少迭代制造优势 |

完整数学建模、ADMM 推导、收敛条件与失效设计见 `design_and_math.md`。

## 3. Flat-Distributed 实现摘要

- **真正局部计算**：每个 ChargerAgent 只拥有并求解自己的未来 horizon 变量 x_i；局部子问题是带盒约束 + 能量约束的二次近端 QP，利用对偶乘子 μ 二分得到闭式解（30 次二分），不调用全局 LP。
- **Agent 间协商（ADMM sharing）**：
  ```text
  x_i^{k+1} = argmin_{x_i∈C_i} c_i^T x_i + (ρ/2)||x_i - (y_i^k - u_i^k)||²
  a_i = x_i^{k+1} + u_i^k
  y_i^{k+1} = a_i - max(0, Σ_j a_j - L) / N
  u_i^{k+1} = u_i^k + x_i^{k+1} - y_i^{k+1}
  ```
- **消息协议**：活跃 Agent 按端口排序组成逻辑环；每轮向量 reduce + broadcast 共 2(N_active−1) 条消息，残差 pair reduce + broadcast 再 2(N_active−1) 条小消息；每条消息进入 `MessageBus` 做 JSON 序列化/反序列化，按实际字节数计数，**没有把普通函数调用当作通信**。
- **自适应 ρ 与热启动**：残差平衡调整 ρ（0.05–50），同 EV 跨步左移热启动；初始 rho=1.0，max_iter=300，tol=1e-2 kW。
- **求解质量记录**：每步记录 `admm_iterations`、`admm_converged`、`final_residual`、`admm_participants` 与耗时。

## 4. 规模扩展设置

按端口数 N 线性缩放（保持每端口物理参数一致），其余 EV/时间/价格/场景参数沿用实验一配置：

| N | 变压器上限 (kW) | 充电站最大电流 (A) | 站最大 AC 功率 (kW) | 3 个 seed 实际车辆数 |
| ---: | ---: | ---: | ---: | --- |
| 5 | 8 | 32 | 22.2 | 11, 11, 9 |
| 10 | 16 | 64 | 44.3 | 21, 22, 22 |
| 20 | 32 | 128 | 88.7 | 38, 40, 46 |
| 40 | 64 | 256 | 177.4 | 87, 81, 82 |

- 每个 scale 使用相同 3 个 seed：0,1,2（配对 12 组场景，`main_run_metadata.json` 中 `paired_checks` 全部 `same_scenario=true`）。
- 配置文件保存在 `configs/scenario_ports_{5,10,20,40}.yaml`。
- 原始数据：`results/main_raw_results.csv`（36 次运行 × 96 步 = 3456 行，含每步状态、请求、预算、动作、耗时、消息/字节、迭代数等）；每 seed 汇总在 `results/main_metrics_summary.csv`（36 行）；逐规模均值/标准差在 `results/main_metrics_by_scale.csv`。

## 5. 指标定义

- **调度质量**：需求满足率（交付/请求）、未满足电量、完全满足车辆比例、Jain 公平性指数 s_i=min(1, delivered_i/requested_i)、最小满足率、约束违反次数（实际站功率 > 当前上限 + 0.001 kW 的步数）。
- **运行开销**：
  - `decision_time_ms`：整个 `architecture.decide` 墙钟（观察 + 消息序列化 + 优化求解 + 本地执行）
  - `local_compute_time_ms`：优化计算本身（Flat-Naive = N 次全局 LP 之和；Hierarchical = 1 次全局 LP；Flat-Distributed = 所有 Agent 每轮局部 QP 求解 + update 之和）
  - `coordination_time_ms = decision_time - local_compute_time`（观测、消息往返、协调逻辑）
  - `env_step_time_ms` 单独计时，不混入决策时间
  - 消息数/字节数为实际 MessageBus 序列化统计
  - `optimizer_iterations`：Flat-Naive/Hierarchical 为精确 LP 调用次数（5/10/20/40 或 1）；Flat-Distributed 为 ADMM 迭代次数（两者分列，见 CSV 中 `exact_lp_calls` / `admm_iterations`）

## 6. 主要实验结果（3 seeds 均值 ± 样本标准差）

### 6.1 调度质量

| 端口数 | 架构 | 需求满足率 | 未满足电量 (kWh) | 完全满足比例 | Jain 公平指数 | 约束违反步数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 5 | Flat-Naive | 0.7399 ± 0.1110 | 45.43 ± 18.72 | 0.542 ± 0.160 | 0.838 ± 0.103 | 0 |
| 5 | Flat-Distributed | 0.7422 ± 0.1163 | 45.06 ± 19.74 | 0.226 ± 0.227 | 0.936 ± 0.032 | 0 |
| 5 | Hierarchical | 0.7399 ± 0.1110 | 45.43 ± 18.72 | 0.542 ± 0.160 | 0.838 ± 0.103 | 0 |
| 10 | Flat-Naive | 0.7670 ± 0.0297 | 79.68 ± 14.26 | 0.507 ± 0.113 | 0.916 ± 0.012 | 0 |
| 10 | Flat-Distributed | 0.7808 ± 0.0307 | 74.98 ± 14.10 | 0.107 ± 0.104 | 0.955 ± 0.020 | 0 |
| 10 | Hierarchical | 0.7670 ± 0.0297 | 79.68 ± 14.26 | 0.507 ± 0.113 | 0.916 ± 0.012 | 0 |
| 20 | Flat-Naive | 0.7388 ± 0.1080 | 180.54 ± 78.99 | 0.503 ± 0.149 | 0.872 ± 0.059 | 0 |
| 20 | Flat-Distributed | 0.7459 ± 0.1031 | 175.47 ± 75.18 | 0.030 ± 0.033 | 0.935 ± 0.031 | 0 |
| 20 | Hierarchical | 0.7388 ± 0.1080 | 180.54 ± 78.99 | 0.503 ± 0.149 | 0.872 ± 0.059 | 0 |
| 40 | Flat-Naive | 0.7659 ± 0.0813 | 331.67 ± 131.14 | 0.481 ± 0.122 | 0.905 ± 0.042 | 0 |
| 40 | Flat-Distributed | 0.7717 ± 0.0921 | 324.19 ± 144.60 | 0.056 ± 0.050 | 0.955 ± 0.020 | 0 |
| 40 | Hierarchical | 0.7659 ± 0.0813 | 331.67 ± 131.14 | 0.481 ± 0.122 | 0.905 ± 0.042 | 0 |

说明：Flat-Naive 与 Hierarchical 完全相同；Flat-Distributed 为 ADMM 近似解，满足率略高（+0.23~+1.38 个百分点），但完全满足车辆比例明显更低、Jain 公平性更高。差异来自 ADMM 的二次近端正则化/有限迭代导致的更均匀分配，并非算法额外获得计算资源。

### 6.2 运行开销

| 端口数 | 架构 | 决策 ms/步 | 本地计算 ms/步 | 协调 ms/步 | 消息/步 | 字节/步 | 迭代/步 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Flat-Naive | 5.91 | 5.08 | 0.83 | 20 | 6,932 | 5 LP |
| 5 | Flat-Distributed | 14.16 | 10.23 | 3.94 | 210 | 43,669 | 17.7 ADMM |
| 5 | Hierarchical | 1.32 | 1.02 | 0.30 | 10 | 2,372 | 1 LP |
| 10 | Flat-Naive | 15.58 | 12.65 | 2.94 | 90 | 31,277 | 10 LP |
| 10 | Flat-Distributed | 21.00 | 14.31 | 6.69 | 361 | 81,610 | 14.0 ADMM |
| 10 | Hierarchical | 1.81 | 1.31 | 0.50 | 20 | 4,752 | 1 LP |
| 20 | Flat-Naive | 44.16 | 33.56 | 10.60 | 380 | 133,253 | 20 LP |
| 20 | Flat-Distributed | 62.05 | 37.27 | 24.78 | 1,369 | 318,353 | 24.0 ADMM |
| 20 | Hierarchical | 2.63 | 1.77 | 0.86 | 40 | 9,556 | 1 LP |
| 40 | Flat-Naive | 150.28 | 108.46 | 41.82 | 1,560 | 548,070 | 40 LP |
| 40 | Flat-Distributed | 188.98 | 115.04 | 73.94 | 3,871 | 985,550 | 33.9 ADMM |
| 40 | Hierarchical | 4.47 | 2.84 | 1.63 | 80 | 19,141 | 1 LP |

（逐 seed 的原始耗时、p50/p95/max、收敛统计在 `main_metrics_summary.csv` 与 `main_raw_results.csv`。）

### 6.3 Flat-Distributed 收敛与迭代统计

- ADMM 平均迭代数：5 端口 17.7 → 10 端口 14.0 → 20 端口 24.0 → 40 端口 33.9；最大迭代 300 在部分步被触达。
- 收敛率（按步）：均值约 96.1%（N=5）、99.6%（N=10）、98.0%（N=20）、95.9%（N=40）；每 scale/seed 触达 max_iter=300 的步数在 0–9 之间。
- 最终残差均值大多 < 0.01–0.1 kW，但存在个别未收敛步（最大到 2.2 kW，出现在 10 端口 seed=1）；这些步的动作仍经过统一安全层投影，实测约束违反仍为 0。我们如实保留该现象，不将其隐藏。
- 自适应 ρ 与热启动明显降低迭代数；若需要更高精度，可增大 max_iter / 减小 tol，但代价是更高的 Flat-Distributed 计算与通信开销（结论方向不变）。

## 7. 图表

- `plots/scaling_scheduling.png`：满足率、未满足电量、完全满足比例、Jain 公平性随规模变化
- `plots/scaling_latency.png`：决策/本地计算/协调耗时与迭代（/LP 调用）次数随规模变化
- `plots/scaling_communication.png`：每步消息数与字节数随规模变化
- `plots/failure_comparison.png`：失效场景下的满足率与约束违反步数

## 8. 失效测试结果（seed=0，step 48 注入失效）

- **Charger Agent 失效**：选择 step 48 第一个有车连接的端口，使其 ChargerAgent 从该步起停止参与（动作恒 0）；其余 Agent 继续。
- **Manager 失效**（仅 Hierarchical）：step 48 后 Manager 不再处理；ChargerAgent 采用 fail-closed，动作=0。

| 端口数 | 架构 | 模式 | 失效端口 | 需求满足率 | 未满足电量 kWh | 约束违反步数 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 5 | Flat-Naive | 正常 | - | 0.6144 | 66.90 | 0 |
| 5 | Flat-Naive | Charger 失效 | 2 | 0.6143 | 66.91 | 0 |
| 5 | Flat-Distributed | 正常 | - | 0.6090 | 67.83 | 0 |
| 5 | Flat-Distributed | Charger 失效 | 2 | 0.6037 | 68.75 | 0 |
| 5 | Hierarchical | 正常 | - | 0.6144 | 66.90 | 0 |
| 5 | Hierarchical | Charger 失效 | 2 | 0.6143 | 66.91 | 0 |
| 5 | Hierarchical | Manager 失效 | - | **0.2584** | 128.67 | 0 |
| 10 | Flat-Naive | 正常 / Charger | 0 | 0.7548 / 0.7530 | 84.63 / 85.26 | 0 / 0 |
| 10 | Flat-Distributed | 正常 / Charger | 0 | 0.7615 / 0.7576 | 82.32 / 83.68 | 0 / 0 |
| 10 | Hierarchical | 正常 / Charger | 0 | 0.7548 / 0.7530 | 84.63 / 85.26 | 0 / 0 |
| 10 | Hierarchical | Manager 失效 | - | **0.2451** | 260.59 | 0 |
| 20 | Flat-Naive | 正常 / Charger | 1 | 0.6377 / 0.6377 | 245.83 / 245.84 | 0 / 0 |
| 20 | Flat-Distributed | 正常 / Charger | 1 | 0.6467 / 0.6468 | 239.71 / 239.69 | 0 / 0 |
| 20 | Hierarchical | 正常 / Charger | 1 | 0.6377 / 0.6377 | 245.83 / 245.84 | 0 / 0 |
| 20 | Hierarchical | Manager 失效 | - | **0.2364** | 518.17 | 0 |
| 40 | Flat-Naive | 正常 / Charger | 0 | 0.7068 / 0.6975 | 412.79 / 425.88 | 0 / 0 |
| 40 | Flat-Distributed | 正常 / Charger | 0 | 0.7039 / 0.6946 | 416.84 / 429.96 | 0 / 0 |
| 40 | Hierarchical | 正常 / Charger | 0 | 0.7068 / 0.6975 | 412.79 / 425.88 | 0 / 0 |
| 40 | Hierarchical | Manager 失效 | - | **0.2729** | 1023.73 | 0 |

解读：
- Charger 失效影响较小（单个端口占比较小），三种架构都能继续安全运行，0 违反；Flat-Distributed 失效后活跃 Agent 减少、通信/迭代也会下降。
- Manager 失效后 Hierarchical 系统性停摆（剩余时段全 0 动作），虽然安全（0 违反）但服务严重受损（满足率降到约 24–27%，仅保留失效前已交付电量）。Flat 架构无 Manager 单点；这是分层架构明确的容错劣势。
- 失效测试只在 seed=0 的 4 个规模上运行（用于观察机制），不是统计样本；结论是定性/机制性。

## 9. 优势随规模变化与适用场景

- **Hierarchical 优势随 N 增大**：其消息量约 2N/步、字节约 O(N)，决策耗时随 N 增长较平缓（1.32→4.47 ms，约 3.4×）；Flat-Naive 消息 O(N²)（20→1560，约 78×），Flat-Distributed 消息也随活跃 Agent 与迭代次数快速增长（210→3871，约 18.4×），且决策耗时增长更快（14.16→188.98 ms，约 13.3×）。因此 N 越大，Hierarchical 的相对优势越明显。
- **但 Flat-Distributed 也有其价值**：在本实验中它给出更高的 Jain 公平性和略高的总满足率（代价是完全满足车辆比例很低，说明它更平均但未优先完成单车需求）；它没有 Manager 单点，Charger 失效时天然容错。若场景更看重公平性或拒绝中心控制，可考虑分布式协商；若要求低时延、低带宽、可预测的服务完整性，分层更优，但需为 Manager 增加冗余/故障转移。

## 10. 局限与未完成

- 主实验使用 3 个 seed（0,1,2），不是大样本统计；跨 scale 的参数按每端口线性缩放，但只测试了单站均匀拓扑、同一 spawn_multiplier、同一 24h 时间窗。
- 消息字节数是 Python 进程内 JSON 序列化后的字节，不含 TCP/IP、队列等待、丢包重传等真实网络开销；决策耗时为单机墙钟，受 Python 运行时和机器负载影响，适合比较相对倍率而非绝对值。
- ADMM 在少量困难步到达 max_iter=300 时仍有较高残差（最高 2.2 kW）；虽经安全层投影后 0 约束违反，但严格意义上这些步未满足 1e-2 kW 收敛阈值。这是 Flat-Distributed 的算法局限之一。
- 失效测试仅 seed=0，且为单点、确定时刻、fail-closed 策略；未测试 Manager 自动切换/重启、多个 Agent 同时失效、消息丢失等更复杂故障。
- 未引入 RL，未改变 EV2Gym 环境或车辆参数；未对 scale 之外的参数做敏感性分析。

## 11. 复现

```bash
cd /home/ljj/DuoAgent-EV-Charging
# 主实验
/home/ljj/sim-validation/venv-ev2gym/bin/python -u \
  experiments/exp2b_fair_arch_scaling/run_experiment.py \
  --scales 5,10,20,40 --seeds 0,1,2 --experiment main
# 失效测试（复用 main 基线；单独跑 seed 0 各规模）
/home/ljj/sim-validation/venv-ev2gym/bin/python -u \
  experiments/exp2b_fair_arch_scaling/run_experiment.py \
  --scales 5,10,20,40 --seeds 0 --experiment failure
```

文件索引：
- 代码：`run_experiment.py`、`distributed_arch.py`、`fair_architectures.py`（依赖并复用 `../exp2_agent_architecture/` 的 protocol/agents/shared_allocator）
- 数学模型与设计：`design_and_math.md`
- 配置：`configs/scenario_ports_{5,10,20,40}.yaml`
- 原始数据：`results/main_raw_results.csv`、`results/failure_raw_results.csv`
- 逐规模汇总：`results/main_metrics_by_scale.csv`、`results/failure_metrics_by_scale.csv`
- 逐 seed 汇总：`results/main_metrics_summary.csv`、`results/failure_metrics_summary.csv`
- 元数据/配对检查：`results/main_run_metadata.json`、`results/failure_run_metadata.json`
- 运行日志：`results/main_run.log`、`results/failure_run.log`
- 图表：`plots/scaling_scheduling.png`、`plots/scaling_latency.png`、`plots/scaling_communication.png`、`plots/failure_comparison.png`
