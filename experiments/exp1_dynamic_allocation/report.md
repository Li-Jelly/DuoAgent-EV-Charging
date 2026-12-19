# 实验一预实验报告：单充电站 EV 充电调度基线

日期：2026-12-19  
仓库：https://github.com/Li-Jelly/DuoAgent-EV-Charging （分支 `feature/exp1-preliminary`）  
目录：`experiments/exp1_dynamic_allocation/`

## 1. 摘要

在 EV2Gym（commit `55ef368`，v2.0.0）上配置了**单个充电站（5 个端口）、11 辆 EV、8 kW 变压器功率上限**的场景，比较了：

- **RoundRobin**：EV2Gym 内置启发式
- **ALAP**：EV2Gym 内置 `ChargeAsLateAsPossible`
- **RH-LP**：自研滚动时域线性规划优化基线（原因见第 4 节）

所有策略使用完全相同的场景（随机种子 `0`）、参数和 8 kW 功率上限；均实现 0 次功率约束违反。结果：

| 策略 | 需求满足率 | 未满足电量 (kWh) | 峰值功率 (kW) | 充电桩利用率 | 违反次数 | 算法总耗时 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoundRobin | 0.6894 | 53.8800 | 7.9902 | 0.3896 | 0 | 0.0245 |
| ALAP | 0.4385 | 97.4200 | 7.9902 | 0.1688 | 0 | 0.0159 |
| RH-LP | **0.7088** | **50.5254** | 7.9902 | 0.1583 | 0 | 0.1797 |

在该场景下，RH-LP 的系统总交付电量最高（122.97 kWh），已接近该到达/离开时间分布与 8 kW 上限下的可行上限（见第 7 节）；RoundRobin 次之（119.62 kWh）；ALAP 最低（76.08 kWh）。

## 2. 运行环境

- 主机：`ljj-Vivobook-ASUSLaptop-X3500PA-K3500PA`
- Python：3.10.22（独立虚拟环境 `/home/ljj/sim-validation/venv-ev2gym`）
- EV2Gym：本地克隆 `/home/ljj/sim-validation/EV2Gym`，commit `55ef368c25a58476a9eeaed5111f112a63a38ca8`（2026-09-15）
- 关键依赖：numpy 1.24.0、pandas 2.0.0、scipy 1.15.3、gymnasium 1.0.0
- 运行说明：EV2Gym 的数据文件使用相对路径，脚本会先切换到 EV2Gym 根目录再初始化环境；使用 `--ev2gym-root` 可指定其他机器上的路径。

## 3. 官方示例验证（修改前）

先运行了 EV2Gym README 的最小官方示例（`V2GProfitPlusLoads.yaml` + `ChargeAsFastAsPossible`，同一环境）：

- 跑完 112/112 步
- `total_ev_served = 20`
- `total_energy_charged = 296.38 kWh`
- `average_user_satisfaction = 1.0`

官方示例可正常运行后，才进行本实验的配置与代码修改。EV2Gym `requirements.txt` 缺少 `psutil`，已安装 `psutil 7.2.2` 并记录在 P0 日志与 `requirements-ev2gym.txt`。

## 4. 场景配置与策略实现

### 4.1 场景（`config.yaml`）

- 单充电站，`number_of_charging_stations: 1`，`number_of_ports_per_cs: 5`
- 1 个变压器，`transformer.max_power: 8` kW
- 充电站：32 A、400 V、3 相 → 站内最大功率约 22.17 kW
- **总功率约束有实际约束力**：站内最大功率（22.17 kW）和 5 辆车同时充电的需求都高于 8 kW 变压器上限
- 11 辆 EV，每辆 50 kWh 电池、最大 AC 充电功率 11 kW、`desired_capacity: 1.0`
- 时间：2022-01-17（周一）00:00 开始，96 步 × 15 min = 24 h
- 场景：`public`，`spawn_multiplier: 80`，`random_day: False`，`v2g_enabled: False`
- 不启用不可控负荷、光伏、需求响应和电网仿真（`include: False` / `simulate_grid: False`），使变压器上限直接对应充电功率上限
- 随机种子：`0`（`EV2Gym(..., seed=0)`，`env.reset(seed=0)`）
- RoundRobin 需要的 `power_setpoint_enabled: True`（`power_setpoint_flexiblity: 70`）

11 辆 EV 的到达/离开步与到达时电量（`scenario_signature`，所有策略一致）：

| EV | 到达步 | 离开步 | 到达电量 (kWh) |
| --- | ---: | ---: | ---: |
| 0 | 4 | 43 | 31.1189 |
| 1 | 27 | 46 | 33.4567 |
| 2 | 34 | 53 | 32.6262 |
| 3 | 35 | 57 | 30.7849 |
| 4 | 36 | 61 | 36.1413 |
| 5 | 51 | 61 | 33.0169 |
| 6 | 56 | 73 | 38.3713 |
| 7 | 60 | 75 | 43.0000 |
| 8 | 61 | 77 | 32.9612 |
| 9 | 64 | 79 | 30.7197 |
| 10 | 64 | 79 | 34.3046 |

总请求电量：**173.4983 kWh**（每车 `desired_capacity - battery_capacity_at_arrival` 之和）。

### 4.2 策略

1. **RoundRobin**（平台内置 `ev2gym.baselines.heuristics.RoundRobin`）：按 `env.power_setpoints` 计算本轮可充车辆数，轮转分配动作。
2. **ALAP**（平台内置 `ChargeAsLateAsPossible`）：在临近离开所需的最少步数内才充电。
3. **平台 MPC 尝试（失败记录）**：尝试了 `ev2gym.baselines.mpc.eMPC.eMPC_G2V` 和 `ocmf_mpc.OCMF_G2V`，均在初始化阶段失败：
   ```text
   AssertionError: MPC baseline only works with one port per charger.
   ```
   原因：EV2Gym 当前 MPC 基线在 `MPC.__init__` 中强制每个充电站只有 1 个端口，而本实验是单站 5 端口。按任务要求记录原因，不伪造运行结果。
4. **RH-LP**（项目优化基线，替代无法运行的多端口 MPC）：滚动时域线性规划，使用 SciPy `linprog`（HiGHS）。每个仿真步求解：
   - 变量：每辆 EV 在每个未来时段的充电功率 p[e,t]（kW）
   - 约束：每个未来时段全站功率 ≤ 变压器上限（预留 0.01 kW 数值安全余量）；每辆车累计充电能量 ≤ 剩余需求
   - 目标：最大化总交付电量（优先级 100），价格作为次级 tie-break，离开时间紧迫度作为微小 tie-break
   - 只执行当前时段的第一段解，下一步重新求解
5. **AFAP 排除**：按任务要求，`ChargeAsFastAsPossible` 不作为满足变压器功率约束的有效对照策略，未纳入对比。

### 4.3 功率约束安全层

EV2Gym 本身对变压器过载只做统计，不拦截动作（P0 验证已发现）。本实验在所有策略动作进入 `env.step` 前增加统一安全层（`apply_power_limit`）：

- 先按 EV2Gym 规则对每个充电站动作归一化（动作和 > 1 时除以动作和）
- 预测站内实际功率（考虑每辆车 11 kW 上限与电池剩余容量）
- 若超过当前变压器可用功率（8 kW），用二分法寻找共同缩放系数，使预测功率 ≤ 7.99 kW
- `raw_results.csv` 中同时记录缩放前的 `raw_requested_power_kw` 与 `safety_projected`，用于证明约束确实起作用

**验证结果**：三种策略 `peak_power_kw=7.9902`，`constraint_violation_steps=0`；安全层分别对 RoundRobin 57 步、ALAP 38 步执行了投影，RH-LP 无需投影（0 步）——说明 8 kW 约束是真实的瓶颈，而不是摆设。

## 5. 指标定义

- **需求满足率**：`sum(EV 最终电量 - EV 到达电量) / sum(desired_capacity - 到达电量)`（对全部 11 辆 EV，单位 kWh 之比）
- **未满足电量**：`总请求电量 - 总交付电量`（kWh）
- **充电站峰值功率**：整个仿真中 `cs.current_power_output` 的最大值（kW）
- **充电桩利用率**：存在实际充电电流（`actual_current != 0`）的端口-步数 / (5 个端口 × 96 步)
- **功率约束违反次数**：实际站功率 > 变压器上限 + 0.001 kW 的仿真步数
- **算法运行时间**：`get_action` 决策时间 + 安全层投影时间之和；另记录每步平均/最大决策时间

注：`port_occupancy_rate`（端口被 EV 占用比例）作为补充记录；`raw_results.csv` 中逐步骤记录全部数据。

## 6. 结果

### 6.1 汇总表（`metrics_summary.csv`）

| 策略 | 状态 | EV 数 | 完全满足车辆数 | 请求电量 kWh | 交付电量 kWh | 需求满足率 | 未满足电量 kWh | 峰值功率 kW | 利用率 | 违反步数 | 投影步数 | 平均决策 ms | 最大决策 ms | 算法总耗时 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoundRobin | ok | 11 | 4 | 173.4983 | 119.6183 | 0.6894 | 53.8800 | 7.9902 | 0.3896 | 0 | 57 | 0.0079 | 0.0166 | 0.0245 |
| ALAP | ok | 11 | 0 | 173.4983 | 76.0783 | 0.4385 | 97.4200 | 7.9902 | 0.1688 | 0 | 38 | 0.0068 | 0.0229 | 0.0159 |
| RH-LP | ok | 11 | 6 | 173.4983 | 122.9729 | 0.7088 | 50.5254 | 7.9902 | 0.1583 | 0 | 0 | 1.8486 | 3.8103 | 0.1797 |

### 6.2 图表

- `strategy_comparison.png`：六项指标柱状对比
- `power_profile.png`：各策略站功率随时间变化与 8 kW 上限
- `raw_results.csv`：96 步 × 3 策略逐步骤原始数据
- `run_metadata.json`：版本、commit、配置哈希、场景签名、失败策略记录

## 7. 分析

1. **RH-LP 总量最高**：交付 122.97 kWh，满足率 70.88%。该场景 8 kW 上限 + 到达时段高度重叠导致不可能满足全部 173.5 kWh 需求。一个简单上界：EV0 在 4–43 步单独存在，最多可多充约 14 kWh；27 步之后总容量约 104 kWh，总计约 122.9 kWh，RH-LP 已达到该上限附近，说明它在当前场景下已把系统总交付电量做到最优（不保证单车公平，见局限）。
2. **RoundRobin 接近但略低**：119.62 kWh（68.94%），差约 3.35 kWh；因为它按功率设定值轮转车辆，未利用完整剩余时段信息。
3. **ALAP 明显较差**：76.08 kWh（43.85%），因为它把充电推迟到离开前，多个 EV 的尾部需求叠加在 8 kW 上限上，造成无法追回的能量缺口；这是"只考虑单车站自身"的短视启发式的典型问题。
4. **充电桩利用率**：RoundRobin 0.3896 最高（它让多辆车同时分功率），RH-LP 0.1583 最低（它倾向于用满 8 kW 给少量车充，以减少约束绑定与能量浪费）。利用率高不等于满足率高：ALAP 占用率高（0.4646）但实际充电利用率仅 0.1688，说明"占着桩不充电"也会被 occupancy 记录、但不会被充电利用率计入。
5. **算法耗时**：RH-LP 每步平均 1.85 ms（最大 3.81 ms），总 0.18 s；两个内置启发式均 < 0.03 s。本机实测，仅供相对参考。
6. **约束有效性**：三种策略峰值均 7.9902 kW（安全余量 0.01 kW），违反次数 0；RoundRobin/ALAP 分别有 57/38 步被安全层裁剪，证明若没有安全层，两者会违反 8 kW 上限；RH-LP 无投影，因约束已在优化中内嵌。

## 8. 局限与待办

- 仅跑了**一个随机种子**和 24 小时场景，属于预实验，不是统计显著结论；正式实验应多 seed（如 0–9）并报告均值/方差。
- 场景总请求 173.5 kWh > 实际可行交付约 123 kWh，需求满足率整体偏低（物理上限约 70.9%）；这是为了强制 8 kW 约束生效而选定，但也压缩了策略差异空间。后续可考虑调整 spawn_multiplier / 变压器容量做敏感性测试，但本次不擅自改动。
- RH-LP 只优化系统总电量，可能牺牲个别 EV（本场景中 EV10 未获电，6/11 完全满足）；若正式实验关注用户公平性，需要改为 max-min 或加权目标。
- EV2Gym 平台 MPC 仅支持单端口站，不能在单站多端口场景运行；如后续要用其 MPC，需要改造 EV2Gym 代码或采用 "每端口一个 station" 的配置（会改变"单充电站"语义）。
- 安全层投影使用基于 EV2Gym 公式的预测；已在实测中验证 0 违反，但不同 EV 参数/heterogeneous 配置下需要重新验证。
- 尚未训练任何 RL 模型，也未涉及实验二、三的 Agent 架构与最终算法。

## 9. 复现命令

```bash
cd /home/ljj/DuoAgent-EV-Charging
# 激活 EV2Gym 独立环境（或使用其 python 直接执行）
/home/ljj/sim-validation/venv-ev2gym/bin/python -u \
  experiments/exp1_dynamic_allocation/run_experiment.py \
  --ev2gym-root /home/ljj/sim-validation/EV2Gym
```

输出文件会覆盖同目录下：`raw_results.csv`、`metrics_summary.csv`、`strategy_comparison.png`、`power_profile.png`、`run_metadata.json`。
