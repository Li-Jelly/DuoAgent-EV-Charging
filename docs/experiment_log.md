# 实验日志

## 2026-12-19 P0 初始化与仿真平台验证

### 0. 仓库与机器
- 仓库：https://github.com/Li-Jelly/DuoAgent-EV-Charging （Private，main/dev 已推送）
- 机器：Linux x86_64，/home 剩余约 38 GB
- 工作目录：/home/ljj/DuoAgent-EV-Charging（项目），/home/ljj/sim-validation（平台验证）
- Python：/home/ljj/miniconda3-clean/envs/turbo-vaed/bin/python（3.10.22），平台各自独立 venv。

### 1. EV2Gym 验证

- 仓库：https://github.com/StavrosOrf/EV2Gym ，commit 55ef368（2026-09-15），MIT，252 stars
- 文档：README / example.py / example_config_files / 源码
- 环境：`/home/ljj/sim-validation/venv-ev2gym`，Python 3.10.22
- 安装命令：
  ```bash
  python -m venv venv-ev2gym
  venv-ev2gym/bin/python -m pip install -r EV2Gym/requirements.txt
  venv-ev2gym/bin/python -m pip install psutil      # requirements.txt 缺少的依赖
  venv-ev2gym/bin/python -m pip install -e EV2Gym --no-deps
  ```
- 实际版本：ev2gym 2.0.0, numpy 1.24.0, pandas 2.0.0, numba 0.61.0, gymnasium 1.0.0, pandapower 3.1.2, psutil 7.2.2, gurobipy 13.0.3。
- 踩坑：
  1) `requirements.txt` 缺少 `psutil`，直接 import 报 `ModuleNotFoundError: psutil`。
  2) 数据路径为相对路径（`./ev2gym/data/...`），必须在 EV2Gym 仓库根目录运行。
  3) 本机小配置首次初始化较慢（约 30 s），与 numba/JIT 和 spawn 生成有关。

**官方最小示例（README heuristic 示例，V2GProfitPlusLoads.yaml）**
- 结果：reset 成功，25 个充电站 / 1 个变压器 / 25 端口 / 112 步；使用 `ChargeAsFastAsPossible` 跑完 112 步。
- 关键统计：total_ev_served=12，total_energy_charged=172.00 kWh，average_user_satisfaction=1.0，total_transformer_overload=0.0。

**参数配置测试（simplePST.yaml 改为 2 站 × 2 端口，1 变压器 100 kW，16 步）**
- 充电站数：2；每站端口：[2, 2]；站最大电流：[16, 16] A；电压 400 V；3 相。
- 变压器：1 个，最大功率 100 kW。
- 车辆：观察到车辆接入，SOC 从初始值充到 1.0；样本 EV 电池 50 kWh，最大 AC 充电功率 11 kW。
- 状态观测：obs 维度 15；`ev.get_soc()` 可获取 SOC，`ev.current_capacity` 可获取当前电量（kWh）。
- 结论：车辆/充电桩/充电站/变压器参数可通过 YAML 配置生效，充电状态可读取。

**总功率约束测试（变压器 max_power=1 kW，2 站 × 2 端口，满功率动作）**
- 观测到的变压器最大功率：11.0 kW；8 个步长 `tr.is_overloaded()` 为真；`total_transformer_overload=80.0`（kWh）。
- 每个充电站总电流仍满足自身 `max_charge_current`（per-CS 动作归一化）。
- 结论：EV2Gym 会统计/惩罚变压器过载，但**不会拦截或裁剪动作**；总功率约束必须由算法/适配器层（安全 mask / 功率预算分配）强制执行。

**多站点/多变压器扩展测试（charging_topology_two_areas.json，16 步）**
- 结果：2 个变压器（150 kW / 100 kW），3 个充电站，站点-变压器映射 [0,0,1]，各站 1 端口；成功运行 16 步。
- 结论：EV2Gym 原生支持多站、多变压器/分区拓扑；适合实验三多站点场景。

### 2. ACN-Sim 验证

- 仓库：https://github.com/zach401/acnportal ，commit 5a2373d（2026-11-28），BSD-3-Clause，124 stars
- 环境：`/home/ljj/sim-validation/venv-acnsim`，Python 3.10.22
- 安装命令：
  ```bash
  python -m venv venv-acnsim
  venv-acnsim/bin/python -m pip install -e acnportal
  ```
- 实际版本：acnportal 0.3.3, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.9。
- 踩坑：`ChargingNetwork` 必须至少添加一条约束，否则 Simulator 运行时报 `constraint_matrix is None`。

**官方最小示例（tutorials/lesson1_running_an_experiment.py，Caltech ACN + ACN-Data DEMO_TOKEN）**
- 结果：成功下载真实 Caltech 充电事件并跑完仿真。
- 输出：Proportion of requested energy delivered = 1.0；Peak aggregate current = 704.0 A。
- 说明：`UncontrolledCharging` 无视 pilot 约束，仿真中出现较多 "Invalid schedule ... Max violation ..." 警告，符合该算法不做约束感知的行为。

**合成参数/约束测试（2 个 EVSE max 32 A @220 V，总约束 40 A，2 辆 EV：100 kWh 电池、初始 50 kWh、请求 20 kWh）**
- 使用 `RoundRobin(first_come_first_served)`。
- 结果：peak aggregate current = 40.0 A；最大聚合电流序列 = 40.0 A；约束满足。
- `network.is_feasible(20A+20A)=True`；`network.is_feasible(32A+32A)=False`。
- 能量：每车交付 4.4 kWh，最终 SOC 0.544；charged_rates 形状 13×2，pilot_signals 形状 2×13（13 步含端点）。
- 结论：车辆/充电桩参数可配、SOC/交付能量可读、总电流约束在调度层被严格执行。

**UncontrolledCharging vs 约束**
- peak aggregate current = 64.0 A > 40 A；产生 12 条 Invalid schedule 警告。
- 结论：ACN-Sim 提供可行性校验（`is_feasible`）但不替算法修复不可行调度；需要选用约束感知算法（如 RoundRobin）或自行投影。

**多站点扩展测试**
- ACN-Sim 没有原生多站点/跨站协调 API；`Simulator` 绑定单个 `ChargingNetwork`。
- 实测用两个独立 `Simulator` 实例模拟 A/B 两站（各 1 EVSE、32 A 约束），均运行成功（各 peak 32 A）。
- 结论：多站点需在上层适配器调度多个 Simulator 实例，平台本身不提供站间功率耦合。

### 3. 平台对比与选型建议

| 维度 | EV2Gym | ACN-Sim |
| --- | --- | --- |
| 定位/更新 | 2025 TITS，Gymnasium RL 环境，持续更新（2026-09 推送） | 2019 起数据驱动仿真，持续维护（2026-12 推送） |
| 多站点/多变压器 | 原生支持拓扑 JSON、多变压器 | 无原生多站点，需多实例 |
| V2G/放电 | 支持 | 不支持（充电 only） |
| 功率约束 | 事后统计过载，不拦截动作 | 显式约束矩阵 + is_feasible + 约束感知算法 |
| 数据真实性 | 内置分布数据/价格/电网模型，可自定义 | ACN-Data 真实事件 + 真实 ChargingNetwork 约束 |
| 电池退化/电网电压 | 支持 | 不支持/无 Built-in 电池退化 |
| 多 Agent 适配 | 可包装为统一接口；每步给各站动作 | 可包装；约束感知对多 Agent 安全 mask 更直接 |

**推荐：以 EV2Gym 作为主平台**，理由：
1) 原生 Gymnasium 接口和 RL 支持，方便基线+MARL 实验；
2) 原生多站/多变压器拓扑与 V2G、电池退化，覆盖实验一~三；
3) 本项目需要"多 Agent + 多站点 + V2G"，EV2Gym 的能力面更完整。
**ACN-Sim 作为第二平台/对照**：其严格约束与真实数据适合验证安全性与约束满足率；其 V2G 缺失、多站点需外层封装。

**必须注意**：EV2Gym 不强制总功率约束，适配器必须实现功率预算分配/安全 mask；否则实验会出现不可行动作（本次实测 1 kW 变压器仍被施到 11 kW）。

### 4. 统一仿真接口
见 `simulation/interface.py` 与 `docs/architecture.md`。核心：`reset/get_state/step/get_metrics`，动作单位为 kW（正充负放），缺失字段登记在 `SIMULATED_FIELDS`。
