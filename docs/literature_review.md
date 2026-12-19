# 文献调研（P0）

> 核实说明：下表所有论文均通过 Crossref / OpenAlex API 于 2026-12-19 核对标题、作者、年份与 DOI。
> 方法描述优先依据公开摘要；Elsevier 两篇（Ren 2023、Meng 2024）未开放摘要，其"核心方法"仅按标题与公开元数据概括，不作细节推断。

## 1. 动态充电功率分配

### [1] The Impact of Charging Plug-In Hybrid Electric Vehicles on a Residential Distribution Grid
- 作者：Clement-Nyns, Haesen, Driesen
- 年份 / 期刊：2010, IEEE Transactions on Power Systems
- DOI：https://doi.org/10.1109/TPWRS.2009.2036481
- 核心方法：分析无协调 PHEV 充电对居民配电网功率损耗与电压偏差的影响，并比较协调充电的效果。
- 可借鉴：问题背景与基线口径（未协调充电的峰值/损耗/电压影响）。

### [2] Optimal dynamic power allocation for electric vehicles in an extreme fast charging station
- 作者：Ren, Zhou, Wen, Liu
- 年份 / 期刊：2023, Applied Energy
- DOI：https://doi.org/10.1016/j.apenergy.2023.121497
- 核心方法：面向极速充电站的电动汽车动态功率分配优化（按标题与元数据）。
- 可借鉴：站内多车共享功率上限时的动态分配建模。

## 2. 集中式与分布式架构

### [3] Decentralized Charging Control of Large Populations of Plug-in Electric Vehicles
- 作者：Ma, Callaway, Hiskens
- 年份 / 期刊：2013, IEEE Transactions on Control Systems Technology
- DOI：https://doi.org/10.1109/TCST.2011.2174059
- 核心方法：非合作博弈模型，PEV 仅通过共同电价弱耦合；Nash 均衡下各车对平均充电轨迹做最优响应，形成分布式算法。
- 可借鉴：以价格为耦合信号的去中心化协调，适合多 Agent 场景下的信息压缩。

### [4] Optimal decentralized protocol for electric vehicle charging
- 作者：Gan, Topcu, Low
- 年份 / 期刊：2013, IEEE Transactions on Power Systems
- DOI：https://doi.org/10.1109/TPWRS.2012.2210288
- 核心方法：把 EV 充电调度建模为广义 valley-filling 最优控制问题，给出最优充电曲线性质与去中心化在线协议。
- 可借鉴：valley-filling 基准与可实现的去中心化协议，可作为算法对照。

### [5] Scalable Electric Vehicle Charging Protocols
- 作者：Zhang, Kekatos, Giannakis
- 年份 / 期刊：2016, IEEE Transactions on Power Systems
- DOI：https://doi.org/10.1109/TPWRS.2016.2582903
- 核心方法：针对车队规模和时段数增大时的计算不可扩展问题，研究可扩展的充电协议/分解求解。
- 可借鉴：可扩展性指标与大规模求解思路。

### [6] A Survey of Algorithms for Distributed Charging Control of Electric Vehicles in Smart Grid
- 作者：Nimalsiri, Mediwaththe, Ratnam, Shaw, Smith, Halgamuge
- 年份 / 期刊：2020, IEEE Transactions on Intelligent Transportation Systems
- DOI：https://doi.org/10.1109/TITS.2019.2943620
- 核心方法：系统综述 EV 分布式充电控制算法与分类。
- 可借鉴：集中式/分布式/分层架构的分类框架与评价维度。

## 3. 多 Agent 充电调度

### [7] A multi-agent based scheduling algorithm for adaptive electric vehicles charging
- 作者：Xydas, Marmaras, Cipcigan
- 年份 / 期刊：2016, Applied Energy
- DOI：https://doi.org/10.1016/j.apenergy.2016.05.034
- 核心方法：多 Agent 系统架构：EV/DG 聚合商 Agent + 响应型/非响应型 EV Agent，聚合商通过虚拟电价最大化收益。
- 可借鉴：聚合商-车辆双层 Agent 角色划分与激励设计。

### [8] Electric vehicle charging scheduling control strategy for the large-scale scenario with non-cooperative game-based multi-agent reinforcement learning
- 作者：Fu, Wang, Song, Zhou, Gao
- 年份 / 期刊：2023, International Journal of Electrical Power & Energy Systems
- DOI：https://doi.org/10.1016/j.ijepes.2023.109348
- 核心方法：面向大规模场景，用非合作博弈 + MARL 求解 EV 充电调度，改善动态环境下的学习效果。
- 可借鉴：大规模 MARL 训练目标与博弈建模。

### [9] Distributed and Multi-Agent Reinforcement Learning Framework for Optimal Electric Vehicle Charging Scheduling
- 作者：Korkas, Tsaknakis, Kapoutsis, Kosmatopoulos
- 年份 / 期刊：2024, Energies
- DOI：https://doi.org/10.3390/en17153694
- 核心方法：分布式 + MARL 框架，联合优化站收益、用户偏好、电网需求与稳定性，决策充放电调度。
- 可借鉴：多目标奖励设计与"站-电网-用户"三方权衡。

### [10] Scalable reinforcement learning for large-scale coordination of electric vehicles using graph neural networks
- 作者：Orfanoudakis, Robu, Salazar, Palensky, Vergara
- 年份 / 期刊：2025, Communications Engineering
- DOI：https://doi.org/10.1038/s44172-025-00457-8
- 核心方法：EV-GNN，用图神经网络表征充电站/车辆关系，面向充电点运营商的大规模协同，处理 EV 行为不确定性。
- 可借鉴：图结构状态表示解决多站点规模扩展。

## 4. 分层多站点协同

### [11] Distributed energy management of electric vehicle charging stations based on hierarchical pricing mechanism and aggregate feasible regions
- 作者：Meng, Song, Huang, Chen, Yang, Dong, Talaat, Elkholy
- 年份 / 期刊：2024, Energy
- DOI：https://doi.org/10.1016/j.energy.2024.130332
- 核心方法：分层定价机制 + 聚合可行域，用于多充电站的分布式能量管理（按标题与元数据）。
- 可借鉴：站点聚合可行域是上/下层协调的接口，适合映射到我们"站级 Agent/中心 Agent"。

### [12] Distributed Peer-to-Peer Coordination of Hierarchical Three-Phase Energy Transactions Among Electric Vehicle Charging Stations in Constrained Power Distribution and Urban Transportation Networks
- 作者：Chen, Wang, Shahidehpour, Affolabi, Lu, Li
- 年份 / 期刊：2023, IEEE Transactions on Transportation Electrification
- DOI：https://doi.org/10.1109/TTE.2023.3315398
- 核心方法：在配电网与交通网双重约束下，构建充电站间分层 P2P 能量交易/协调框架。
- 可借鉴：耦合交通-电网的多站点分层架构与约束处理。

## 5. Agent 通信开销与可扩展性

### [13] A survey of multi-agent deep reinforcement learning with communication
- 作者：Zhu, Dastani, Wang
- 年份 / 期刊：2024, Autonomous Agents and Multi-Agent Systems
- DOI：https://doi.org/10.1007/s10458-023-09633-6
- 核心方法：综述 MADRL 中的通信机制（消息类型、通信对象、何时通信）以及对学习与协作的影响。
- 可借鉴：通信开销/带宽的度量方式与通信稀疏化设计。

### [14] Communication-Free Distributed Charging Control for Electric Vehicle Group
- 作者：Yu, Xu, Wang, Geng, Jiang
- 年份 / 期刊：2024, IEEE Transactions on Smart Grid
- DOI：https://doi.org/10.1109/TSG.2023.3324731
- 核心方法：无通信的分布式 EV 群组充电控制，作为依赖双向通信方案的后备，避免通信基础设施成本与安全风险。
- 可借鉴：作为"通信开销=0"的强基线，用于量化 Agent 通信带来的增益。

### [15] Distributed control for large-scale plug-in electric vehicle charging with a consensus algorithm
- 作者：Wang, Chen
- 年份 / 期刊：2019, International Journal of Electrical Power & Energy Systems
- DOI：https://doi.org/10.1016/j.ijepes.2019.02.020
- 核心方法：基于一致性（consensus）算法的大规模 PEV 分布式充电控制。
- 可借鉴：一致性迭代的收敛与通信轮次折中。

## 6. 仿真平台

### [16] EV2Gym: A Flexible V2G Simulator for EV Smart Charging Research and Benchmarking
- 作者：Orfanoudakis, Diaz-Londono, Emre Yılmaz, Palensky, Vergara
- 年份 / 期刊：2025, IEEE Transactions on Intelligent Transportation Systems
- DOI：https://doi.org/10.1109/TITS.2024.3510945
- 核心方法：面向智能充电/V2G 的 Gymnasium 仿真器，支持 RL 状态/奖励接口、多站/多变压器拓扑、电池退化、V2G 与电网仿真。
- 可借鉴：作为主仿真平台（详见 docs/experiment_log.md 实测）。

### [17] ACN-Sim: An Open-Source Simulator for Data-Driven Electric Vehicle Charging Research
- 作者：Lee, Johansson, Low
- 年份 / 会议：2019, IEEE SmartGridComm
- DOI：https://doi.org/10.1109/SmartGridComm.2019.8909765
- 核心方法：开源、数据驱动的 EV 充电仿真，内置真实充电网络约束与 ACN-Data 接入。
- 可借鉴：严格网络约束/可行性校验，适合做受限调度算法参照。

## 7. 对实验二、三的初步启示（待定稿，不先写死架构）

- 实验一（动态功率分配）：先以 valley-filling/无通信/集中式最优作基线，再比较多 Agent 协调。
- 实验二（Agent 架构）：文献显示"聚合商-车辆"双层 [7]、分布式/分层 [9][11][12] 是主流候选；最终架构待结合 AgentArts 能力与实测通信代价决定。
- 实验三（多站点）：可借鉴分层聚合可行域 [11] 与分层 P2P [12][10]；通信开销必须单独计量 [13][14]。
