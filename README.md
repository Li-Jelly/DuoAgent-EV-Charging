# DuoAgent-EV-Charging

基于多 Agent 协作的电动汽车（EV）充电站动态功率分配研究项目。

- **Agent 平台候选**：华为 AgentArts
- **仿真平台候选**：EV2Gym、ACN-Sim（ACN Portal）
- **算法语言**：Python
- **阶段**：P0 项目初始化与仿真环境准备

## 目录结构

```text
DuoAgent-EV-Charging/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── configs/                  # 仿真与实验配置
├── simulation/               # 统一仿真接口与平台适配
├── algorithms/
│   ├── baseline/             # 基线调度算法
│   └── optimization/         # 优化算法
├── agents/                   # 多 Agent 实现
├── agentarts/                # AgentArts 接入相关
├── experiments/
│   ├── exp1_dynamic_allocation/
│   ├── exp2_agent_architecture/
│   └── exp3_multi_station/
├── evaluation/               # 评价指标与评测脚本
├── data/README.md            # 数据说明（原始数据不入库）
├── tests/
└── docs/
    ├── architecture.md
    ├── literature_review.md
    ├── experiment_log.md
    └── git_workflow.md
```

## 当前状态（P0）

- [x] GitHub 私有仓库与 main / dev 分支
- [x] 项目骨架
- [ ] 仿真平台验证（EV2Gym、ACN-Sim）与选型结论
- [ ] 统一仿真接口实现
- [ ] 文献调研
- 详细验证记录见 [docs/experiment_log.md](docs/experiment_log.md)。

## 快速开始

```bash
git clone https://github.com/Li-Jelly/DuoAgent-EV-Charging.git
cd DuoAgent-EV-Charging
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 本地填写，不要提交
```

两个仿真平台使用各自独立的虚拟环境，安装与最小示例命令见
[docs/experiment_log.md](docs/experiment_log.md)。

## 协作规范

分支策略、Commit 规范与 PR 流程见 [docs/git_workflow.md](docs/git_workflow.md)。
