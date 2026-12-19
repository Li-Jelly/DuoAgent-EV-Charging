# DuoAgent-EV-Charging

基于多 Agent 协作的电动汽车（EV）充电站动态功率分配研究项目。

- **Agent 平台候选**：华为 AgentArts
- **主仿真平台**：EV2Gym（已实测验证，推荐）
- **对照仿真平台**：ACN-Sim / ACN Portal（已实测验证）
- **算法语言**：Python
- **当前阶段**：P0 项目初始化与仿真环境准备（已完成）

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

## P0 完成情况

- [x] GitHub 私有仓库，`main` / `dev` 分支，首次 Push
- [x] 项目骨架与基础文档
- [x] EV2Gym 独立虚拟环境安装、官方示例、参数/约束/多站点测试
- [x] ACN-Sim 独立虚拟环境安装、官方教程、参数/约束/多站点测试
- [x] 平台对比与主平台推荐（见 docs/experiment_log.md）
- [x] 统一仿真接口设计（见 simulation/interface.py 与 docs/architecture.md）
- [x] 真实文献调研与 DOI 核对（见 docs/literature_review.md）
- [x] 团队 Git 协作规范（见 docs/git_workflow.md）

## 快速开始

```bash
git clone https://github.com/Li-Jelly/DuoAgent-EV-Charging.git
cd DuoAgent-EV-Charging
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 本地填写，不要提交
```

### 仿真平台环境（Python 3.10）

EV2Gym 与 ACN-Sim 分别使用独立虚拟环境（完整记录见 docs/experiment_log.md）：

```bash
# EV2Gym（先克隆第三方仓库到本地任意目录，例如 third_party/EV2Gym）
python3.10 -m venv venv-ev2gym
venv-ev2gym/bin/python -m pip install -r requirements-ev2gym.txt
venv-ev2gym/bin/python -m pip install -e third_party/EV2Gym --no-deps

# ACN-Sim
python3.10 -m venv venv-acnsim
venv-acnsim/bin/python -m pip install -e /path/to/acnportal
```

> EV2Gym 需从其仓库根目录运行（数据文件使用相对路径），且其 requirements 缺少
> `psutil`，详见实验日志。

## 文档

- [架构与统一接口](docs/architecture.md)
- [仿真平台验证与对比](docs/experiment_log.md)
- [文献调研](docs/literature_review.md)
- [Git 协作规范](docs/git_workflow.md)

## 协作规范

分支策略、Commit 规范与 PR 流程见 [docs/git_workflow.md](docs/git_workflow.md)。
