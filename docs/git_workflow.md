# Git 协作规范

## 1. 分支策略

| 分支 | 用途 | 规则 |
| --- | --- | --- |
| `main` | 稳定可复现版本 | 只通过 PR 合并；始终可运行 |
| `dev` | 集成分支 | 功能分支合入此处，经过验证后再合入 main |
| `feature/<name>` | 个人开发 | 从 `dev` 拉出，完成后向 `dev` 提 PR |

```bash
git checkout dev
git pull origin dev
git checkout -b feature/ev2gym-adapter
```

## 2. Clone 项目

```bash
git clone https://github.com/Li-Jelly/DuoAgent-EV-Charging.git
cd DuoAgent-EV-Charging
git checkout dev
```

## 3. 日常开发流程

1. 同步 `dev`：`git checkout dev && git pull origin dev`
2. 新建功能分支：`git checkout -b feature/<topic>`
3. 小步提交，提交前只暂存本任务文件：`git add <files>`
4. 提交：`git commit -m "feat(simulation): ..."`
5. 推送：`git push -u origin feature/<topic>`
6. 在 GitHub 上向 `dev` 创建 Pull Request，说明改动、验证方式和结果
7. 至少一名同伴 Review 后合并；`dev` 验证通过后由负责人发 PR 合入 `main`

```bash
git checkout main
git pull origin main
git merge --ff-only dev
git push origin main
```

## 4. Commit 规范（Conventional Commits）

- `feat(scope): 新功能`
- `fix(scope): 修复`
- `docs(scope): 文档`
- `test(scope): 测试`
- `chore(scope): 配置/依赖/杂项`

示例：`feat(simulation): add EV2Gym adapter for unified interface`

## 5. 三台电脑协作注意事项

- 每台电脑配置自己的 Git 身份（`git config user.name` / `user.email`）
- 不提交 `.env`、API Key、模型权重、大型原始数据集（见 `.gitignore`）
- 开始工作前先 `git pull`，避免长时间离线本地提交
- 修改依赖时同步更新 `requirements.txt` 或文档中的版本说明
- 遇到冲突：先 `git fetch origin`，在功能分支 `git rebase origin/dev` 后本地验证再推送

## 6. Pull Request 检查清单

- [ ] 改动范围与 PR 描述一致
- [ ] 本地已运行最小示例或测试
- [ ] 没有提交密钥、数据或无关文件
- [ ] 文档/实验记录已更新（如适用）
