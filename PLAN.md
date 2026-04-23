# EDA Auto-Report Generator 实施计划

> **协作演示：** Hermes 编排 + Claude Code 写核心统计模块 + Codex CLI 写数据加载和 CLI 界面

**目标：** 构建一个命令行工具，输入 CSV 文件，自动输出 EDA 报告（Markdown/HTML）

**架构：** 模块化 Python 包，功能分层：数据加载 → 统计分析 → 可视化 → 报告生成

**协作分工：**

| 工具 | 负责模块 | 原因 |
|------|---------|------|
| **Codex CLI** | `load.py` 数据加载 + `cli.py` 命令行入口 | Codex 擅长快速构建 CLI 原型和数据管道 |
| **Claude Code** | `stats.py` 统计核心 + `visualize.py` + `report.py` | Claude Code 擅长复杂逻辑、科学计算、深度代码生成 |
| **Hermes** | 规划、测试、集成、最终验证 | 全局协调者 |

**技术栈：** Python 3.13, pandas, scipy, statsmodels, matplotlib, seaborn, argparse

---

### 任务列表

#### Task 1: 项目初始化 + 测试数据生成（Hermes）
- 创建项目结构
- 写入 requirements.txt
- 生成 sample_data/sample.csv（测试用数据集）
- git init 并提交

#### Task 2: 数据加载模块 — Codex CLI
- 创建 eda_report/load.py
- 功能：读 CSV/Excel，自动类型推断，缺失值统计，基本概览
- 对应测试文件：tests/test_load.py

#### Task 3: 统计核心模块 — Claude Code
- 创建 eda_report/stats.py
- 功能：描述性统计、正态性检验、相关性分析、假设检验（t检验、卡方检验）
- 对应测试文件：tests/test_stats.py

#### Task 4: 可视化模块 — Claude Code
- 创建 eda_report/visualize.py
- 功能：直方图、箱线图、QQ图、相关性热力图、散点图矩阵
- 输出：matplotlib 图片文件

#### Task 5: 报告生成模块 — Claude Code
- 创建 eda_report/report.py
- 功能：将上述所有结果整合为 Markdown/HTML 报告

#### Task 6: CLI 入口 — Codex CLI
- 创建 eda_report/cli.py 和 __init__.py
- 功能：argparse 解析参数，串联整个流程

#### Task 7: 集成测试 + 最终运行（Hermes）
- 运行完整流水线
- 生成示例报告
- 验证所有功能正常
