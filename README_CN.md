<div align="center">

# evolve-rs

**基于原生 Rust 构建的自主算法发现与代码演化优化引擎。**

*物理多分支工作树 · 离线轨迹回放策略进化 · 四大合成引擎 · 三层正交统计门禁 · 29 工具 MCP 服务 · 零 Node 内嵌实时控制台*

[![Rust 2024](https://img.shields.io/badge/Rust-2024_%28%E2%89%A51.90%29-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/evolve-mcp)
[![Zero-Node UI](https://img.shields.io/badge/Dashboard-Embedded_Zero--Node-B45309)](./crates/evolve-ui)

[English](./README.md) | **简体中文**

</div>

---

`evolve-rs` 是一套用原生 Rust 打造的自主算法发现与多文件代码优化引擎（单一二进制产物 `evolve`），面向高性能内核加速、组合优化求解器演进与自动化工程调优，以微秒级净 CPU 计时与统计学门禁验证每一次性能跃迁。

它在同一个确定性内核之上原生提供**三种一等交互方式**：面向全自动探索的 CLI 自治运行器、面向外部编程智能体的 `<400` token 工作区优先（Workspace-First）MCP 服务器，以及基于崩溃安全 WAL SQLite 与 SHA-256 哈希链账本的嵌入式实时 Web 控制台。

## 为什么选择 `evolve-rs`？

传统的单文件循环微调引擎在真实性能攻坚中极易失效：原地覆写会把搜索锁死在旧算法的局部最优里，计时抖动会把偶然高分误晋升为假冠军，写死的搜索启发式也无法随问题结构演进。`evolve-rs` 从底层架构上系统性解决这四大瓶颈：

- **结构化跳出局部最优**：按 `W × R` 网格在 `.evolve/runs/<run_id>/branches/b<idx>/` 检出物理隔离的 Git 分支工作树，支持干净基线重发车、`R` 步分支孵化保护期与 9 状态语义方向目录，方向边际收益饱和时强制切换至跨分支组合或全新算法族。
- **三层正交验收与统计学严谨性**：彻底解耦*有效测量*（基于相对父代增益更新老虎机奖励，绝不把合法低分探索记为故障）、*踏脚石保留*（分支孵化、MAP-Elites 行为网格与方向感知 Pareto 前沿）以及*全局冠军晋升*（严格锁定全量层级评测，通过配对 Welch *t* 检验、精确 Mann-Whitney *U*、任意时刻有效 Robbins e-process 与空模型反作弊硬停门禁后才晋升）。
- **搜索策略自我进化**：将历轮探索树冻结为离线轨迹回放环境（`TraceEnv`），在 5 点预算网格（β ∈ {0.0, 0.25, 0.5, 0.75, 1.0}）上零评测成本回放候选 Rhai / 参数策略，仅当达成率曲线下面积（AUC）减去并行度惩罚严格击败现任策略时才热替换上线。
- **单二进制系统工程品质**：零 Python 运行时内核、编译期强约束的 5-Crate 架构边界、进程组 `wait4` 净 CPU 计时、macOS Seatbelt / Linux rlimit / 加固 Docker 沙盒、纯 Rust 超参数优化器与零 Node 内嵌控制台。

## 快速开始

```bash
# 1. 编译 Release 二进制（Rust >= 1.90，edition 2024）
#    附加 `--features gp-ego` 启用高斯过程贝叶斯优化
cargo build --release --features gp-ego

# 2. 初始化项目配置与起步评测脚手架
./target/release/evolve init my-opt --preset hybrid --name kernel-sprint

# 3. 启动多文件全自动演化，并挂载实时 Web 控制台
./target/release/evolve run -c my-opt/evolve.toml \
  --candidate-files src/kernel.py,src/helpers.py \
  --iterations 60 --with-ui

# 4. 执行四阶段 Amdahl 编译税拆解，或运行带统计显著性检验的 A/B 基准对比
./target/release/evolve bench --entry ./src/kernel.py --decompose
./target/release/evolve bench --entry ./candidate.py --compare ./baseline.py \
  --warmup 2 --repeats 7 --null-repeats 3 --alpha 0.05

# 5. 使用纯 Rust 优化器扫描代码中的 `# EVOLVE-PARAM(...)` 可调常量
./target/release/evolve tune ./src/kernel.py \
  --eval-cmd 'python3 eval.py "$EVOLVE_CANDIDATE_PATH"' \
  --algo tpe --trials 40 --write-best ./src/kernel.best.py

# 6. 打开嵌入式实时控制台观测任意 WAL SQLite 状态目录
./target/release/evolve ui --dir .evolve --bind 127.0.0.1:8787
```

## 完整系统架构

工作区划分为 5 个边界清晰、内部按领域目录模块化的 Rust Crate（CI 通过 `arch_lints` 强制所有源码、测试、脚本与前端资产单文件 `≤ 2,000` 行）。

### 1. 工作区 Crate 拓扑与硬边界约束

```mermaid
flowchart TB
  CLI["evolve-cli\n单一原生二进制 · 11 个子命令"]
  CORE["evolve-core\n确定性演化核心引擎"]
  LLM["evolve-llm\n13 种 LLM 后端 · 自治运行器 · 评委融合"]
  MCP["evolve-mcp\nrmcp 3.17 · 29 工具 · 7 资源 · 3 提示词"]
  UI["evolve-ui\nAxum · 11 REST 接口 · SSE · 内嵌模块化前端"]

  CLI --> CORE
  CLI --> LLM
  CLI --> MCP
  CLI --> UI

  LLM --> CORE
  MCP --> CORE
  UI --> CORE

  AGENTS["外部编程智能体\n(stdio 纯 JSON-RPC 或 HTTP /mcp)"] <--> MCP
  BROWSER["浏览器实时控制台\n(严格 CSP · 中英双语)"] <--> UI
  CORE --> STORAGE[("单事务原子 WAL SQLite\n+ SHA-256 哈希链 ledger.jsonl\n+ 内容寻址 blobs/\n+ Git 物理分支工作树")]
```

| Crate | 内部模块化结构 | 核心职责 | CI 强制架构边界（`arch_lints`） |
| --- | --- | --- | --- |
| **`evolve-core`** | `governor/`（13 个子模块）、`portfolio/`、`cegis/`、`reformulate/`、`eqsat/`、`archive/`（MAP-Elites、方向感知 Pareto、MCTS、多岛、精确 Lexicase）、`selection/`（8 模块老虎机、范式调度器、零 IO Rhai 策略沙盒）、`dream/`（BranchGrid、9 态语义方向目录、统一 Live/Replay TraceEnv）、`eval/`（微秒计时、Amdahl 剖析、三层统计与反作弊门禁、Seatbelt/rlimit/Docker 沙盒）、`tuner/`（Sobol/TPE/CMA-ES/NSGA-II/GP-EGO）、`code/`（结构差异、三路模块合并、LSH 去重、块与参数解析）、`storage/`（原子 SQLite Actor、哈希链账本、BlobStore） | 纯 Rust 确定性演化内核、四大突破性合成子系统、物理分支工作树、三层正交验收、离线回放策略评估器与崩溃安全持久化。 | 零 Python 运行时依赖；零 LLM 网络依赖；单事务原子提交与重启无损恢复。 |
| **`evolve-llm`** | `providers/`（13 种后端 + 加权集成 + 原子 `BudgetGuard`）、`prompt/`（采样器、多阶段/对比反思器、模板）、`judge.rs`、`runner.rs` | 并发多分支自治演化循环、反思重试、多文件补丁/全量重写生成与 LLM-as-Judge 级联融合。 | 仅依赖 `evolve-core`。 |
| **`evolve-mcp`** | `backend/engine/`（8 个子模块）、`tools.rs`、`resources.rs`、`prompts.rs`、`types.rs`、`types_synthesis.rs`、`server.rs`、`tasks.rs`、`skills_install.rs` | 工作区优先 29 工具 MCP 服务器（`stdio` 与 Streamable HTTP `/mcp`）、二进制陈旧检测、参数密钥拦截、DNS 重绑定防护与跨客户端技能安装器。 | **严禁**依赖 `evolve-llm`；`stdio` 模式下 `stdout` 仅输出 JSON-RPC 帧，日志严格写入 `stderr`。 |
| **`evolve-ui`** | `state/`（6 个子模块）、`api.rs`、`sse.rs`、`lib.rs`、`assets/`（`index.html`、`styles.css`、`i18n.js`、`charts.js`、`app.js`） | 只读 WAL SQLite 观测器、跨进程 `PRAGMA data_version` 轮询 SSE 事件流与零 Node 内嵌控制台。 | **严禁**依赖 `evolve-llm` 与 `evolve-mcp`；前端资产严禁 `.innerHTML`、`eval(`、`document.write(` 与外部资源 URL。 |
| **`evolve-cli`** | `commands/`（`init`、`run`、`shell_eval`、`tune`、`bench`、`status`、`inspect`、`migrate`、`replay`、`ui`、`init_skills`） | 组装全部能力的统一命令行入口，支持单端口共驻 MCP 与 Web UI。 | 面向 4 个库 Crate 的薄命令外壳。 |

### 2. 端到端演化执行闭环

```mermaid
flowchart LR
  P0["0. 诊断瓶颈\n四阶段互斥 Amdahl\n编译税 vs 净求解耗时"] --> P1["1. 分支与方向调度\nW × R 物理 Git 工作树\n9 状态语义方向目录"]
  P1 --> P2["2. 变异与前置门禁\n多文件 Diff / 全量重写\n作用域 · 不可变块 · 去重\n结构变化率与反版本号守卫"]
  P2 --> P3["3. 沙盒分层评测\nFast -> Full 自动升级\nwait4 净 CPU · Oracle\n空模型反作弊校验"]
  P3 --> G1["4a. 有效测量层\n相对父代增益\n更新老虎机奖励"]
  G1 --> G2["4b. 踏脚石准入层\nR 步孵化保护期\nMAP-Elites · 方向 Pareto"]
  G2 --> G3["4c. 冠军晋升层\n严格限 Full 层级\nWelch · MW-U · e-Process"]
  G3 --> P5["5. 单事务原子落库\nWAL SQLite 原子事务\nSHA-256 账本 + Blobs"]
  P5 -->|"周期结束"| REPLAY["6. 离线轨迹回放进化\n5 点 β 网格零成本回放\n严格胜过现任才热替换"]
  REPLAY --> P1
```

## 核心子系统详解

### 三层正交验收与统计学严谨性
引擎摒弃“单标量未破历史最高分即丢弃”的贪心棘轮，将候选判定拆解为三个正交层级：
1. **有效测量层（`ValidMeasurement`）**：所有通过正确性、资源上限与空模型反作弊检验的评测都会推进老虎机 `n_completed` 并按相对父代增益（`parent_baseline`）更新奖励，探索期低分样本绝不被误判为故障臂。
2. **踏脚石准入层（`SteppingStoneAdmit`）**：为跨谷探索保留必要踏脚石——包括在 `R` 步孵化期内相对分支父代持续改进的候选、占据或刷新 MAP-Elites 行为网格的候选，以及严格推进方向感知 Pareto 前沿的候选（自动对耗时/延迟/开销/体积执行最小化，对主得分执行最大化）。
3. **冠军晋升层（`ChampionPromote`）**：仅限 **`EvalTier::Full`** 全量评测，并结合现任冠军持久化样本通过配对 Welch *t* 检验、精确 Mann-Whitney *U* 动态规划（`n1 + n2 ≤ 16`）及任意时刻有效 Robbins `InfoClockEProcess` 检验后，才推进全局 `best_score`、`best_candidate_id` 与 `refs/evo/accepted`。

### 物理多分支探索与 9 状态语义方向目录
- **物理分支网格（`BranchGrid W × R`）**：通过 `GitWorktreeStore` 在 `.evolve/runs/<run_id>/branches/b<idx>/` 为不同算法方向检出独立工作树，支持 `clean_with_champion_history`（从干净问题骨架出发并只读参考历代冠军）与 `ratchet_champion` 双基线模式。
- **9 状态方向目录（`DirectionCatalog`）**：按 `unexplored`、`underexplored`、`promising`、`promising_but_fragile`、`promising_but_underexplored`、`well_explored`、`saturated`、`failed_but_recoverable`、`unpromising` 动态追踪所有算法方向，严格区分被证伪的 `ConceptualFailure` 与可修复的 `ImplementationFailure`（自动进入定向修复队列），饱和时强制切向跨分支组合（`Combination`）或新方向（`New`）。
- **诊断优先范式调度（`ParadigmScheduler`）**：结合双停滞检测、固定跃迁节奏、专家合并连续上限与多文件加权 `structural_change_ratio` 门禁，在 `diagnose`、`architectural_pivot`、`structural_refactor`、`merge_specialists` 与 `local_tune` 五种搜索模式间动态切换。

### 离线轨迹回放策略进化
- **在线/离线同构 `TraceEnv`（`Live | Replay`）**：将每轮探索的 `branch × attempt` 完整观测树（含失败与可修复节点）归档至轨迹池（支持 `~/.local/share/evolve/trace_pool/` 跨任务预热，化解冷启动）。
- **零成本 β 网格回放晋升**：候选 Rhai 策略脚本（在零 IO、指令数受限的 `RhaiPolicySandbox` 中安全执行）与参数化控制器在 β ∈ {0.0, 0.25, 0.5, 0.75, 1.0} 上离线回放，按归一化预算-达成率 AUC 减去顺序轮次并行惩罚打分，严格满足 `reward_delta > 0.0` 才热替换生效。

### 多文件沙盒评测与四阶段 Amdahl 剖析
- **原生多文件暂存**：自动导出 `EVOLVE_CANDIDATE_DIR`、`EVOLVE_CANDIDATE_FILES` 与 `EVOLVE_WORKSPACE_DIR`；逐文件执行 `ScopePolicy` 作用域约束、`# EVOLVE-BLOCK-START/END` 不可变区保护、多文件 MinHash/LSH 去重与反版本号标识符检查。
- **四阶段互斥耗时拆解（`evolve bench --decompose` / `evolve_probe`）**：严格校验子进程退出码（崩溃样本绝不落库），精确输出 `null_entry_ms`、`imports_delta_ms`、`compile_delta_ms` 与 `solve_net_ms` 及其 Amdahl 占比。
- **多层级运行隔离**：进程组 `wait4` 净 CPU 计时与子孙进程彻底回收（`setpgid`/`killpg`）、macOS Seatbelt 配置（含 Unix Socket 白名单）、安全 UID 余量 + 进程组 `max_processes` 看门狗、`SandboxMode::TrustedHost`（适配外部容器评测脚手架）以及加固原生 `DockerEvaluator`（`--read-only`、`--cap-drop=ALL`、`--pids-limit`、`/workspace:ro` + `/candidate:ro` 挂载与容器侧 `RUSAGE_CHILDREN` 计时）。

### 四大纯 Rust 合成引擎
四大突破性合成子系统原生集成于 `evolve-core`，并在 SQLite（`portfolio_specialists`、`counterexample_archive`、`verified_primitives`）中实现单事务原子持久化与重启无损恢复：
- **Hydra 专家组合与分发树合成（`evolve-core::portfolio`）**：基于边际 VBS 增益、单调次模对数加速效用与精确 Shapley 归因筛选互补专家；通过深度 `<= 2` 的残差加权 CART 定位高耗时瓶颈簇；使用精确深度 `<= 3` 代价敏感 DP 与分层交叉验证生成零依赖 Python/Rust 分发器。
- **双预言机对抗 CEGIS（`evolve-core::cegis`）**：在随时超时约束下执行种子与候选程序的差分校验、复杂度悔值度量、基于 `ddmin` 与数值二分的最小反例收缩，以及 SHA-256 去重烟测样本归档。
- **问题重构与 MDL 原语库（`evolve-core::reformulate`）**：静态解析评测脚本契约摘要（`EvaluatorInspector`），在规避死胡同与兄弟禁忌（sibling tabu）前提下排序 8 类结构重构形态，并通过自顶向下 MDL 反合一抽取跨精英可复用原语。
- **有界等价饱和内核优化器（`evolve-core::eqsat`）**：基于 `egg` 结合区间 + `Cvec` 分析与 4,096 组自定义规则反例证伪，面向 `NativeWord64` 与 `CPythonBigInt` 代价模型抽取最优 Python/Rust 内核表达式。

### 纯 Rust 超参数优化器
无需 Python 依赖，直接面向源码中的 `# EVOLVE-PARAM(name, min, max, ...)` 标记执行参数寻优：
- **`sobol`**：低差异准随机序列，跨挂起试验持久推进采样游标。
- **`tpe`**：多变量树结构 Parzen 估计器，支持核密度采样与历史程序热启动。
- **`cmaes`**：协方差矩阵自适应进化策略，适用于连续与混合参数空间。
- **`nsga2`**：基于非支配排序与拥挤度距离的多目标优化器。
- **`gp-ego`**（可选 `--features gp-ego`）：高斯过程贝叶斯优化（`egobox-ego`）。

## 12 种内置搜索预设

通过 `--preset <NAME>` 或 `evolve.toml` 中的 `preset = "..."` 选择对应的搜索拓扑与调度配置：

| 预设 | 存档与拓扑 | 父代选择策略 | 控制与门禁组合 |
| --- | --- | --- | --- |
| `hybrid`（默认） | MAP-Elites + 方向 Pareto + 多岛 | `SigmoidMadWeighted` | 非对称 UCB、空模型反作弊门禁、滑窗监控、自适应岛屿分裂、代理保真度校验与离线策略回放 |
| `openevolve` | MAP-Elites + 多岛 | `ThreeWayRatio` | 探索/利用均衡的标准多岛演化循环 |
| `shinka` | MAP-Elites + 精英岛屿环 | `SigmoidMadWeighted` | 带繁殖次数惩罚的非对称 UCB |
| `gepa` | 多任务 Pareto 前沿 | `ParetoFrequency` | 汤普森采样、反思算子与零 LLM 三路模块合并 |
| `ada_evolve` | MAP-Elites + 自适应岛屿环 | `AdaLocal` | 衰减幅度 UCB、基于全局生产率的动态岛屿裂变与元引导 |
| `evo_x` | MAP-Elites + 目标 Pareto + 环 | `PowerLaw` | 非对称 UCB、滑窗停滞监控与零 IO Rhai 策略热切换 |
| `sky_opt` | MAP-Elites + 目标 Pareto + 精英 | `PowerLaw` | 非对称 UCB、空模型反作弊、代理保真度校验与任意时刻有效 `InfoClockEProcess` |
| `eoh` | 多样性优先种群存档 | `RankInverse` | 轮转式多启发式演化算子（`E1`/`E2`/`M1`/`M2`/`M3`） |
| `re_evo` | 对比反思种群存档 | `PairwiseContrast` | 面向高低分候选对的短/长期对比反思 |
| `mcts_ahd` | `MctsTree` 搜索树 | `NormUctLinearDecay` | 渐进拓宽、增量 Max-Backup、虚拟访问与思路对齐 |
| `autoresearch` | 轻量线性棘轮 | `ThreeWayRatio` (0.1 / 0.85) | 关闭本地新颖性门禁的低开销快速实验循环 |
| `evolution_kernel` | MAP-Elites + 精英环 | `ThreeWayRatio` (0.1 / 0.8) | 非对称 UCB、严格空作用域校验与空模型反作弊门禁 |

## MCP 服务器与智能体接入

一键安装内置 [`evolve-mcp`](./skills/evolve-mcp/SKILL.md) 技能至 Antigravity、Claude Code、Codex 与 Cursor：

```bash
evolve init-skills --target all --scope global
# 或仅安装到当前工作区：
evolve init-skills --target all --scope project
```

MCP 客户端 JSON 配置（`stdio` 模式 `stdout` 仅输出 JSON-RPC；HTTP `/mcp` 强制回环绑定并启用 Host/Origin DNS 重绑定防护）：

```json
{
  "mcpServers": {
    "evolve": {
      "command": "evolve",
      "args": ["mcp", "--transport", "stdio"],
      "env": { "EVOLVE_LOG": "warn" }
    }
  }
}
```

**Codex CLI**（`~/.codex/config.toml`）：

```toml
[mcp_servers.evolve]
command = "evolve"
args = ["mcp", "--transport", "stdio"]
env = { EVOLVE_LOG = "warn" }
```

- **核心演化循环工具（8 个）**：`evolve_run_init`、`evolve_next_task`、`evolve_evaluate`、`evolve_eval_poll`、`evolve_tpe_suggest`、`evolve_status`、`evolve_search_archive`、`evolve_handoff_brief`。
- **诊断、分支与离线回放工具（5 个）**：`evolve_probe`、`evolve_record_insight`、`evolve_checkout_branch`、`evolve_dream_replay`、`evolve_promote_policy`。
- **突破性合成与校验导出工具（5 个）**：`evolve_portfolio_dispatch`、`evolve_adversarial_cegis`、`evolve_extract_primitives`、`evolve_eqsat_optimize`、`evolve_export_champion`。
- **会话与检查点工具（11 个）**：`evolve_init`、`evolve_resume`、`evolve_propose`、`evolve_commit`、`evolve_apply_diff`、`evolve_migrate`、`evolve_checkpoint`、`evolve_best`、`evolve_inspect_program`、`evolve_list_sessions`、`evolve_close`。
- **7 个按需切片 `evolve://` 资源模板**：`summary`、`programs/{id}/source{?lines}`、`programs/{id}/diff`、`programs/{id}/profile`、`programs/{id}/log`、`programs/{id}/artifacts`、`evolve://docs/evaluator-contract`（通过 1-indexed `?lines=start-end` 切片将单次上下文控制在 `<400` token）。
- **3 个内置提示词**：`evolve_loop`、`evolve_postmortem`、`evolve_flush_restart`。
- **安全护栏**：所有写入类工具均在原始 JSON 参数层面拦截密钥/凭证字段。

## 配置示例（`evolve.toml`）

`evolve-rs` 采用强类型 `evolve.toml` 配置格式（同时可通过 `evolve migrate <INPUT> -o evolve.toml` 导入外部 YAML 配置或历史检查点目录）：

```toml
preset = "hybrid"
max_iterations = 80
target_score = 0.98
early_stopping_patience = 12
convergence_threshold = 0.001
early_stopping_metric = "combined_score"
candidate_paths = ["src/kernel.py", "src/helpers.py"]

[llm]
provider = "openai"
model = "gpt-5"
api_base = "https://api.openai.com/v1"
api_key = "$OPENAI_API_KEY"

[database]
num_islands = 4
feature_dimensions = ["complexity", "diversity"]
feature_bins = 8

[dream]
enabled = true
branch_width = 4
refine_depth = 3
baseline_mode = "clean_with_champion_history"
use_shared_trace_pool = true

[evaluator]
sandbox_mode = "local" # local | trusted-host | docker
cascade_evaluation = true
cascade_thresholds = [0.5, 0.75, 0.9]
parallel_evaluations = 4
use_llm_feedback = false

[prompt]
diff_based_evolution = true
full_rewrite_probability = 0.15
```

## CLI 命令参考

全部 11 个子命令均支持全局参数 `--log-level <LEVEL>`（环境变量 `EVOLVE_LOG`，默认 `info`，严格输出至 `stderr`）：

| 命令 | 用途 | 关键参数 |
| --- | --- | --- |
| `evolve init [DIR]` | 生成 `evolve.toml` 与起步评测脚手架 | `--preset`、`--makefun`、`--name`、`--force` |
| `evolve run [PROGRAM] [EVALUATOR]` | 执行全自动演化优化 | `-c/--config`、`-o/--output`、`-t/--target-score`、`--preset`、`--iterations`、`--concurrency`、`--resume`、`--run-id`、`--with-ui`、`--ui-bind`、`--provider`、`--model`、`--primary-model`、`--secondary-model`、`--api-base`、`--max-budget-usd`、`--max-total-tokens`、`--state-dir`、`--sandbox <local\|trusted-host\|docker>`、`--docker-image`、`--makefun-manifest`、`--candidate-files`、`--evaluator-args`、`--dry-run` |
| `evolve tune <TARGET>` | 扫描 `# EVOLVE-PARAM(...)` 可调常量 | `--eval-cmd`、`--algo <sobol\|tpe\|cmaes\|nsga2\|gp-ego>`、`--trials`、`--startup-trials`、`--objectives`、`--seed`、`--write-best`、`--json` |
| `evolve bench --entry <PATH>` | `wait4` 净 CPU 基准、四阶段 Amdahl 拆解、Oracle 与 A/B 统计 | `--compare`、`--decompose`、`--input`、`--interpreter`、`--warmup`、`--repeats`、`--null-repeats`、`--timeout-secs`、`--oracle`、`--alpha`、`--sandbox <local\|trusted-host\|docker>`、`--docker-image`、`--makefun-manifest`、`--verify-compliance`、`--json` |
| `evolve status` | 查看运行进度、存档精英与预算消耗 | `--state-dir`、`--run-id`、`--json` |
| `evolve inspect` | 查看候选代码、多文件 Diff、洞察或账本切片 | `--state-dir`、`--run-id`、`--candidate`、`--insights`、`--code`、`--diff`、`--events <N>`、`--json` |
| `evolve migrate <INPUT>` | 转换外部 YAML/TOML 配置或检查点目录（`metadata.json` + `programs/`） | `-o/--output` |
| `evolve replay <PATH>` | 重放并校验 SHA-256 哈希链 `ledger.jsonl` 或 SQLite `evolve.db` | `--until-seq`、`--verify`、`--json` |
| `evolve mcp` | 启动 MCP 服务器（`stdio` 或 Streamable `http`） | `--transport <stdio\|http>`、`--state-dir`、`--bind`、`--with-ui`、`--stateless`、`--legacy-session-mode <true\|false>` |
| `evolve ui` | 启动嵌入式实时 Web UI 控制台 | `--dir`、`--bind`、`--poll-ms`、`--run-id` |
| `evolve init-skills` | 安装内置 `evolve-mcp` 技能并输出客户端配置片段 | `--target <all\|antigravity\|claude\|codex\|cursor>`、`--scope <global\|project>`、`--project-dir`、`--skills-dir` |

## 13 种 LLM 后端

所有后端在发起请求前均执行原子级 `BudgetGuard` 预算校验（`--max-budget-usd`、`--max-total-tokens`，断点续跑 `--resume` 自动继承已用额度与上限），并支持在 `EnsembleProvider` 中按权重自由组合：

| 后端（`ProviderKind`） | 默认端点 / 传输方式 | 特性 |
| --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | Chat Completions、Embeddings、推理强度与 429 自动重试 |
| `openai_responses` | `https://api.openai.com/v1` | Responses API |
| `anthropic` | `https://api.anthropic.com` | Prompt 缓存与扩展思考 |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini OpenAI 兼容接口 |
| `openrouter` | `https://openrouter.ai/api/v1` | 多供应商统一路由 |
| `deepseek` | `https://api.deepseek.com/v1` | DeepSeek API |
| `ollama` | `http://localhost:11434/v1` | 本地 Ollama 服务 |
| `mlx` | `http://127.0.0.1:8080/v1` | 本地 Apple Silicon MLX-LM 服务 |
| `claude_code` | 无头 CLI 子进程 | NDJSON 流式解析与进程组超时回收 |
| `codex_exec` | 无头 `codex exec --json` | 沙箱化 CLI 执行与推理强度配置 |
| `codex_app_server` | JSON-RPC 2.0 `app-server` | 自动拒绝交互式审批请求 |
| `copilot_cli` | GitHub Copilot CLI | 单次调用额度硬停机与推理强度配置 |
| `manual` | 本地文件队列（`extra.queue_dir`） | 人工协同或外部智能体队列接入 |

任意其他 OpenAI 兼容服务（如 vLLM、Groq、LiteLLM）均可通过 `openai` 配合 `--api-base` 接入。

## 嵌入式实时 Web 控制台

执行 `evolve ui --dir .evolve`（或在 `evolve run` / `evolve mcp --transport http` 中附加 `--with-ui` 复用同一回环端口）。前端模块化资产（`index.html`、`styles.css`、`i18n.js`、`charts.js`、`app.js`）通过 `rust-embed` 直接编译进二进制，强制启用严格 CSP（`default-src 'self'`、`X-Frame-Options: DENY`、`nosniff`、`no-referrer`、`no-store`）：

- **6 大实时视图**：`Overview`（冠军演进曲线 + 四阶段 Amdahl 编译税拆解）、`MAP-Elites`（交互式行为特征网格）、`Pareto`（带 `(↑)`/`(↓)` 优化方向标识的前沿散点与明细表）、`Lineage`（多分支谱系树 + 多文件统一/分栏 Diff + 候选详情检查器）、`Islands`（跨岛迁移拓扑）与 `Bandit`（臂可靠性统计 + 死胡同范式台账），原生支持实时 **EN / 中文** 双语切换。
- **11 个只读 REST 接口 + SSE**：`/api/health`、`/api/runs`、`/api/runs/{id}/snapshot`、`/api/runs/{id}/programs/{pid}`、`/api/runs/{id}/diff/{pid}`、`/api/runs/{id}/map-elites`、`/api/runs/{id}/pareto`、`/api/runs/{id}/tree`、`/api/runs/{id}/bandit`、`/api/runs/{id}/migrations`、`/api/runs/{id}/insights` 以及 `/events`。

## 性能基准与质量门禁

在 `--release` 模式下实测 core-8 热路径基准（`cargo run --release --example bench_hotpaths`），批处理总耗时从 **`66,132.28 ms` 降至 `1,252.21 ms`（提速 `52.81×`）**，**8/8 校验和精确一致**：

| 基准项 | 工作负载 | 中位数 (µs) | 相对未优化基线加速比 |
| --- | --- | ---: | ---: |
| `novelty_check_500` | 500 × 200 行文件，200 次新颖性查询 | 90,042.21 | **654.93×** |
| `map_elites_admit_rebin_5000` | 5,000 次准入（种群 1,000）+ `rebin_all` + 500 次 `top_k` | 9,768.58 | **23.22×** |
| `pareto_admit_and_freq_500` | 500 次准入 × 64 桶 + `frequencies()` | 877.83 | **14.73×** |
| `parent_select_1000` | 3 种策略 × 1,000 次父代选择（500 个程序） | 6,077.29 | **7.34×** |
| `bandit_and_mcts_10000` | 非对称 UCB + MCTS × 10,000 步 | 21,486.67 | **6.60×** |
| `code_ops_1000` | Diff + 不可变块守卫 + 参数替换 × 1,000（300 行文件） | 6,673.02 | **5.60×** |
| `sqlite_commit_batch_500` | 500 次原子 `commit_bundle` + 500 次 `search_candidates` | 99,220.08 | **3.00×** |
| `tpe_ask_tell_300` | 多变量 TPE ask+tell，300 轮 × 12 混合参数 | 18,012.75 | **2.77×** |

运行完整 CI 质量门禁（代码格式、`clippy -D warnings`、全量与 `gp-ego` 特性测试、黄金向量对拍、14 项架构/安全/`≤ 2,000` 行红线检查、Git 卫生、统计校准自检以及实时 HTTP/SSE/stdio/skills 端到端冒烟）：

```bash
./scripts/ci_check.sh          # 标准验证门禁
./scripts/ci_check.sh --full   # 含二进制、MCP 与 Web UI 端到端冒烟的扩展门禁
```

## 许可证

本项目基于 [Apache-2.0 许可证](./Cargo.toml) 开源。
