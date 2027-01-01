<div align="center">

# Brachis

**基于原生 Rust 构建的自主算法发现与统计学严谨代码优化引擎。**

*问题自适应多岛演化 · 统一真超网 · 物理 Git 分支工作树 · 三层任意时刻有效统计门禁 · 四大原生合成引擎 · 31 工具 MCP 服务 · 无头 CLI 对等入口 · 零 Node 内嵌实时控制台*

[![Rust 2024](https://img.shields.io/badge/Rust-2024_%28%E2%89%A51.90%29-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/brachis-mcp)
[![Zero-Node UI](https://img.shields.io/badge/Dashboard-Embedded_Zero--Node-B45309)](./crates/brachis-ui)

[English](./README.md) | **简体中文**

[核心特性](#核心特性) · [性能基准](#性能基准) · [快速开始](#快速开始) · [系统架构](#系统架构) · [核心引擎](#核心引擎) · [MCP 与编程智能体](#mcp-服务器与编程智能体) · [配置说明](#配置说明) · [CLI 参考](#cli-命令参考) · [实时控制台](#嵌入式实时控制台) · [质量验证](#质量验证)

</div>

---

`Brachis`（单一二进制产物 `evolve`）是一套面向算法发现、多文件代码重构与高性能内核加速的原生 Rust 演化优化引擎，以微秒级净 CPU 遥测与统计学显著性门禁核验每一次性能跃迁。

同一个确定性 Rust 内核原生驱动**三种一等工作流**：

- **全自动 CLI 运行器（`brachis run`）**：接入 13 种 LLM 后端，提供硬预算上限、多文件反思补丁与自动化参数寻优。
- **低上下文 MCP 服务器（`brachis mcp`）与无头 CLI 对等入口**：暴露 **31 个纯工作区优先工具**（新增 `brachis_supernet`）、8 个按行切片的 `brachis://` 资源与 3 个工作流提示词，并可通过 `brachis tools`、`brachis call`、`brachis resource`、`brachis step` 零 API Key 无头调用，让编程智能体以 `<400` token/轮 的极低上下文开销在物理隔离的 Git 工作树中直接迭代代码。
- **嵌入式实时 Web 控制台（`brachis ui`）**：直接观测崩溃安全 WAL SQLite 与 SHA-256 哈希链账本，零 Node 依赖，开箱即用。

```bash
# 编译原生 Release 二进制（Rust >= 1.90，edition 2024）
cargo build --release

# 初始化工作区，拆解编译税与净求解耗时，并挂载实时控制台启动优化
brachis init my-opt --preset hybrid --name kernel-sprint
brachis bench --entry ./src/solver.py --decompose
brachis run -c my-opt/brachis.toml --candidate-files src/solver.py --iterations 60 --with-ui
```

## 核心特性

传统的单文件循环微调在真实工程攻坚中常因四个根因失效：原地覆写会把搜索锁死在旧算法的局部最优里，计时抖动会把偶然高分误判为假冠军，写死的搜索启发式无法跟随负载结构切换，缺乏约束的补丁叠加则会不断推高代码膨胀并在样本外退化。`Brachis` 从底层系统架构逐一消除这些痛点：

- **问题自适应架构路由**：持续追踪编译/导入开销占比（`compile_tax_pct`）、多实例耗时异构度（VBS 差距与变异系数）、位运算密度及参数调优活跃度，在 **5 个问题架构区**（`cold_start_micro_constant`、`combinatorial_search`、`heterogeneous_portfolio`、`bitwise_numeric_kernel`、`parametric_continuous`）间带滞回自动切换，联动调整父代选择策略、变异算子权重与可操作饱和度建议（`continue`、`pivot_paradigm`、`switch_regime`、`stop_saturated`）。
- **物理 `W × R` Git 工作树与角色分化多岛迁移**：为不同算法假设在 `.brachis/runs/<run_id>/branches/b<idx>/` 检出独立 Git 分支工作树，配合 9 状态语义方向目录严格区分概念死胡同与可修复实现缺陷。多岛拓扑自动将 0 号岛专用于冠军精炼、中间岛专用于带跨谷孵化保护的正交探索、末号岛专用于跨岛精英与专家融合，同时支持周期性与停滞触发的紧急迁移。
- **统一真超网（`brachis-core::supernet`）**：默认启用轻量 `lightweight_bandit` 快速路径（支持按需切换至 `full_telemetry` 开启单位 RMS 球面 `EBR` + SXM 75% 生态位池），融合确定性 `ASG/FSM-D/Hier-IB` 轨迹自动机、`MaAS/AgentConductor` 14 算子 DAG 策略与 `SeaEvo/Evade/DGM` 策略空间，持久化于 `true_supernet_state`，并由 `brachis_supernet` 统一控制（8 个动作：`inspect`、`gepa_merge`、`mcts_thought_align`、`evolve_strategy`、`reset_window_monitor`、`commit_paradigm`、`release_ticket` 以及确定性零 LLM 变异动作 `vary_candidate`，支持 `gepa_merge`/`perturb_params`/`aegraph_simplify` 并可直接落盘到分支工作树）。
- **三层正交验收与任意时刻有效统计门禁**：彻底解耦*有效测量*（相对父代增益更新老虎机奖励）、*踏脚石准入*（质量底线、`+25%` AST 膨胀护栏、分层字节码 `require_measured_gain`、MAP-Elites 网格与方向感知 Pareto 前沿）及*全局冠军晋升*（严格限 `EvalTier::Full`，自动执行 `[B, C, C, B] × repeats` 交错配对测量与**单一主晋升门禁**——可选停机模式下采用任意时刻有效 `E-valuator` / 可预测 `aKelly` 序列检验，默认 `max_abba_pairs = 12`；固定样本模式下在 `n >= 6` 采用配对 Yuen 截尾 *t* 检验、`n < 6` 采用配对 *t* 检验且要求 Hodges-Lehmann 偏移 > 0，同时附带 Tukey `1.5×`/`3×` IQR 离群点标注、`ShiryaevRobertsDetector`/`CusumEDetector` 锚点漂移重标定、`e-LOND` 在线 FDR 控制、`guard_metrics` 指标防回退上限、全链路结构化 `gate_diagnostics`、Proxy Mirage Guard 代理海市蜃楼守卫与空模型反作弊硬停）。
- **四大纯 Rust 原生合成引擎**：专家组合与精确深度 `≤ 3` 代价敏感决策树分发器（边际 VBS、精确 Shapley 归因、`AutoFolio` 成对悔值 LOOCV（`n >= 4`）、小样本 `4 <= n <= 9` 下的 `min_leaf_support = 2` 分裂、深度 `≤ 2` 残差 CART 与单文件内联 Python/Rust 代码生成）；双预言机对抗 CEGIS（支持 `target_path`/`source_path` 别名、`ddmin` + 数值二分最小反例收缩与 `cegis_smoke_cases.jsonl` 烟测锁存）；评测契约静态摘要、**13 张内置全局微内核知识卡片** 与 AST 校验过程式 MDL 原语库；以及多语言 Cranelift 风格 `aegraph`（`Python`/`Rust`/`C`/`C++`/`CUDA`/`Go`）+ 有界 `egglog 3.0.0` 等价饱和内核优化器（支持共享子项 DAG 代价抽取、自动 `:=` 海象运算符 CSE 与实证 Python 3.13 差分+计时验证 `verify_python`）。
- **PES 因果诊断与离线策略回放**：每次评测后自动生成结构化 `Plan → Execute → Evaluate → Summarize` 因果摘要并更新尺度不变 `AdaptiveBoltzmann` 谱系动量；周期结束时将探索树冻结为 `TraceEnv`，在 5 点预算网格（β ∈ `{0.0, 0.25, 0.5, 0.75, 1.0}`）上零评测成本离线回放候选 Rhai / 参数策略，严格胜过现任策略才热替换上线。
- **单二进制系统工程品质**：零 Python 运行时核心、带子孙进程回收的进程组 `wait4` 净 CPU 计时、无死锁 `gate → slot → host` 跨进程槽位池隔离、macOS Seatbelt / Linux `rlimit` / 加固 Docker（`--read-only`、`--cap-drop=ALL`、容器内 `RUSAGE_CHILDREN` 与 `minflt`）沙盒、支持逐文件源码补丁的纯 Rust `# EVOLVE-PARAM` 调参器（`sobol`、`tpe`、`cmaes`、`nsga2`、`gp-ego`）、单事务原子 WAL SQLite 以及编译期强制的 Crate 隔离边界。

## 性能基准

### 端到端算法发现实测（未见测试集）

在三套异构 NP-hard 算法评测集上执行独立 7 轮交错配对 A/B 计时验证，并与参考预言机逐例比对，全部未见测试实例达到 **100% 精确一致**：

| 问题评测集 | 基线中位耗时 | 发现冠军耗时 | 未见集加速比 | 预言机校验 | 关键涌现机制 |
| --- | ---: | ---: | ---: | :---: | --- |
| **精确图最小着色** | `38.70 ms` | `0.386 ms` | **100.15×** | `16/16` 精确 | DSATUR 饱和度排序 + 团下界剪枝 + Mycielski 结构特解 + 树/二分图精确 DP |
| **精确带权最大独立集** | `105.93 ms` | `2.14 ms` | **49.57×** | `16/16` 精确 | 0/1/2 度精确图核化约简 + 连通分量拆解 + 树形带权 DP + 位集分支定界 |
| **精确带权最小集合覆盖** | `23.72 ms` | `2.44 ms` | **9.70×** | `16/16` 精确 | 必选元素与支配集合核化约简 + 位掩码分支定界 + LP/贪心下界 |

### 引擎核心热路径吞吐基准

在 `--release` 模式下实测 core-8 确定性热路径基准（`cargo run --release --example bench_hotpaths`），批处理总墙钟耗时从 **`66,132.28 ms` 降至 `1,252.21 ms`（提速 `52.81×`）**，**8/8 校验和精确一致**：

| 基准项 | 工作负载 | 中位数 (µs) | 相对基线加速比 |
| --- | --- | ---: | ---: |
| `novelty_check_500` | 500 × 200 行文件，200 次新颖性查询 | `90,042.21` | **654.93×** |
| `map_elites_admit_rebin_5000` | 5,000 次准入（种群 1,000）+ `rebin_all` + 500 次 `top_k` | `9,768.58` | **23.22×** |
| `pareto_admit_and_freq_500` | 500 次准入 × 64 桶 + `frequencies()` | `877.83` | **14.73×** |
| `parent_select_1000` | 3 种策略 × 1,000 次父代选择（500 个程序） | `6,077.29` | **7.34×** |
| `bandit_and_mcts_10000` | 非对称 UCB + MCTS × 10,000 步 | `21,486.67` | **6.60×** |
| `code_ops_1000` | Diff + 不可变块守卫 + 参数替换 × 1,000（300 行文件） | `6,673.02` | **5.60×** |
| `sqlite_commit_batch_500` | 500 次原子 `commit_bundle` + 500 次 `search_candidates` | `99,220.08` | **3.00×** |
| `tpe_ask_tell_300` | 多变量 TPE ask+tell，300 轮 × 12 混合参数 | `18,012.75` | **2.77×** |

## 安装

环境要求 Rust `>= 1.90`（edition 2024）。高斯过程贝叶斯优化（`gp-ego`）已在 `brachis-cli` 中默认启用：

```bash
# 克隆并编译优化版 Release 二进制
git clone https://github.com/zanw1/brachis.git
cd Brachis
cargo build --release

# 或直接安装 `evolve` 至 ~/.cargo/bin
cargo install --path crates/brachis-cli

# 为主流编程智能体一键安装内置 MCP 工作流技能
brachis init-skills --target all --scope global
```

## 快速开始

```bash
# 1. 生成项目配置与起步评测脚手架
brachis init my-opt --preset hybrid --name kernel-sprint

# 2. 执行四阶段互斥 Amdahl 耗时拆解（空入口 / 导入 / 编译 / 净求解）
brachis bench --entry ./src/kernel.py --decompose

# 3. 运行带统计显著性检验的配对 A/B 基准对比
brachis bench --entry ./candidate.py --compare ./baseline.py \
  --warmup 2 --repeats 7 --null-repeats 3 --alpha 0.05

# 4. 启动多文件全自动演化，并挂载嵌入式实时控制台
brachis run -c my-opt/brachis.toml \
  --candidate-files src/kernel.py,src/helpers.py \
  --iterations 60 --with-ui

# 5. 使用纯 Rust 优化器扫描源码中的 `# EVOLVE-PARAM(name, low=4, high=32, type=int, step=2)` 常量（使用 `low=`/`high=`，而非 `min=`/`max=`）
brachis tune ./src/kernel.py \
  --eval-cmd 'python3 eval.py "$EVOLVE_CANDIDATE_PATH"' \
  --algo tpe --trials 40 --write-best ./src/kernel.best.py

# 6. 在单个回环端口上同时启动 31 工具 MCP 服务与实时 Web 控制台（或使用 `brachis tools/call/resource/step` 零 API Key 无头调用）
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui
```

### 入门示例项目

- [examples/hello_python_opt](./examples/hello_python_opt/README.md) — 朴素 `O(Q * N)` Python 区间和基线（最优方案约 50× 加速），开箱支持 `brachis step` / MCP。
- [examples/hello_rust_kernel](./examples/hello_rust_kernel/README.md) — Rust 位掩码微内核，演示 `aegraph` LICM 提升与 `egglog` 代数强度削减。
- [examples/hello_cpp_cuda_kernel](./examples/hello_cpp_cuda_kernel/README.md) — C++ 与 CUDA `__global__`/`__device__` 核函数，演示多语言 `aegraph`/`eqsat` 提升。

## 系统架构

工作区划分为 5 个硬隔离的 Rust Crate。CI 通过 `arch_lints` 在编译和测试阶段强制校验 Crate 边界、零 `too_many_arguments` 放行、零内部版本号后缀以及所有源码、测试、脚本与前端文件单文件 `≤ 2,000` 行红线。

### 工作区拓扑与强制架构边界

```mermaid
flowchart TB
  CLI["brachis-cli\n单一原生二进制 · 15 个子命令"]
  CORE["brachis-core\n确定性演化与程序合成核心"]
  LLM["brachis-llm\n13 种 LLM 后端 · 自治运行器 · 评委融合"]
  MCP["brachis-mcp\nrmcp 3.17 · 31 工具 · 8 资源 · 3 提示词"]
  UI["brachis-ui\nAxum · 12 REST 接口 · SSE · 内嵌模块化前端"]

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

| Crate | 核心模块布局 | 核心职责 | CI 强制边界（`arch_lints`） |
| --- | --- | --- | --- |
| **`brachis-core`** | `governor/`（模块化 acceptance、pregate、commit、handle、handoff、recovery、`gate_diagnostics.rs`、`adaptive_arch.rs`）、`portfolio/`、`cegis/`、`reformulate/`（含 `primitive_verifier.rs`、`procedural_norm.rs`）、`eqsat/`（含 `multilang_lift.rs`、`parser.rs`）、`archive/`（MAP-Elites、方向感知 Pareto、MCTS、多岛、Lexicase）、`selection/`（老虎机、`operator_bandit.rs`、`boltzmann.rs`、范式调度、Rhai 沙盒）、`dream/`（`BranchGrid`、9 状态 `DirectionCatalog`、`TraceEnv`）、`eval/`（`slot_pool.rs`、`tiered_racing.rs`、`bridge_telemetry.rs`、微秒计时、Amdahl、统计门禁、Seatbelt/rlimit/Docker）、`tuner/`、`code/`（含 `local_variation.rs`）、`storage/` | 纯 Rust 确定性内核、自适应架构路由、四大合成引擎、物理分支工作树、配对统计门禁、离线回放评估器与崩溃安全持久化。 | 零 Python 运行时依赖；零 LLM 网络依赖；单事务原子提交与重启无损恢复。 |
| **`brachis-llm`** | `providers/`（13 种后端 + 加权集成 + 原子 `BudgetGuard`）、`prompt/`（采样器、对比/三阶段反思器、模板）、`judge.rs`、`runner.rs` | 并发多分支自治演化循环、反思重试、多文件补丁/全量重写生成与 LLM-as-Judge 级联融合。 | 仅依赖 `brachis-core`。 |
| **`brachis-mcp`** | `backend/engine/`（模块化 `evaluate.rs`、`init_status.rs`、`next_task.rs`、`probe_tpe.rs`、`supernet_ops.rs`、`synthesis/`、`external_ops.rs`、`recovery_ops.rs`、`probe_docker.rs`）、`tools.rs`、`resources.rs`、`prompts.rs`、`types.rs`、`types_adaptive.rs`、`types_external.rs`、`types_recovery.rs`、`types_supernet.rs`、`types_synthesis.rs`、`server.rs`、`tasks.rs`、`skills_install.rs` | 工作区优先 31 工具 MCP 服务（`stdio` 与 Streamable HTTP `/mcp`）、统一 `brachis_supernet` 控制面、可恢复外部评测、租约与回执事务恢复、跨进程透明自动恢复、二进制陈旧检查、密钥参数拦截、DNS 重绑定防护与技能安装器。 | **严禁**依赖 `brachis-llm`；`stdio` 模式 `stdout` 仅输出 JSON-RPC 帧，日志严格写入 `stderr`。 |
| **`brachis-ui`** | `state/`（7 个子模块，含 `architecture.rs`）、`api.rs`、`sse.rs`、`lib.rs`、`assets/`（`index.html`、`boot.js`、`styles.css`、`i18n.js`、`charts.js`、`arch_views.js`、`app.js`） | 只读 WAL SQLite 观测器、跨进程 `PRAGMA data_version` SSE 流、架构与合成遥测面板、交互式 SVG 岛屿拓扑迁移环与零 Node 内嵌控制台。 | **严禁**依赖 `brachis-llm` 与 `brachis-mcp`；严禁 `.innerHTML`、`eval(`、`document.write(` 与外部资源 URL。 |
| **`brachis-cli`** | `commands/`（`init`、`run`、`shell_eval`、`tune`、`bench`、`status`、`inspect`、`migrate`、`replay`、`ui`、`init_skills`） | 组装全部能力的统一命令行入口，支持单端口共驻 MCP 与 Web UI。 | 面向 4 个库 Crate 的薄命令外壳。 |

### 端到端演化执行闭环

```mermaid
flowchart LR
  P0["0. 诊断瓶颈\n四阶段互斥 Amdahl\n编译税 vs 净求解耗时"] --> P1["1. 路由与分支\n5 架构区自适应路由\nW × R 物理 Git 工作树\n9 状态语义方向目录"]
  P1 --> P2["2. 变异与前置门禁\n多文件 Diff / 全量重写\n作用域 · 不可变块 · 去重\n膨胀率与合规检查"]
  P2 --> P3["3. 沙盒分层评测\nFast -> Full 自动升级\n引擎托管 ABBA 配对\nwait4 净 CPU · Oracle"]
  P3 --> G1["4a. 有效测量层\n相对父代增益\n老虎机与谱系动量更新"]
  G1 --> G2["4b. 踏脚石准入层\nR 步孵化保护期\nMAP-Elites · 方向 Pareto"]
  G2 --> G3["4c. 冠军晋升层\n严格限 Full 层级\nE-Process / 配对 Yuen · 防回退"]
  G3 --> P5["5. 单事务原子落库\nWAL SQLite 原子事务\nSHA-256 账本 + Blobs"]
  P5 -->|"周期结束"| REPLAY["6. PES 摘要与离线回放\n5 点 β 网格零成本回放\n严格胜过现任才热替换"]
  REPLAY --> P1
```

## 核心引擎

### 自适应问题架构路由与角色分化多岛迁移
`AdaptiveArchController` 持续采集 `compile_tax_pct`、逐实例 VBS 差距与耗时变异系数、位运算密度及超参调优状态，在 5 个架构区之间带滞回自动切换：

| 架构区（`ProblemRegime`） | 触发遥测特征 | 默认选择策略与算子侧重 |
| --- | --- | --- |
| `cold_start_micro_constant` | `compile_tax_pct >= 18%` | `SigmoidMadWeighted` + 精细 `Diff` / `M3Simplify` + 严格 AST 精简约束 |
| `combinatorial_search` | 离散算法与组合搜索默认态 | `AdaptiveBoltzmann` 谱系动量 + `E1Explore` / `Diff` / `Crossover` |
| `heterogeneous_portfolio` | 多实例 VBS 差距 `>= 10%` 或高耗时异构度 | `ParetoFrequency` + 三路结构合并 + `brachis_portfolio_dispatch` |
| `bitwise_numeric_kernel` | 位运算与字级算术热循环占主导 | `AdaptiveBoltzmann` + `brachis_eqsat_optimize` + `M3Simplify` |
| `parametric_continuous` | 后期 TPE / GP-EGO 连续阈值寻优活跃 | `SigmoidMadWeighted` + `M2Parameter` / `TpeSample` |

当 `num_islands >= 3` 且开启 `role_specialized_islands = true` 时：
- **0 号岛（`champion_refinement`）**：围绕现任冠军执行微创 Diff、化简与常量精调。
- **中间探索岛 `1..N-2`（`orthogonal_exploration`）**：在 `CleanWithChampionHistory` 下提供首步跨谷保护（允许低至 `0.65 × floor` 入场并在第 `1..R` 步单调爬坡），防止全新算法族在冷启动期被过早淘汰。
- **末号融合岛 `N-1`（`synergistic_fusion`）**：接收跨岛迁移精英与互补专家，集中执行三路结构合并、交叉重组与多专家分发树合成。

### 三层正交门禁与引擎托管 ABBA 配对评测
每次评测按三个正交层级独立判定：
1. **有效测量层（`ValidMeasurement`）**：更新老虎机完成计数、相对父代增益（`parent_baseline`）与 `AdaptiveBoltzmann` 谱系动量，绝不把合法低分探索错误计入故障臂。
2. **踏脚石准入层（`SteppingStoneAdmit`）**：保留孵化期分支中间体、MAP-Elites 行为网格精英与方向感知 Pareto 胜者，同时执行 `stepping_stone_min_score_ratio`（默认 `0.85`）、`max_ast_bloat_ratio`（AST 膨胀超过 `+25%` 需带来 `>= 0.5%` 真实增益）及分层字节码 `require_measured_gain`（热内循环局部变量扩充至 `25..=32` 且高于父代时须提供实测提速）约束。
3. **冠军晋升层（`ChampionPromote`）**：严格限定 `EvalTier::Full`、通过相对现任冠军的 `guard_metrics` 防回退硬校验与空模型反作弊检查，并执行**单一主统计晋升门禁**：ABBA 可选停机模式下采用任意时刻有效 `E-valuator` / 可预测 `aKelly` 序列检验（默认 `max_abba_pairs = 12` 即 6 组，叠加 `e-LOND` 在线 FDR 与 `InfoClockEProcess`；若因 `abba_administrative_stop` 提前中止则输出 `racing_deadline` 诊断），固定样本模式下在 `n >= 6`（如 `paired_abba_repeats = 3`）采用配对 Yuen 截尾 *t* 检验、`n < 6` 采用配对 *t* 检验且要求 Hodges-Lehmann 偏移 > 0（Wilcoxon 符号秩与 Criterion 风格 Tukey `1.5×`/`3×` IQR 离群点计数作为诊断输出）。将已归档的 `Fast`/`Smoke` 候选（或 `pending_confirm_ids` 中的候选）升级至 `Full` 时，新颖性门禁自动豁免精确 SHA 重复拦截（仅发 `confirm_tier_escalation` 软警告且不触发 `is_artifact_retest`；`brachis_evaluate` 也支持显式传 `is_artifact_retest = true`）。全链路门禁输出结构化 `gate_diagnostics`，并由 Proxy Mirage Guard 监测代理胜出却在确认评测中回退的假象（`proxy_mirage_detected`）。

当 `paired_interleaved_eval = true` 且 `paired_abba_repeats >= 1` 时，如果用户评测脚本未自行回传 `paired_baseline_samples`，Python 桥接层会自动把 `BRACHIS_BASELINE_DIR`（Docker 模式下只读挂载至 `/baseline`）中的现任冠军与候选程序按 `[B, C, C, B] × repeats` 交错调度并生成配对样本。

### 四大纯 Rust 原生合成引擎
四大合成引擎运行于 `brachis-core` 内部，并在 SQLite（`portfolio_specialists`、`counterexample_archive`、`verified_primitives`）中单事务原子落库与重启恢复：
- **专家组合与分发树合成（`brachis-core::portfolio`）**：按边际 VBS 增益、单调次模对数加速效用与精确 Shapley 归因筛选互补专家；支持 `AutoFolio` 成对悔值 LOOCV（`n >= 4`）与小样本 `4 <= n <= 9` 下的 `min_leaf_support = 2` 分裂；通过深度 `<= 2` 的残差加权 CART 定位高耗时瓶颈簇；以精确深度 `<= 3` 代价敏感 DP 与确定性分层交叉验证生成零依赖单文件内联 Python/Rust 分发器（`inlined_single_file_source`）。
- **双预言机对抗 CEGIS（`brachis-core::cegis`）**：在随时超时约束下对拍基准与候选程序（支持 `target_path`/`source_path` 别名，原生兼容 `stdin` 与独立子进程 `makefun_dir` 协议，避免选手进程调用 `os._exit(0)` 中断包装器），度量复杂度悔值与 PEP 669 回边计数，通过确定性 `ddmin` + 数值二分收缩最小反例并锁存至 `cegis_smoke_cases.jsonl` 与 SHA-256 去重档案库。
- **评测契约重构与 MDL 原语库（`brachis-core::reformulate`）**：静态提炼评测脚本契约摘要（`EvaluatorInspector`），在规避死胡同与兄弟禁忌（sibling tabu）下排序 8 类算法重构形态，内置 **13 张全局微内核知识卡片**，并通过自顶向下 MDL 反合一与 AST 校验抽取跨精英可复用过程式原语。
- **多语言 `aegraph` 与有界等价饱和内核优化器（`brachis-core::eqsat`）**：基于 `egglog 3.0.0` 结合区间 + `Cvec` 抽象解释、共享子项 DAG 代价抽取与 4,096 组自定义规则反例证伪（按 CPython 3.13 实测校准：`a & ~b` 快于 `(a | b) ^ b`，因此 `(a | b) ^ b` 会化简为 `a & ~b`），支持 Lisp S-表达式、Python/Rust 中缀语法以及跨 `Python`/`Rust`/`C`/`C++`/`CUDA`/`Go` 的 `source_path` + `function_name` 入口，面向 `NativeWord64` / `CPythonBigInt` 抽取最优内核，自动生成 Python `:=` 海象运算符 CSE 并默认提供 Python 3.13 差分+计时实证校验（`verify_python`，返回 `"verified_faster"`、`"equivalent_not_faster"`、实测提速 `< -2.0%` 时的 `"empirical_slowdown"`、`"semantic_mismatch"` 或 `"skipped"`）。

### 纯 Rust 超参数优化器与内置搜索配置
直接面向源码中的 `# EVOLVE-PARAM(name, low=..., high=..., type=int|float|cat, step=...)` 注解（使用 `low=`/`high=`，而非 `min=`/`max=`）执行参数寻优，零 Python 依赖：
- **`sobol`**（带持久游标的低差异准随机序列）、**`tpe`**（多变量 KDE 树结构 Parzen 估计器）、**`cmaes`**（协方差矩阵自适应进化策略）、**`nsga2`**（非支配排序多目标优化器）与 **`gp-ego`**（高斯过程贝叶斯优化，`brachis-cli` 默认启用）。

可通过 `--preset <NAME>` 或 `brachis.toml` 中的 `preset = "..."` 选择 4 大正交搜索模式（完全兼容全部 12 个历史预设别名）：

| 正交模式 | 存档与搜索拓扑 | 父代选择策略 | 典型适用场景 |
| --- | --- | --- | --- |
| `adaptive`（默认） | MAP-Elites + 方向 Pareto + 角色分化多岛 | `AdaptiveBoltzmann` / `SigmoidMadWeighted`（`AdaEvolve` UCB） | 通用算法进化，自动启用差距倍率 `eta` 路由、Hedged-EB/Yuen 配对门禁、Final 模拟器与离线策略回放 |
| `breakthrough` | 渐进拓宽 `MctsTree` + `AdaEvolveRing` | `NormUctLinearDecay` | 大幅算法差距（`eta > 1.35x`），强制两阶段 `PlanSearch` 思想树与山谷穿越孵化 |
| `micro_kernel` | Objective Pareto + 精英岛屿环 + `InfoClockEProcess` | `SigmoidMadWeighted` | 高编译税 / CPython 3.13 16 槽位字节码配额与 `egglog 3.0` 内核极限压榨 |
| `portfolio` | MAP-Elites + 方向 Pareto | `ParetoFrequency` + `ThompsonSampler` | 多实例异构专精算法组合与单文件内联分发器合成 |

## MCP 服务器与编程智能体

一键为 Antigravity、Claude Code、Codex 与 Cursor 安装内置 [`brachis-mcp`](./skills/brachis-mcp/SKILL.md) 技能：

```bash
brachis init-skills --target all --scope global
# 或仅安装到当前项目工作区：
brachis init-skills --target all --scope project
```

在 MCP 客户端中注册 `evolve`（`stdio` 模式确保 `stdout` 仅输出纯净 JSON-RPC 帧；HTTP `/mcp` 强制回环绑定并启用 Host/Origin DNS 重绑定校验）：

```json
{
  "mcpServers": {
    "brachis": {
  "command": "brachis",
      "args": ["mcp", "--transport", "stdio"],
      "env": { "BRACHIS_LOG": "warn" }
    }
  }
}
```

**Codex CLI**（`~/.codex/config.toml`）：

```toml
[mcp_servers.brachis]
command = "brachis"
args = ["mcp", "--transport", "stdio"]
env = { BRACHIS_LOG = "warn" }
```

- **核心演化循环（8 个）**：`brachis_run_init`、`brachis_next_task`（默认 `detail="compact"`，传 `"full"` 展开 `top_cegis_counterexample` 与 `proxy_mirage_detected`）、`brachis_evaluate`（全链路 `gate_diagnostics` 与 Proxy Mirage Guard）、`brachis_eval_poll`、`brachis_tpe_suggest`（支持 `return_patched_source`/`apply_to_branch`）、`brachis_status` 与 `brachis_handoff_brief`（暴露 `speedup_vs_seed`、`gate_attribution_summary`、`operator_bandit_weights`、`pending_confirm_count`/`pending_confirm_ids`、`proxy_mirage_events`、`latched_cegis_count`）、`brachis_search_archive`。
- **超网画像与零预算快筛控制面（5 个）**：`brachis_list_runs`、`brachis_profile_task`、`brachis_precheck`（分层字节码策略）、`brachis_submit_observations`、`brachis_supernet`（8 个动作：`inspect`、`gepa_merge`、`mcts_thought_align`、`evolve_strategy`、`reset_window_monitor`、`commit_paradigm`、`release_ticket`、`vary_candidate`；默认 `lightweight_bandit` 模式）。
- **诊断、分支与策略回放（5 个）**：`brachis_probe`、`brachis_record_insight`、`brachis_checkout_branch`、`brachis_dream_replay`、`brachis_promote_policy`。
- **程序合成与校验导出（5 个）**：`brachis_portfolio_dispatch`（`AutoFolio` 成对悔值 LOOCV `n >= 4` + 单文件 Python/Rust 内联器）、`brachis_adversarial_cegis`（`target_path`/`source_path` 别名 + 烟测锁存）、`brachis_extract_primitives`（13 张内置全局微内核知识卡片）、`brachis_eqsat_optimize`（多语言 `aegraph` + `egglog 3.0.0`，`source_path` + `function_name`，实证 `verify_python`）、`brachis_export_champion`。
- **外部评测、溯源与事务恢复（8 个）**：`brachis_capabilities`、`brachis_freeze_proposal`、`brachis_commit_external_result`、`brachis_get_receipt`、`brachis_events_since`、`brachis_recovery_state`、`brachis_review_measurement`、`brachis_record_usage`。
- **无头零 API Key CLI 对等入口**：`brachis tools`、`brachis call`、`brachis resource`、`brachis step`。
- **8 个按行切片 `brachis://` 资源**（7 个运行级资源 + 1 个静态契约文档）：`summary`、`insights{?lines}`、`programs/{id}/source{?path,lines}`（别名：`candidates/{id}/source{?path,lines}`）、`programs/{id}/diff`、`programs/{id}/profile`、`programs/{id}/log`、`programs/{id}/artifacts` 与 `brachis://docs/evaluator-contract`（通过 1-indexed `?lines=start-end` 将单轮上下文控制在 `<400` token）。
- **3 个内置提示词**：`brachis_loop`、`brachis_postmortem`、`brachis_flush_restart`。
- **跨进程无损恢复与安全护栏**：MCP 服务重启后，任意引用历史 `run_id` 的工具调用都会从 SQLite 透明自动恢复（包含工单、多岛、架构路由与合成表）；所有写入类工具均在原始 JSON 参数层拦截密钥与凭证字段。

## 配置说明

`Brachis` 采用强类型 `brachis.toml` 配置，CLI 与 MCP `brachis_run_init` 均会自动发现并加载工作区 `brachis.toml`（可通过 `config_path` 或显式参数覆盖）。支持将 `[metrology]` 键（`rival_steady_ms`、`aspiration_target_ms`、`max_abba_pairs`、`enforce_bytecode_quotas`、`bytecode_warn_hot_locals`、`bytecode_require_bench_hot_locals`、`bytecode_hard_max_hot_locals`、`futility_alpha`、`futility_se_z`、`enable_online_fdr`、`enforce_change_manifest`、`max_compile_tax_bytes`）与 `guard_metrics` 扁平写在顶层并自动归一化到 `[metrology]` / `[evaluator]`。历史 YAML 配置或检查点目录可通过 `brachis migrate <INPUT> -o brachis.toml` 无缝迁移：

```toml
preset = "adaptive"
max_iterations = 80
target_score = 0.98
early_stopping_patience = 12
convergence_threshold = 0.001
early_stopping_metric = "combined_score"
candidate_paths = ["src/kernel.py", "src/helpers.py"]

[llm]
api_base = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
temperature = 0.7
top_p = 0.95
max_tokens = 4096
timeout_secs = 120
retries = 3

[[llm.models]]
provider = "openai"
name = "gpt-5"
api_base = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
weight = 1.0

[database]
num_islands = 4
feature_dimensions = ["complexity", "diversity"]
feature_bins = 8

[dream]
enable_dream_replay = true
branch_width = 4
refine_steps = 3
baseline_mode = "clean_with_champion_history"
use_shared_trace_pool = true

[adaptive_arch]
enabled = true
saturation_patience = 24
urgent_migration_cooldown = 4
role_specialized_islands = true

[evaluator]
sandbox_mode = "local" # local | trusted_host | docker
paired_interleaved_eval = true
paired_abba_repeats = 2 # 默认 2 => n=4 固定样本配对 t；设 3 => n=6 配对 Yuen（或可选停机 ABBA e-process/aKelly，默认 max_abba_pairs = 12）
compliance_mode = "auto" # auto | makefun_strict | off
max_ast_bloat_ratio = 0.25
# 相对现任冠军允许的最大回退比例（如 0.25 表示延迟类指标最多允许慢 +25%，0.0 表示零容忍）
guard_metrics = { max_case_ms = 0.25 }
cascade_evaluation = true
cascade_thresholds = [0.5, 0.75, 0.9]
parallel_evaluations = 4
use_llm_feedback = false

[prompt]
diff_based_evolution = true
full_rewrite_probability = 0.15
# MCP `brachis_run_init` 默认将多文件工作区的 `max_code_length` 设为 262144 字节（256 KiB），
# 可在此处或工具参数中显式覆盖。
max_code_length = 262144
```

## CLI 命令参考

全部 15 个子命令均支持全局参数 `--log-level <LEVEL>`（环境变量 `BRACHIS_LOG`，默认 `info`，严格输出至 `stderr`）：

| 命令 | 用途 | 关键参数 |
| --- | --- | --- |
| `brachis init [DIR]` | 生成 `brachis.toml` 与起步评测脚手架 | `--preset`、`--makefun`、`--name`、`--force` |
| `brachis run [PROGRAM] [EVALUATOR]` | 执行全自动演化优化 | `-c/--config`、`-o/--output`、`-t/--target-score`、`--preset`、`--iterations`、`--concurrency`、`--resume`、`--run-id`、`--with-ui`、`--ui-bind`、`--provider`、`--model`、`--primary-model`、`--secondary-model`、`--api-base`、`--max-budget-usd`、`--max-total-tokens`、`--state-dir`、`--sandbox <local\|trusted-host\|docker>`、`--docker-image`、`--makefun-manifest`、`--candidate-files`、`--evaluator-args`、`--enforce-change-manifest`、`--dry-run` |
| `brachis tune <TARGET>` | 使用纯 Rust 扫描 `# EVOLVE-PARAM(name, low=..., high=..., type=int, step=...)` 可调常量（`low=`/`high=`，非 `min=`/`max=`） | `--eval-cmd`、`--algo <sobol\|tpe\|cmaes\|nsga2\|gp-ego>`、`--trials`、`--startup-trials`、`--objectives`、`--seed`、`--write-best`、`--json` |
| `brachis bench --entry <PATH>` | `wait4` 净 CPU 基准、四阶段 Amdahl 拆解、Oracle 与 A/B 统计 | `--compare`、`--decompose`、`--input`、`--interpreter`、`--warmup`、`--repeats`、`--null-repeats`、`--timeout-secs`、`--oracle`、`--alpha`、`--sandbox <local\|trusted-host\|docker>`、`--docker-image`、`--makefun-manifest`、`--verify-compliance`、`--json` |
| `brachis status` | 查看运行进度、存档精英与预算消耗 | `--state-dir`、`--run-id`、`--json` |
| `brachis inspect` | 查看候选源码、多文件 Diff、洞察或账本切片 | `--state-dir`、`--run-id`、`--candidate`、`--insights`、`--code`、`--diff`、`--events <N>`、`--json` |
| `brachis migrate <INPUT>` | 转换 YAML/TOML 配置或检查点目录（`metadata.json` + `programs/`） | `-o/--output` |
| `brachis replay <PATH>` | 重放并校验 SHA-256 哈希链 `ledger.jsonl` 或 SQLite `brachis.db` | `--until-seq`、`--verify`、`--json` |
| `brachis mcp` | 启动 MCP 服务器（`stdio` 或 Streamable `http`） | `--transport <stdio\|http>`、`--state-dir`、`--bind`、`--with-ui`、`--stateless`、`--legacy-session-mode <true\|false>` |
| `brachis ui` | 启动嵌入式实时 Web 控制台 | `--dir`、`--bind`、`--poll-ms`、`--run-id` |
| `brachis init-skills` | 安装内置 `brachis-mcp` 技能并打印客户端配置片段 | `--target <all\|antigravity\|claude\|codex\|cursor>`、`--scope <global\|project>`、`--project-dir`、`--skills-dir` |
| `brachis tools` / `call` / `resource` / `step` | 31 个 MCP 工具与 8 个 `brachis://` 资源的零 API Key 无头对等入口 | 工具名 / URI 与 JSON 参数 |

## LLM 后端支持

全部 13 种后端在发起请求前均执行原子级 `BudgetGuard` 预算守卫（`--max-budget-usd`、`--max-total-tokens`，断点续跑 `--resume` 自动继承已用额度与上限），并支持在 `EnsembleProvider` 中按权重组合调度：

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

任意其他 OpenAI 兼容服务（vLLM、Groq、LiteLLM 等）均可通过 `openai` 配合 `--api-base` 接入。

## 嵌入式实时控制台

执行 `brachis ui --dir .brachis`，或在 `brachis run` / `brachis mcp --transport http` 中附加 `--with-ui` 复用同一回环端口。所有前端资产（`index.html`、`styles.css`、`i18n.js`、`charts.js`、`arch_views.js`、`app.js`）通过 `rust-embed` 编译进单一二进制，强制启用严格 CSP（`default-src 'self'`、`X-Frame-Options: DENY`、`nosniff`、`no-referrer`、`no-store`）：

- **7 大实时视图**：`Overview`（冠军演进曲线 + 四阶段 Amdahl 编译税拆解）、`Architecture & Synthesis`（实时 ProblemRegime 状态机轨迹、PES 因果摘要、专家组合、AST 校验原语库与 CEGIS 反例档案）、`MAP-Elites`（交互式行为特征网格）、`Pareto`（带 `(↑)`/`(↓)` 优化方向标识的前沿散点与明细表）、`Lineage`（多分支谱系树 + 多文件统一/分栏 Diff + 候选详情检查器）、`Islands`（交互式 SVG 角色分化多岛迁移拓扑环）与 `Bandit`（臂可靠性统计 + 死胡同范式台账），原生支持实时 **EN / 中文** 双语切换。
- **12 个只读 REST 接口 + SSE**：`/api/health`、`/api/runs`、`/api/runs/{id}/snapshot`、`/api/runs/{id}/architecture`、`/api/runs/{id}/programs/{pid}`、`/api/runs/{id}/diff/{pid}`、`/api/runs/{id}/map-elites`、`/api/runs/{id}/pareto`、`/api/runs/{id}/tree`、`/api/runs/{id}/bandit`、`/api/runs/{id}/migrations`、`/api/runs/{id}/insights` 以及 `/events`。

## 质量验证

运行完整 CI 验证门禁（代码格式化、`clippy -D warnings`、工作区与 `--features gp-ego` 全量测试、黄金向量覆盖校验、14 项架构/安全/`≤ 2,000` 行红线检查、Git 卫生、统计校准自检以及实时 HTTP/SSE/stdio/skills 端到端冒烟）：

```bash
./scripts/ci_check.sh          # 标准验证门禁
./scripts/ci_check.sh --full   # 含二进制、MCP 与 Web UI 端到端冒烟的扩展门禁
```

## 许可证

本项目基于 [Apache-2.0 许可证](./Cargo.toml) 开源。
