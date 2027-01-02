<div align="center">

# Brachis

**基于原生 Rust 构建的自主算法发现与统计学严谨代码优化引擎。**

*7-Crate 六边形微内核 · 问题自适应多岛演化 · 统一真超网 · 物理 Git 分支工作树 · Takahama-Sakai 软门控与任意时刻有效统计门禁 · `ast-grep` / `egglog` / `oxiz` / `Sketch-IR` 合成引擎 · 6 工具极简 MCP 适配器（`~8.1 KB`）· Monty 与 Rhai 代码模式 · 21 子命令 CLI 对等入口 · 零 Node 内嵌实时控制台*

[![Rust 2024](https://img.shields.io/badge/Rust-2024_%281.90%2B_%2F_1.98%2B_sandbox%29-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/brachis-mcp)
[![Zero-Node UI](https://img.shields.io/badge/Dashboard-Embedded_Zero--Node-B45309)](./crates/brachis-ui)

[English](./README.md) | **简体中文**

[核心特性](#核心特性) · [性能基准](#性能基准) · [快速开始](#快速开始) · [系统架构](#系统架构) · [核心引擎](#核心引擎) · [MCP 与编程智能体](#mcp-服务器与编程智能体) · [配置说明](#配置说明) · [CLI 参考](#cli-命令参考) · [实时控制台](#嵌入式实时控制台) · [质量验证](#质量验证)

</div>

---

`Brachis`（单一原生二进制 `brachis`）是一套面向算法发现、多文件代码重构与高性能内核加速的原生 Rust 演化优化引擎，以微秒级净 CPU 遥测、统计学显著性门禁与沙盒化程序合成核验每一次性能跃迁。

同一个确定性六边形内核（`brachis-core` + `brachis-sandbox` + `brachis-api`）原生驱动**三种一等工作流**：

- **全自动 CLI 运行器（`brachis run`）**：接入 13 种 LLM 后端，提供硬预算上限、多文件反思补丁、独立临时目录候选暂存与纯 Rust 参数寻优。
- **极简 6 工具 MCP 适配器（`brachis mcp`）与 21 子命令 CLI 对等入口**：严格暴露 **6 个规范领域工具**（`brachis_workspace`、`brachis_evolve`、`brachis_evaluate`、`brachis_synthesize`、`brachis_diagnose`、`brachis_exec` —— `tools/list` 仅约 `8.1 KB`，较旧多工具表面**缩减 ~95.4%**）、**1 个静态 + 16 个模板只读 `brachis://` 资源**（支持按需懒加载 action schema 与 `?lines=start-end` 行切片）、**3 个工作流提示词**以及**受限 Monty Python + Rhai 代码模式**，并可通过 `brachis workspace|evolve|evaluate|synthesize|diagnose|exec` 与 `brachis tools|call|resource|step` 零 API Key 无头调用。
- **嵌入式实时 Web 控制台（`brachis ui`）**：复用 `brachis-api` 统一读投影直接观测崩溃安全 WAL SQLite 与 SHA-256 哈希链账本，零 Node 依赖，开箱即用。

```bash
# 编译原生 Release 二进制（Rust 2024；工作区 MSRV 1.90，含 brachis-sandbox 的全量构建需 >= 1.98）
cargo build --release

# 初始化工作区，拆解编译税与净求解耗时，并挂载实时控制台启动优化
brachis init my-opt --preset adaptive --name kernel-sprint
brachis bench --entry ./src/solver.py --decompose
brachis run -c my-opt/brachis.toml --candidate-files src/solver.py --iterations 60 --with-ui
```

## 核心特性

传统的单文件循环微调在真实工程攻坚中常因四个根因失效：原地覆写会把搜索锁死在旧算法的局部最优里，计时抖动会把偶然高分误判为假冠军，不透明的硬门控在拒绝踏脚石时缺乏可操作归因，而臃肿的工具定义在读代码前就耗尽了智能体上下文窗口。`Brachis` 从底层系统架构逐一消除这些痛点：

- **7-Crate 六边形微内核与单一事实源服务层（`brachis-api`）**：将命令注册表（`CommandSpecRegistry`）、强类型领域 Schema、`Uuid::new_v5` + 纯 Rust `blake3` 幂等与工作区快照、共享 UI/MCP 读投影、懒加载资源路由与可插拔代码模式运行时（`MultiExecRuntime`）收口到 `brachis-api`，将 `brachis-mcp` 瘦身为约 1.5k 行的纯 `rmcp` 协议薄适配层。
- **统一因果搜索脊柱 `SearchSpine` 与低预算多岛聚焦（`brachis-core::governor::search_spine`）**：将低预算（10–100 次评测）搜索调度收敛为单一两级因果路由器：阶段 A 按预算动态聚焦活跃岛屿（`effective_active_islands`），彻底避免低预算下 5 岛互相饿死；阶段 B 从实时分阶段耗时、编译税、热循环局部槽位与 `CounterexampleArchive` 提取 `HotspotTarget`（`CompileOrImportTax`、`IoParse`、`CoreSearchOrDual`、`HotBytecodeSlots`、`CounterexampleRepair`、`SpecialistNiche`）；阶段 C 优先触发 Tier-0 确定性零 LLM 合成动作（`ZeroLlmCegisVerify`、`ZeroLlmParamSweep`、`ZeroLlmEqSatSplice`、`ZeroLlmPortfolioMerge`），再通过 6 臂折扣老虎机采样 Tier-1 热点导向 LLM 变异。物理 `W × R` Git 分支工作树（`.brachis/runs/<run_id>/branches/b<idx>/`）配合 9 状态方向目录隔离假设，角色分化多岛自动划分 0 号冠军精炼岛、中间探索岛与末号融合岛。
- **IPS/ESS 去偏 Dream-RSI 回放与超网兼容（`brachis-core::{dream,supernet}`）**：离线 5 点 $\beta$ 回放对历史轨迹节点计算截断逆倾向权重（`w_i = clamp(pi_cand / max(pi_beh, 0.05), 0.1, 10.0)`）与 Kish 有效样本量 `ESS = (sum w_i)^2 / sum(w_i^2)`，仅在 `ips_reward_delta > 0.0 && effective_sample_size >= min_ess` 时晋升候选策略，阻断低 ESS 幸存者偏差。`SearchSpine` 与 `StrategySupernet`（`brachis_evolve(action="supernet_op")` 与 `brachis://runs/{id}/supernet/dag`）完全兼容。
- **Takahama-Sakai 动态软门控、实证反事实块级 `TCI(h_k)` 与不饿死的任意时刻有效统计门禁**：解耦*有效测量*（相对父代增益更新老虎机）、*踏脚石准入*（Takahama-Sakai 动态软阈值 $\epsilon_t$、质量底线、软裕度字节码/AST 诊断、MAP-Elites / `DnsPareto` 容器）及*全局冠军晋升*（严格限 `EvalTier::Full`，引擎托管 `[B, C, C, B] × repeats` 交错配对、`E-valuator` / `aKelly` 序列检验或固定样本配对 Yuen / 配对 *t* 检验且要求 Hodges-Lehmann 偏移 > 0、`ShiryaevRobertsDetector`/`CusumEDetector` 锚点漂移重标定、仅在 Tier-3 正向晋升时触发且不饿死的 `ELondMode::EpochFlatTop { epoch_horizon: 40 }` 在线 FDR、`guard_metrics` 防回退上限及诚实作用域化 `robust_audit`）。每次评测产出统一 `GateReceipt`（含 `required_delta_to_pass`）与真实实证单块反事实归因 `TCI(h_k)`（`compute_empirical_counterfactual_tci`，定位回归罪魁 `dominant_hunk` 并标记可抢救的正向块 `salvageable_hunks` 及 `empirical_score_delta`/`phase_deltas_ms`），可通过 `brachis_diagnose(action="gate_margins" | "counterfactual_tci")` 查询。
- **四大纯 Rust 原生合成引擎**：
  - *专家组合与分发树（`brachis-core::portfolio`）*：边际 VBS 增益、精确 Shapley 归因、`AutoFolio` 成对悔值 LOOCV（`n >= 4`）、深度 `≤ 2` 残差 CART 与精确深度 `≤ 3` 代价敏感单文件 Python/Rust 分发器（`brachis_synthesize(action="portfolio_dispatch")`），超越单一最佳专家时由 `AutonomousRunner` 直接以零 LLM 提案落地评测。
  - *对抗 CEGIS 与纯 Rust SMT（`brachis-core::cegis`）*：进程组随时超时双预言机对拍、纯 Rust `oxiz 0.3.5` `QF_BV` 位向量 SMT 校验与证伪回退、`ddmin` + 数值二分最小反例收缩并锁存至 `cegis_smoke_cases.jsonl`（`brachis_synthesize(action="cegis_verify")`）。
  - *评测契约重构、`Sketch-IR` 与 MDL 原语库（`brachis-core::reformulate`）*：两阶段 PlanSearch 观测提交（`brachis_evolve(action="submit_observations")`）、**6 族 `Sketch-IR`** 算法模板（省略语言时按运行入口扩展名自动推断，`brachis_synthesize(action="sketch_expand")`）、**13 张内置全局微内核知识卡片**与 AST 校验 MDL 过程式原语（`brachis_synthesize(action="extract_primitives")`）。
  - *多语言 CST `aegraph` + `egglog 3.0.0`（`brachis-core::eqsat`）*：基于 `ast-grep 0.51` + `tree-sitter-cuda` 支持 Luminal 循环/融合标记、`PreservedAnalysesCache`、无损 CST 回写至 `optimized_source` 以及编译态/解释态诚实代价校准：对编译目标（`Rust`/`C`/`C++`/`CUDA`/`Go` / `NativeWord64`），LLVM `-O3` 可自动规范化的标量代数恒等式（如 `x * 2` vs `x << 1`、无符号 `x % 4` vs `x & 3`）按零净运行收益计并置 `llvm_o3_equivalent = true`，仅在真实 LICM 循环外提、死代码消除或多复用 CSE 时报告正收益；对 `Python`，按 CPython 3.13 校准的 `CPythonBigInt` 代价（`a & ~b` → 无 `~` 的 `((a | b) ^ b)`、16 槽位局部约束）与实证校验提供真实解释器加速（`brachis_synthesize(action="eqsat_fuse")`）。
- **独立安全沙盒、作用域化 `robust_audit` 与真实硬件遥测（`brachis-sandbox`、`brachis-core::eval`）**：集成固定白名单 `cel 0.16` 谓词求值、`monty 1.8` Python 代码模式（2 GiB `MontyLimitedAllocator` 硬顶、挂起步数上限、`read_resource` 自动反序列化 JSON 为 `dict`）与诚实作用域化 `robust_audit`（`run_robust_audit_scoped` 明确区分 `Passed`/`Failed`/`Skipped`、`checks_executed` 与 `checks_skipped`，基于真实重复运行与同质逐例输出校验，绝不虚增 `checks_run` 或自比 `score`）。子进程隔离支持 macOS Seatbelt、轻量 Linux `bwrap`（`bubblewrap`）命名空间隔离（`--unshare-ipc/uts/pid`、按需 `--unshare-net`、`--die-with-parent` 与只读/显式可写挂载）、`rlimit` 及加固 Docker，并采集跨平台 `ru_minflt`/`ru_majflt` 缺页计数与真实 Linux 子进程 `perf_event_open` 硬件计数。
- **全量原子 `snapshot`/`rollback` 与单二进制系统工程品质**：`brachis_workspace(action="snapshot"|"rollback")` 导出并恢复经 BLAKE3 校验的完整 `FullRunSnapshot`（涵盖 `run_row`、`programs`、`measurements`、`islands`、`map_elites`、`pareto_frontier`、`bandit_states`、`tpe_trials`、`portfolio_specialists`、`counterexample_archive`、`verified_primitives` 及 `git_accepted_oid`），在单次 SQLite 写事务中原子替换并调用 `EngineHandle::reload_from_db` 同步重载在线 `Governor`。零 Python 运行时核心、带子孙进程回收的进程组 `wait4` 净 CPU 计时、无死锁 `gate → slot → host` 跨进程槽位池隔离、纯 Rust `# EVOLVE-PARAM` 调参器（`sobol`、`tpe`、`cmaes`、`nsga2`、`gp-ego`）以及编译期 `arch_lints` 强制隔离边界。

## 性能基准

### 端到端算法发现实测（未见测试集）

在多套异构 NP-hard 算法评测集上执行交错配对 A/B 计时验证，并与参考预言机逐例比对，全部测试实例达到 **100% 精确一致**：

| 问题评测集 | 基线中位耗时 | 发现冠军耗时 | 加速比 | 精确校验 | 关键涌现机制 |
| --- | ---: | ---: | ---: | :---: | --- |
| **精确带权最小集合覆盖（761 例 `p1+p2`，21,863 子集 — 纯 `std` Rust 内核）** | `190.0 ms`（参考基线）/ `5.35 ms`（Rust 起步） | **`1.5826 ms`**（端到端）/ `1.1619 ms`（纯求解） | **120.06×**（vs `190 ms`）/ **3.38×**（vs 起步） | 4/4 参考 + 5/5 Oracle + 11/11 合成 + **5,000/5,000 DP Fuzz** | 零 `unsafe` SoA `u64` 位掩码内核、唯一/支配集合剥离、混合 DFBB + 惰性 A* 下界 |
| **精确图最小着色** | `38.70 ms` | `0.386 ms` | **100.15×** | `16/16` 精确 | DSATUR 饱和度排序 + 团下界剪枝 + Mycielski 结构特解 + 树/二分图精确 DP |
| **精确带权最大独立集** | `105.93 ms` | `2.14 ms` | **49.57×** | `16/16` 精确 | 0/1/2 度精确图核化约简 + 连通分量拆解 + 树形带权 DP + 位集分支定界 |
| **精确带权最小集合覆盖（Python 未见评测集）** | `23.72 ms` | `2.44 ms` | **9.70×** | `16/16` 精确 | 必选元素与支配集合核化约简 + 位掩码分支定界 + LP/贪心下界 |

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

工作区 Crate 采用 Rust 2024、`rust-version = "1.90"`；包含 `brachis-sandbox`（`monty 1.8`）的全量工作区构建需要 Rust `>= 1.98`。高斯过程贝叶斯优化（`gp-ego`）已在 `brachis-cli` 中默认启用：

```bash
# 克隆并编译优化版 Release 二进制
git clone https://github.com/zanw1/brachis.git
cd brachis
cargo build --release

# 或直接安装 `brachis` 至 ~/.cargo/bin
cargo install --path crates/brachis-cli

# 为主流编程智能体一键安装内置 MCP 工作流技能
brachis init-skills --target all --scope global
```

## 快速开始

```bash
# 1. 生成项目配置与起步评测脚手架
brachis init my-opt --preset adaptive --name kernel-sprint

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

# 6. 在单个回环端口上同时启动 6 工具 MCP 适配层与实时 Web 控制台（或直接通过 CLI 无头调用）
brachis mcp --transport http --bind 127.0.0.1:8787 --with-ui
brachis tools --json
brachis diagnose --action gate-margins --run-id <run_id> --json
brachis exec --language python --script 'read_resource("brachis://workspace/config")'
```

### 入门示例项目

- [examples/hello_python_opt](./examples/hello_python_opt/README.md) — 朴素 `O(Q * N)` Python 区间和基线（最优方案约 50× 加速），开箱支持 `brachis call` / `brachis step` / MCP。
- [examples/hello_rust_kernel](./examples/hello_rust_kernel/README.md) — Rust 位掩码微内核，演示通过 `brachis_synthesize(action="eqsat_fuse")` 执行 `aegraph` LICM 提升与 `egglog` 代数强度削减。
- [examples/hello_cpp_cuda_kernel](./examples/hello_cpp_cuda_kernel/README.md) — C++ 与 CUDA `__global__`/`__device__` 核函数，演示多语言 `ast-grep` + `aegraph`/`eqsat` 提升。

## 系统架构

工作区划分为 **7 个硬隔离的 Rust Crate**，围绕六边形服务核心（`brachis-api`）组织。CI 通过 `arch_lints` 在编译和测试阶段强制校验 Crate 边界、零 `too_many_arguments` 放行、零内部版本号后缀以及所有源码、测试、脚本与前端文件单文件 `≤ 2,000` 行红线。

### 工作区拓扑与强制架构边界

```mermaid
flowchart TB
  CLI["brachis-cli\n单一原生二进制 · 21 个子命令"]
  API["brachis-api\n单一事实源命令注册表 · 服务门面\n幂等快照 · 读投影 · 代码模式运行时"]
  CORE["brachis-core\n确定性演化与程序合成核心"]
  SANDBOX["brachis-sandbox\nCEL · Monty Python · 作用域化防刷分审计"]
  LLM["brachis-llm\n13 种 LLM 后端 · 自治运行器 · 工单消费者"]
  MCP["brachis-mcp\nrmcp 3.17 薄适配层 · 6 工具 · 1+16 资源 · 3 提示词"]
  UI["brachis-ui\nAxum · 12 REST 接口 · SSE · 内嵌模块化前端"]

  CLI --> API
  CLI --> CORE
  CLI --> LLM
  CLI --> MCP
  CLI --> UI

  API --> CORE
  API --> SANDBOX

  LLM --> API
  LLM --> CORE
  MCP --> API
  MCP --> CORE
  UI --> API
  UI --> CORE

  AGENTS["外部编程智能体\n(stdio 纯 JSON-RPC 或 HTTP /mcp)"] <--> MCP
  BROWSER["浏览器实时控制台\n(严格 CSP · 中英双语)"] <--> UI
  CORE --> STORAGE[("单事务原子 WAL SQLite\n+ SHA-256 哈希链 ledger.jsonl\n+ 内容寻址 blobs/\n+ Git 物理分支工作树")]
```

| Crate | 核心模块布局 | 核心职责 | CI 强制边界（`arch_lints`） |
| --- | --- | --- | --- |
| **`brachis-core`** | `governor/`（acceptance、pregate、commit、`search_spine.rs`、`gate_receipt.rs`、`tci_attribution.rs`、`gate_diagnostics.rs`、`adaptive_arch.rs`、recovery）、`portfolio/`、`cegis/`（含基于 `oxiz` 的 `smt_check.rs`）、`reformulate/`（含 `sketch_ir.rs`、`primitive_verifier.rs`）、`eqsat/`（含基于 `ast-grep` + `tree-sitter-cuda` 的 `cst.rs`、`cache.rs`、`multilang_lift.rs`）、`archive/`（`MapElites`、`DnsPareto`、MCTS、多岛）、`selection/`（`OperatorBanditPolicy`、`boltzmann.rs`、Rhai 沙盒）、`dream/`（IPS/ESS 回放）、`eval/`（`soft_gate.rs`、`tiered_racing.rs`、`slot_pool.rs`、`EpochFlatTop` `e-LOND`、`E-valuator`、Seatbelt/Linux `bwrap`/rlimit/Docker、子进程 `perf_event_open` + 缺页计数）、`tuner/`、`storage/`（`FullRunSnapshot`） | 纯 Rust 确定性内核、统一 `SearchSpine`、四大合成引擎、物理分支工作树、Takahama-Sakai 软门控与配对统计门禁、实证反事实 TCI 归因、IPS 去偏离线回放与全量原子快照/回滚持久化。 | 零工作区 Crate 依赖；零 Python 运行时依赖；零 LLM 网络依赖；单事务原子提交与重启无损恢复。 |
| **`brachis-sandbox`** | `cel_gate.rs`、`code_mode.rs`、`robust_audit.rs` | 独立隔离执行与审计：`cel 0.16` 白名单谓词、`monty 1.8` Python 代码模式（`MontyLimitedAllocator` + 挂起上限）与作用域化 `robust_audit`（`AuditCheckVerdict::{Passed, Failed, Skipped}`）。 | 零工作区 Crate 依赖；`rust-version = "1.98"`；零 `wasmtime`/`wat` 依赖（`no_zombie_wasmtime_dependency`）；沙盒内零文件系统/网络访问。 |
| **`brachis-api`** | `commands.rs`、`service.rs`、`backend.rs`、`engine/`（模块化 `init_status`、`next_task`、`evaluate`、`workspace_diag`、`synthesis/`、`dream`、`external_ops`、`recovery_ops`）、`idempotency.rs`、`projections.rs`、`resources.rs`、`exec_runtime.rs`、`provenance.rs`、`types/` | 单一事实源六边形应用层：6 个强类型领域命令、`CommandSpecRegistry`、`Uuid::new_v5` + 纯 Rust `blake3` 幂等与快照、共享 UI/MCP 读投影、`brachis://` 资源与懒加载 action-schema 路由、以及 `MultiExecRuntime`（Monty + Rhai）。 | 仅依赖 `brachis-core` 与 `brachis-sandbox`。 |
| **`brachis-llm`** | `providers/`（13 种后端 + 加权集成 + 原子 `BudgetGuard`）、`prompt/`、`judge.rs`、`runner.rs`、`ticket_consumer.rs` | 并发多分支自治演化循环、独立临时目录候选暂存、反思重试、多文件补丁/全量重写生成与 LLM-as-Judge 级联融合。 | 仅依赖 `brachis-api` 与 `brachis-core`。 |
| **`brachis-mcp`** | `server.rs`、`resources.rs`、`prompts.rs`、`tasks.rs`、`skills_install.rs`、`lib.rs`（约 1.5k 行） | 封装 `brachis-api` 的 `rmcp 3.17` 极简协议薄适配层：**严格 6 工具**（`~8.1 KB` Schema）、1 个静态 + 16 个模板 `brachis://` 资源、3 个提示词、异步 MCP 任务、密钥参数拦截、DNS 重绑定防护与内嵌技能安装器。 | **严禁**依赖 `brachis-llm`；`stdio` 模式 `stdout` 仅输出 JSON-RPC 帧，日志严格写入 `stderr`。 |
| **`brachis-ui`** | `state/`（消费 `brachis_api::projections`）、`api.rs`、`sse.rs`、`lib.rs`、`assets/`（`index.html`、`boot.js`、`styles.css`、`i18n.js`、`charts.js`、`arch_views.js`、`app.js`） | 只读 WAL SQLite 观测器、跨进程 `PRAGMA data_version` SSE 流、架构与合成遥测面板、交互式 SVG 岛屿拓扑迁移环与零 Node 内嵌控制台。 | **严禁**依赖 `brachis-llm` 与 `brachis-mcp`；严禁 `.innerHTML`、`eval(`、`document.write(` 与外部资源 URL。 |
| **`brachis-cli`** | `main.rs`（安装 `MontyLimitedAllocator`）、`commands/`（`init`、`run`、`tune`、`bench`、`status`、`inspect`、`migrate`、`replay`、`mcp`、`ui`、`init_skills`、`agent` -> `tools`/`call`/`resource`/`step` + 6 个领域直调子命令） | 组装全部能力的统一命令行二进制（`brachis`，共 21 个子命令），支持单端口共驻 MCP 与 Web UI。 | 面向 6 个库 Crate 的薄命令外壳。 |

### 端到端演化执行闭环

```mermaid
flowchart LR
  P0["0. 诊断瓶颈\n四阶段互斥 Amdahl\n编译税 vs 净求解耗时"] --> P1["1. 路由与分支\n5 架构区自适应路由\nW × R 物理 Git 工作树\nStrategySupernet 权威调度"]
  P1 --> P2["2. 变异与前置门禁\n多文件 Diff / 全量重写\n作用域 · 不可变块 · 去重\n软字节码与合规检查"]
  P2 --> P3["3. 沙盒分层评测\nT1 -> T2 -> T3 逐级升级\n引擎托管 ABBA 配对\nwait4 净 CPU · 防刷分审计"]
  P3 --> G1["4a. 有效测量层\n相对父代增益\n老虎机与谱系动量更新"]
  G1 --> G2["4b. 踏脚石准入层\nTakahama-Sakai 动态软 ε_t\nMAP-Elites · DnsPareto"]
  G2 --> G3["4c. 冠军晋升层\n严格限 Full 层级\nE-Process / 配对 Yuen\nEpochFlatTop e-LOND"]
  G3 --> P5["5. 原子落库与归因\n单事务 WAL SQLite\nGateReceipt + 块级 TCI(h_k)\nSHA-256 账本 + Blobs"]
  P5 -->|"离线延迟巩固"| REPLAY["6. Dream 策略回放\n5 点 β 网格零成本回放\n严格胜过现任才热替换"]
  REPLAY --> P1
```

## 核心引擎

### 自适应问题架构路由与角色分化多岛迁移
`AdaptiveArchController` 持续采集 `compile_tax_pct`、逐实例 VBS 差距与耗时变异系数、位运算密度及超参调优状态，在 5 个架构区之间带滞回自动切换：

| 架构区（`ProblemRegime`） | 触发遥测特征 | 默认选择策略与算子侧重 |
| --- | --- | --- |
| `cold_start_micro_constant` | `compile_tax_pct >= 18%` | `SigmoidMadWeighted` + 精细 `Diff` / `M3Simplify` + 严格 AST 精简约束 |
| `combinatorial_search` | 离散算法与组合搜索默认态 | `AdaptiveBoltzmann` 谱系动量 + `E1Explore` / `Diff` / `Crossover` |
| `heterogeneous_portfolio` | 多实例 VBS 差距 `>= 10%` 或高耗时异构度 | `ParetoFrequency` + 三路结构合并 + `brachis_synthesize(action="portfolio_dispatch")` |
| `bitwise_numeric_kernel` | 位运算与字级算术热循环占主导 | `AdaptiveBoltzmann` + `brachis_synthesize(action="eqsat_fuse")` + `M3Simplify` |
| `parametric_continuous` | 后期 TPE / GP-EGO 连续阈值寻优活跃 | `SigmoidMadWeighted` + `M2Parameter` / `TpeSample` |

当 `num_islands >= 3` 且开启 `role_specialized_islands = true` 时：
- **0 号岛（`champion_refinement`）**：围绕现任冠军执行微创 Diff、化简与常量精调。
- **中间探索岛 `1..N-2`（`orthogonal_exploration`）**：在 `CleanWithChampionHistory` 下提供首步跨谷保护（允许低至 `0.65 × floor` 入场并在第 `1..R` 步单调爬坡），防止全新算法族在冷启动期被过早淘汰。
- **末号融合岛 `N-1`（`synergistic_fusion`）**：接收跨岛迁移精英与互补专家，集中执行三路结构合并、交叉重组与多专家分发树合成。

### 三层正交门禁、Takahama-Sakai 软裕度与引擎托管 ABBA 配对评测
每次评测按三个正交层级独立判定，并统一产出 `GateReceipt` 与反事实块级归因 `TCI(h_k)`：
1. **有效测量层（`ValidMeasurement`）**：更新老虎机完成计数、相对父代增益（`parent_baseline`）与 `AdaptiveBoltzmann` 谱系动量，绝不把合法低分探索错误计入故障臂。未评估 `pending` seed 不再污染精确 SHA 新颖性去重或伪造硬拒绝，已评估 seed 直接锚定 `best_score`。
2. **踏脚石准入层（`SteppingStoneAdmit`）**：通过 Takahama-Sakai 动态软约束阈值 $\epsilon_t$（`brachis-core::eval::soft_gate`）保留孵化期分支中间体、MAP-Elites 行为网格精英与 `DnsPareto` 胜者，将非语法类字节码 / AST 膨胀 / `require_measured_gain` 违规降级为带符号软裕度，可通过 `brachis_diagnose(action="gate_margins")` 搭配固定白名单 `cel_predicate` 检查。
3. **冠军晋升层（`ChampionPromote`）**：严格限定 `EvalTier::Full`、通过相对现任冠军的 `guard_metrics` 防回退硬校验、空模型反作弊检查、可选作用域化 `robust_audit`（`run_robust_audit_scoped` 在真实重复验证上诚实报告 `checks_executed` 与 `checks_skipped`，绝不虚增检查项或自比 `score`），并执行**单一主统计晋升门禁**：ABBA 可选停机模式下采用任意时刻有效 `E-valuator` / 可预测 `aKelly` 序列检验（默认 `max_abba_pairs = 12` 即 6 组，叠加仅在 Tier-3 正向晋升时调用且不饿死的 `ELondMode::EpochFlatTop { epoch_horizon: 40 }` 在线 FDR 与 `InfoClockEProcess`），固定样本模式下在 `n >= 6`（如 `paired_abba_repeats = 3`）采用配对 Yuen 截尾 *t* 检验、`n < 6` 采用配对 *t* 检验且要求 Hodges-Lehmann 偏移 > 0（Wilcoxon 符号秩与 Criterion 风格 Tukey `1.5×`/`3×` IQR 离群点计数作为诊断输出）。将已归档的 `Fast`/`Smoke` 候选（或 `pending_confirm_ids` 中的候选）升级至 `Full` 时自动豁免精确 SHA 重复拦截（`brachis_evaluate` 也支持显式传 `is_artifact_retest = true`，且配置 `database.disable_novelty_gate = true` 可完整跳过精确 SHA 去重）。

当 `paired_interleaved_eval = true` 且 `paired_abba_repeats >= 1` 时，如果用户评测脚本未自行回传 `paired_baseline_samples`，Python 桥接层会自动把 `BRACHIS_BASELINE_DIR`（Docker 模式下只读挂载至 `/baseline`）中的现任冠军与候选程序按 `[B, C, C, B] × repeats` 交错调度并生成配对样本。

### 四大纯 Rust 原生合成引擎
四大合成引擎运行于 `brachis-core` 内部，并在 SQLite（`portfolio_specialists`、`counterexample_archive`、`verified_primitives`）中单事务原子落库与重启恢复：
- **专家组合与分发树合成（`brachis-core::portfolio`）**：按边际 VBS 增益、单调次模对数加速效用与精确 Shapley 归因筛选互补专家；支持 `AutoFolio` 成对悔值 LOOCV（`n >= 4`）与小样本 `4 <= n <= 9` 下的 `min_leaf_support = 2` 分裂；通过深度 `<= 2` 的残差加权 CART 定位高耗时瓶颈簇；以精确深度 `<= 3` 代价敏感 DP 与确定性分层交叉验证生成零依赖单文件内联 Python/Rust 分发器（`inlined_single_file_source`）。
- **双预言机对抗 CEGIS 与纯 Rust `oxiz` SMT（`brachis-core::cegis`）**：在随时超时约束下对拍基准与候选程序（原生兼容 `stdin` 与独立子进程 `makefun_dir` 协议），结合纯 Rust `oxiz 0.3.5`（`QF_BV`）位向量 SMT 校验与证伪回退（`smt_check.rs`），度量复杂度悔值与 PEP 669 回边计数，通过确定性 `ddmin` + 数值二分收缩最小反例并锁存至 `cegis_smoke_cases.jsonl` 与 SHA-256 去重档案库。
- **评测契约重构、`Sketch-IR` 与 MDL 原语库（`brachis-core::reformulate`）**：静态提炼评测脚本契约摘要（`EvaluatorInspector`），在规避死胡同与兄弟禁忌（sibling tabu）下排序 8 类算法重构形态，提供 **6 族 `Sketch-IR` 算法模板**（省略 `language` 时按运行入口扩展名自动推断），内置 **13 张全局微内核知识卡片**，并通过自顶向下 MDL 反合一与 AST 校验抽取跨精英可复用过程式原语。
- **多语言 CST `aegraph` 与有界等价饱和内核优化器（`brachis-core::eqsat`）**：基于 `ast-grep 0.51` + `tree-sitter-cuda` 解析 `Python`/`Rust`/`C`/`C++`/`CUDA`/`Go`，维护 Luminal `LoopStart`/`LoopEnd`/`FusionStart`/`FusionEnd` 标记与 `PreservedAnalysesCache`，运行 `egglog 3.0.0`（结合区间 + `Cvec` 抽象解释与 4,096 组自定义规则证伪）并将改写结果无损回写至 `optimized_source`（完整保真 Rust 块语法、解构 `for &(mk, _c)` 循环绑定、无符号 `trunc_rem` 与 Python 支配路径预初始化）。对编译目标（`NativeWord64`：Rust/C/C++/CUDA/Go），显式置 `llvm_o3_equivalent = true` 并将 LLVM `-O3` 等价标量代数（`x * 2` vs `x << 1`、无符号 `x % 4` vs `x & 3`）计为零净收益，仅在真实 LICM 循环外提、死代码消除或多复用 CSE 时报告正收益；对 `Python`，按 CPython 3.13 校准的 `CPythonBigInt` 将 `a & ~b` 化简为无 `~` 的 `((a | b) ^ b)` 并结合自动 `:=` 海象运算符 CSE 与实证 `verify_python` 差分+计时校验获得真实收益。

### 纯 Rust 超参数优化器与内置搜索配置
直接面向源码中的 `# EVOLVE-PARAM(name, low=..., high=..., type=int|float|cat, step=...)` 注解（使用 `low=`/`high=`，而非 `min=`/`max=`）执行参数寻优，零 Python 依赖：
- **`sobol`**（带持久游标的低差异准随机序列）、**`tpe`**（多变量 KDE 树结构 Parzen 估计器）、**`cmaes`**（协方差矩阵自适应进化策略）、**`nsga2`**（非支配排序多目标优化器）与 **`gp-ego`**（高斯过程贝叶斯优化，`brachis-cli` 默认启用）。

可通过 `--preset <NAME>` 或 `brachis.toml` 中的 `preset = "..."` 选择 4 大正交搜索模式（完全兼容全部 12 个历史预设别名）：

| 正交模式 | 存档与搜索拓扑 | 父代选择策略 | 典型适用场景 |
| --- | --- | --- | --- |
| `adaptive`（默认） | MAP-Elites + 方向 Pareto + 角色分化多岛 | `AdaptiveBoltzmann` / `SigmoidMadWeighted`（`AdaEvolve` UCB） | 通用算法进化，自动启用差距倍率 `eta` 路由、Takahama-Sakai 软门控、Hedged-EB/Yuen 配对门禁与延迟 Dream 回放 |
| `breakthrough` | 渐进拓宽 `MctsTree` + `AdaEvolveRing` | `NormUctLinearDecay` | 大幅算法差距（`eta > 1.35x`），强制两阶段 `PlanSearch` 思想树与山谷穿越孵化 |
| `micro_kernel` | Objective Pareto + 精英岛屿环 + `InfoClockEProcess` | `SigmoidMadWeighted` | 高编译税 / CPython 3.13 16 槽位字节码配额与 `ast-grep` + `egglog 3.0` 内核极限压榨 |
| `portfolio` | MAP-Elites + 方向 Pareto | `ParetoFrequency` + `ThompsonSampler` | 多实例异构专精算法组合与单文件内联分发器合成 |

## MCP 服务器与编程智能体

一键为 Antigravity、Claude Code、Codex 与 Cursor 安装内置 [`brachis-mcp`](./skills/brachis-mcp/SKILL.md) 技能：

```bash
brachis init-skills --target all --scope global
# 或仅安装到当前项目工作区：
brachis init-skills --target all --scope project
```

在 MCP 客户端中注册 `brachis`（`stdio` 模式确保 `stdout` 仅输出纯净 JSON-RPC 帧；HTTP `/mcp` 强制回环绑定并启用 Host/Origin DNS 重绑定校验）：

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

### 6 个规范领域工具（`tools/list` 约 `8.1 KB`，Schema 缩减 95.4%）

| 工具 | 支持动作（`action`） | 职责说明 |
| --- | --- | --- |
| **`brachis_workspace`** | `capabilities`、`init`、`status`、`list_runs`、`search_archive`、`snapshot`、`rollback`、`export_champion` | 运行初始化（自动从 `config_path` 推导 `workspace_dir`、原生支持 `[evaluator].command` 种子评测）、全量原子 BLAKE3 `FullRunSnapshot` 快照/回滚与在线 `Governor` 重载、存档检索、校验导出 |
| **`brachis_evolve`** | `ask_ticket`、`submit_ticket`、`submit_observations`、`freeze_proposal`、`commit_external`、`checkout_branch`、`dream_replay`、`consolidate_dream`、`promote_policy`、`supernet_op`、`record_insight`、`record_usage`、`release_ticket`、`handoff_brief` | 工单循环、两阶段 PlanSearch 观测提交、独立 Git 分支工作树、IPS/ESS 去偏离线 Dream-RSI 回放与延迟巩固、`SearchSpine`/`StrategySupernet` 调度、外部评测提交 |
| **`brachis_evaluate`** | `t1_contract`、`t2_racing`、`t3_full_bench`、`probe_env`、`precheck`、`profile_task`、`review_measurement` | 分层评测（`async_mode` / `poll_job`）、零预算 `precheck`、四阶段性能画像、可选作用域化 `robust_audit`（`checks_executed`/`checks_skipped`） |
| **`brachis_synthesize`** | `sketch_expand`、`eqsat_fuse`、`cegis_verify`、`portfolio_dispatch`、`extract_primitives`、`tpe_suggest` | `Sketch-IR` 6 族模板、`ast-grep` + `egglog 3.0` 无损 CST 回写（含 `llvm_o3_equivalent` 诚实校准）、双预言机 + `oxiz` `QF_BV` CEGIS、Hydra/AutoFolio 分发器、MDL 原语库、TPE 建议 |
| **`brachis_diagnose`** | `counterfactual_tci`、`gate_margins`、`lineage_diff`、`recovery_state`、`receipt`、`events_since`、`replay` | 只读深度诊断：实证单块反事实 `TCI(h_k)`（`empirical_score_delta`、`salvageable_hunks`）、动态软裕度 $\epsilon_t$ + `GateReceipt` + `cel_predicate`、谱系 Diff、账本校验重放 |
| **`brachis_exec`** | `language` 或 `action` 别名：`"python" \| "monty"`（Monty 沙盒）或 `"rhai"`（默认） | 受限代码模式：单轮编排多步领域调用（`workspace`、`evolve`、`evaluate`、`synthesize`、`diagnose`、`call`、`read_resource`、`log`），零文件系统与网络访问 |

- **1 个静态 + 16 个模板只读 `brachis://` 资源**：
  - 静态资源：`brachis://workspace/config`。
  - 核心与懒加载 Schema：`brachis://runs/{id}/status{?lines}`、`brachis://runs/{id}/supernet/dag{?lines}`、`brachis://runs/{id}/archives/{island}/pareto{?lines}`、`brachis://runs/{id}/ledger/receipts/{ticket_id}{?lines}`、`brachis://runs/{id}/events{?lines}`、`brachis://tools/schemas`、`brachis://tools/{tool}/{action}/schema`。
  - 产物切片（`?lines=start-end`）：`runs/{id}/summary{?lines}`、`runs/{id}/insights{?lines}`、`runs/{id}/programs/{cid}/{source,diff,profile,log,artifacts}{?lines}`、`docs/evaluator-contract`。
- **3 个内置提示词**：`/evolve_kernel`、`/diagnose_rejection`、`/audit_champion`。
- **无头零 API Key CLI 对等入口**：直接强类型领域子命令（`brachis workspace|evolve|evaluate|synthesize|diagnose|exec`）与通用调用入口（`brachis tools`、`brachis call`、`brachis resource`、`brachis step`）。
- **跨进程无损恢复、试跑与安全护栏**：全部工具均支持 `dry_run: true`（在预览幂等键前即完成必填参数校验），未知动作返回结构化 `valid_values` / `did_you_mean` 纠错提示；MCP 服务重启后从 SQLite 透明恢复任意历史 `run_id`，所有写入类工具均在原始 JSON 参数层拦截密钥与凭证字段。

## 配置说明

`Brachis` 采用强类型 `brachis.toml` 配置，CLI 与 MCP `brachis_workspace(action="init")` 均会自动发现并加载工作区 `brachis.toml`（可通过 `config_path` 或显式参数覆盖）。支持将 `[metrology]` 键（`rival_steady_ms`、`aspiration_target_ms`、`max_abba_pairs`、`enforce_bytecode_quotas`、`bytecode_warn_hot_locals`、`bytecode_require_bench_hot_locals`、`bytecode_hard_max_hot_locals`、`futility_alpha`、`futility_se_z`、`enable_online_fdr`、`enforce_change_manifest`、`max_compile_tax_bytes`）与 `guard_metrics` 扁平写在顶层并自动归一化到 `[metrology]` / `[evaluator]`。历史 YAML 配置或检查点目录可通过 `brachis migrate <INPUT> -o brachis.toml` 无缝迁移：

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
# MCP `brachis_workspace(action="init")` 默认将多文件工作区的 `max_code_length` 设为 262144 字节（256 KiB），
# 可在此处或工具参数中显式覆盖。
max_code_length = 262144
```

## CLI 命令参考

全部 **21 个子命令**均支持全局参数 `--log-level <LEVEL>`（环境变量 `BRACHIS_LOG`，默认 `info`，严格输出至 `stderr`）：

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
| `brachis mcp` | 启动 6 工具 MCP 适配服务（`stdio` 或 Streamable `http`） | `--transport <stdio\|http>`、`--state-dir`、`--bind`、`--with-ui`、`--stateless`、`--legacy-session-mode <true\|false>` |
| `brachis ui` | 启动嵌入式实时 Web 控制台 | `--dir`、`--bind`、`--poll-ms`、`--run-id` |
| `brachis init-skills` | 安装内置 `brachis-mcp` 技能并打印客户端配置片段 | `--target <all\|antigravity\|claude\|codex\|cursor>`、`--scope <global\|project>`、`--project-dir`、`--skills-dir` |
| `brachis workspace` / `evolve` / `evaluate` / `synthesize` / `diagnose` / `exec` | 6 大 `brachis-api` 领域的强类型直调子命令 | `--action`、`--run-id`、`--state-dir`、`--dry-run`、`--json`（`exec` 支持 `--language` / `--script`） |
| `brachis tools` / `call` / `resource` / `step` | 6 个领域命令与 `brachis://` 资源的零 API Key 无头对等入口 | 工具名 + `--args '{...}'` / `--args-file` / URI 与 `--json` |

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

运行完整 CI 验证门禁（代码格式化、`clippy -D warnings`、工作区与 `--features gp-ego` 全量测试、黄金向量覆盖校验、架构/安全/`≤ 2,000` 行/配置接入/零静默丢弃红线检查、CEM 属性回归测试、Git 卫生、统计校准自检以及实时 HTTP/SSE/stdio/skills 端到端冒烟）：

```bash
./scripts/ci_check.sh          # 标准验证门禁
./scripts/ci_check.sh --full   # 含二进制、MCP 与 Web UI 端到端冒烟的扩展门禁
```

## 许可证

本项目基于 [Apache-2.0 许可证](./Cargo.toml) 开源。
