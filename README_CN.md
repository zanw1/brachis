<div align="center">

# evolve-rs

**将现代进化式代码优化引擎、MCP 服务器与实时控制台统一为单个原生 Rust 二进制。**

[![Rust 2024](https://img.shields.io/badge/Rust-2024_(≥1.90)-0F766E?logo=rust&logoColor=white)](./Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-1E40AF)](./Cargo.toml)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-1F2937)](./crates/evolve-mcp)
[![Zero-Python Core](https://img.shields.io/badge/Core-Zero%20Python-B45309)](./crates/evolve-core)

[English](./README.md) | **简体中文**

</div>

---

`evolve-rs` 将 **OpenEvolve**、**ShinkaEvolve**、**GEPA**、**AdaEvolve**、**EvoX**、**SkyOpt**、**EoH**、**ReEvo**、**MCTS-AHD**、**Evolution Kernel**、**AlgoTune** 与 **Autoresearch** 的核心搜索、反思、评测与可观测性设计收束进同一个 Rust 工作区（release 产物 `evolve` 约 `25.1 MiB`）。

既可以用 CLI 驱动全自动 LLM 进化循环，也可以通过 `<400` token 的工作区优先（Workspace-First）MCP 接口让外部智能体原生编辑代码，还可以用纯 Rust 优化器扫描超参数，或在零 Node 构建的嵌入式 Web UI 中实时观察 MAP-Elites、Pareto 前沿与谱系树。

## 架构总览

工作区由 5 个职责清晰的 crate 组成，依赖边界与传输纪律由 CI 中的 `cargo test -p evolve-core --test arch_lints` 强制守卫。

```mermaid
flowchart LR
  CLI["evolve-cli (单一二进制)"] --> CORE["evolve-core (引擎、存档、门禁、SQLite)"]
  CLI --> LLM["evolve-llm (13 种后端 + 运行器)"]
  CLI --> MCP["evolve-mcp (rmcp 3.17, 21 个工具)"]
  CLI --> UI["evolve-ui (Axum + SSE, 只读 WAL)"]

  LLM --> CORE
  MCP --> CORE
  UI --> CORE

  AGENT["MCP 智能体 (Claude / Codex / Cursor / Antigravity)"] <-->|"stdio (仅 stderr 日志) 或 HTTP /mcp"| MCP
  BROWSER["浏览器控制台"] <-->|"11 个 /api/* + /events SSE (严格 CSP)"| UI
  CORE --> DB[("SQLite WAL + ledger.jsonl + blobs/ + Git worktree")]
```

- **硬边界约束**：`evolve-mcp` **禁止**依赖 `evolve-llm`；`evolve-ui` **禁止**依赖 `evolve-llm` 与 `evolve-mcp`。
- **零污染 stdio 传输**：`stdio` 模式下 `stdout` 仅输出 JSON-RPC 帧，所有日志严格写入 `stderr`。
- **只读实时观测**：`evolve-ui` 通过 `rust-embed` 内嵌 `assets/index.html`（无 Node/npm 构建步骤），基于只读 WAL SQLite 连接轮询 `PRAGMA data_version`。

## 核心特性

- **OpenEvolve 完整兼容与 LLM-as-Judge 融合**
  - 在存在 `combined_score` 时执行精确的 **`0.7 * accuracy + 0.3 * llm_average`** 级联评分融合（自动跳过失败评测，含单独的 `{"error": 0.0}`）；支持 `llm_feedback_weight`、`llm_score_bounds`、`llm_feedback_strip_comments`（剥离 `#` 注释与独立文档字符串，同时保持合法 Python 缩进）以及带权重的 `evaluator_models`。
  - 支持加权多模型集成、`primary_model` / `secondary_model` YAML 映射、全局或分维度 `feature_bins`（整数或 `{dim: N}` 映射）、`diff_based_evolution`、`target_score` 与平台期早停（`early_stopping_patience`、`convergence_threshold`、`early_stopping_metric`）、`evaluator_args` 签名过滤、`evolve migrate`（YAML 配置与 OpenEvolve 检查点目录迁移），以及 `<output_dir>/best/best_program.<ext>` 导出。
- **多范式搜索与进化算法**
  - MAP-Elites 网格存档 + 岛屿环与 Shinka 精英迁移、精确 `i128` Epsilon-Lexicase 选择、GEPA Pareto 前沿与零 LLM 三路模块合并（`merge_three_way_modules`）。
  - 自适应调度与老虎机：Shinka `AsymmetricUcb` / `ThompsonSampler`、`DecayedMagnitudeUcb`、`AdaEvolveController` 动态裂变岛屿，以及带零 IO `RhaiPolicySandbox` 热切换的 `EvoX` 滑窗停滞监控。
  - 启发式树与对比反思：EoH（`E1Explore`）、ReEvo 对比反思，以及支持增量 Max-Backup、虚拟访问、渐进拓宽与 `ThoughtAlign` 的 `MctsTree`。
- **纯 Rust 超参数调优**
  - 针对代码中的 `# EVOLVE-PARAM(...)` 标记提供 `Sobol`、`MultivariateTpe`、`CmaEs`、`Nsga2` 多目标优化，以及可选的 `--features gp-ego`（`egobox-ego` 高斯过程贝叶斯优化）。
- **诊断优先范式调度与多文件暂存（v0.2）**
  - `ParadigmScheduler` 编排 5 种 `SearchMode`（`diagnose`、`architectural_pivot`、`structural_refactor`、`merge_specialists`、`local_tune`），支持双停滞检测 + 固定节奏 Fork-and-Flush、持久化死胡同范式账本（`evolve_record_insight`）与 `is_literal_only_diff` 结构性门禁。
  - 四阶段编译税分解（`evolve bench --decompose` 与 `evolve_probe(mode="decompose")`）量化 `null_entry_ms`、`imports_only_ms`、`compile_load_ms`、`full_solve_ms` 及 Amdahl 占比。
  - 原生多文件暂存自动注入 `EVOLVE_CANDIDATE_DIR`、`EVOLVE_CANDIDATE_FILES` 与 `EVOLVE_WORKSPACE_DIR`；`max_code_length` 可配置至无上限（`0`，MCP 默认 `256 KiB` / `262144` 字节）。
  - 闭环超参数调优支持在进入 `local_tune` 后将 `evolve_tpe_suggest` 试验通过 `tpe_trial_id` 回传至 `evolve_evaluate`。
- **微秒级基准测试与统计门禁**
  - 基于进程组隔离的 `wait4` 净 CPU 计时（`setpgid`/`killpg` 彻底回收子孙进程）、空入口（null-entry）校准扣除、精确 Oracle 校验、Welch t 检验、Mann-Whitney U（无并列且 `n1 + n2 <= 16` 时走精确 DP）、任意时刻有效的 Robbins `InfoClockEProcess`、`NullModelAblationGate`、`YardstickRegistry` 代理保真度校验，以及 `SandboxMode::TrustedHost`（适配 Docker 评测脚手架）、Seatbelt `allow_unix_sockets`、Linux rlimit 与加固原生 `DockerEvaluator`（`--read-only`、`--cap-drop=ALL`、`--pids-limit`、容器侧 `RUSAGE_CHILDREN` 与 `docker rm -f` 清理）。
- **崩溃安全的取证账本**
  - SQLite WAL 状态库 + 仅追加 SHA-256 哈希链 `ledger.jsonl` + 内容寻址 `blobs/`（自动外置 `>64 KiB` 载荷）+ `GitWorktreeStore` 严格棘轮晋升 + `ScopePolicy` 路径穿越防护。

## 60 秒快速上手

```bash
# 1. 编译 release 二进制（Rust >= 1.90，edition 2024）
cargo build --release
# 可选：启用高斯过程贝叶斯调优（egobox-ego）
# cargo build --release --features gp-ego

# 2. 初始化项目脚手架
./target/release/evolve init my-exp --preset hybrid --name demo

# 3. 启动自动进化（支持 evolve.toml 或 OpenEvolve YAML）
./target/release/evolve run -c config.yaml --iterations 40 --with-ui
# OpenEvolve 风格位置参数调用：
# ./target/release/evolve run initial_program.py evaluator.py -c config.yaml

# 4. 执行带空入口校准与 A/B 统计检验的净 CPU 基准测试
./target/release/evolve bench --entry ./candidate.py --compare ./baseline.py \
  --warmup 1 --repeats 5 --null-repeats 3 --alpha 0.05

# 5. 扫描可调 EVOLVE-PARAM(...) 常量
./target/release/evolve tune ./candidate.py \
  --eval-cmd 'python3 eval.py "$EVOLVE_CANDIDATE_PATH"' --algo tpe --trials 30 --write-best best.py

# 6. 打开基于持久化 WAL SQLite 的嵌入式实时控制台
./target/release/evolve ui --dir .evolve --bind 127.0.0.1:8787
```

## OpenEvolve `use_llm_feedback` YAML 示例

`evolve-rs` 可直接读取 OpenEvolve YAML 配置（也可通过 `evolve migrate config.yaml -o evolve.toml` 转换为 TOML）：

```yaml
max_iterations: 50
target_score: 0.98
early_stopping_patience: 10
convergence_threshold: 0.001
early_stopping_metric: combined_score

llm:
  api_base: "https://api.openai.com/v1"
  api_key: "$OPENAI_API_KEY"
  primary_model: "gpt-4.1-mini"
  primary_model_weight: 0.8
  secondary_model: "gpt-4.1"
  secondary_model_weight: 0.2
  evaluator_models:
    - name: "gpt-4.1-mini"
      weight: 1.0

database:
  num_islands: 5
  feature_dimensions: ["complexity", "diversity"]
  feature_bins:
    complexity: 10
    diversity: 8

evaluator:
  cascade_evaluation: true
  cascade_thresholds: [0.5, 0.75, 0.9]
  parallel_evaluations: 4
  use_llm_feedback: true
  llm_feedback_weight: 0.1
  llm_score_bounds: [0.0, 1.0]
  llm_feedback_strip_comments: true
  evaluator_args:
    split: "validation"

prompt:
  diff_based_evolution: true
```

## CLI 命令参考

所有 11 个子命令均支持全局参数 `--log-level <LEVEL>`（环境变量 `EVOLVE_LOG`，默认 `info`，严格输出至 `stderr`）：

| 命令 | 用途 | 关键参数 |
| --- | --- | --- |
| `evolve init [OUTPUT_DIR]` | 生成 `evolve.toml` 与起步文件 | `--preset`、`--name`、`--force` |
| `evolve run [INITIAL_PROGRAM] [EVALUATOR_FILE]` | 执行自动进化优化任务 | `-c/--config`、`-o/--output`、`-t/--target-score`、`--primary-model`、`--secondary-model`、`--evaluator-args`、`--preset`、`--iterations`、`--concurrency`、`--resume`、`--run-id`、`--with-ui`、`--ui-bind`、`--provider`、`--model`、`--api-base`、`--max-budget-usd`、`--max-total-tokens`、`--state-dir`、`--sandbox <local\|docker>`、`--docker-image`、`--dry-run` |
| `evolve tune <TARGET>` | 扫描 `EVOLVE-PARAM(...)` 可调常量 | `--eval-cmd`、`--algo <sobol\|tpe\|cmaes\|nsga2\|gp-ego>`、`--trials`、`--startup-trials`、`--objectives`、`--seed`、`--write-best`、`--json` |
| `evolve bench --entry <PATH>` | `wait4` 净 CPU 计时、四阶段分解、Oracle 与 A/B 统计 | `--compare`、`--decompose`、`--input`、`--interpreter`、`--warmup`、`--repeats`、`--null-repeats`、`--timeout-secs`、`--oracle`、`--alpha`、`--sandbox <local\|docker>`、`--docker-image`、`--json` |
| `evolve status` | 查看运行进度、存档精英与预算消耗 | `--state-dir`、`--run-id`、`--json` |
| `evolve inspect` | 查看候选代码、diff、洞察或账本切片 | `--state-dir`、`--run-id`、`--candidate`、`--insights`、`--code`、`--diff`、`--events <N>`、`--json` |
| `evolve migrate <INPUT>` | 迁移 OpenEvolve YAML/TOML 配置或检查点目录（`metadata.json` + `programs/`） | `-o/--output` |
| `evolve replay <PATH>` | 重放并校验 SHA-256 哈希链账本 | `--until-seq`、`--verify`、`--json` |
| `evolve mcp` | 启动 `evolve-mcp`（`stdio` 或 Streamable `http`） | `--transport <stdio\|http>`、`--state-dir`、`--bind`、`--with-ui`、`--stateless`、`--legacy-session-mode <true\|false>` |
| `evolve ui` | 启动嵌入式实时 Web UI 控制台 | `--dir`、`--bind`、`--poll-ms`、`--run-id` |
| `evolve init-skills` | 安装内置 `evolve-mcp` 技能并打印客户端配置 | `--target <all\|antigravity\|claude\|codex\|cursor>`、`--scope <global\|project>`、`--project-dir`、`--skills-dir` |

## 12 个内置预设

| 预设 | 存档 / 迁移拓扑 | 父代选择策略 | 老虎机 / 控制机制 |
| --- | --- | --- | --- |
| `hybrid`（默认） | MAP-Elites + Pareto | `SigmoidMadWeighted` | `AsymmetricUcb`、空模型消融门禁、滑窗监控、AdaEvolve、Yardstick |
| `openevolve` | MAP-Elites + 岛屿 | 默认比例 | 标准 OpenEvolve 流程 |
| `shinka` | MAP-Elites + `ShinkaElitist` | `SigmoidMadWeighted` | `AsymmetricUcb` |
| `gepa` | Pareto 前沿 | `ParetoFrequency` | `ThompsonSampler`、反思算子、零 LLM 三路合并 |
| `ada_evolve` | MAP-Elites + `AdaEvolveRing` | `AdaLocal` | `DecayedMagnitudeUcb`、动态岛屿生成 |
| `evo_x` | MAP-Elites + Objective Pareto + 环 | `PowerLaw` | `AsymmetricUcb`、滑窗监控、Rhai 策略热切换 |
| `sky_opt` | MAP-Elites + Objective Pareto + 精英 | `PowerLaw` | `AsymmetricUcb`、空模型消融门禁、Yardstick、`InfoClockEProcess` |
| `eoh` | 标准存档 | `RankInverse` | `E1Explore` 多样性优先启发式搜索 |
| `re_evo` | 标准存档 | `PairwiseContrast` | `ReEvoShort` 对比反思 |
| `mcts_ahd` | `MctsTree` 竞技场 | `NormUctLinearDecay` | `MctsExpand` + 渐进拓宽 + `ThoughtAlign` |
| `autoresearch` | 轻量棘轮 | `ThreeWayRatio` (0.1 / 0.85) | 关闭本地新颖性门禁以加速线性实验 |
| `evolution_kernel` | MAP-Elites + `ShinkaElitist` | `ThreeWayRatio` (0.1 / 0.8) | `AsymmetricUcb`、严格空作用域、空模型消融门禁 |

## 13 种 LLM 后端

所有 `ProviderKind` 后端均在调用前执行原子级 `BudgetGuard` 预算封顶（`--max-budget-usd`、`--max-total-tokens`），并可通过加权 `EnsembleProvider` 任意组合。

| 后端（`ProviderKind`） | 传输 / 默认端点 | 说明 |
| --- | --- | --- |
| `openai` | `https://api.openai.com/v1` | Chat Completions + Embeddings + 429 重试 |
| `openai_responses` | `https://api.openai.com/v1` | OpenAI Responses API |
| `anthropic` | `https://api.anthropic.com` | Prompt 缓存 + 扩展思考 |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini OpenAI 兼容接口 |
| `openrouter` | `https://openrouter.ai/api/v1` | 多供应商统一路由 |
| `deepseek` | `https://api.deepseek.com/v1` | DeepSeek API |
| `ollama` | `http://localhost:11434/v1` | 本地 Ollama 服务 |
| `mlx` | `http://127.0.0.1:8080/v1` | 本地 MLX-LM 服务 |
| `claude_code` | 无头 CLI 子进程 | NDJSON 流式解析 + 进程组超时强杀 |
| `codex_exec` | 无头 `codex exec --json` | 沙箱化 CLI 执行 |
| `codex_app_server` | Codex JSON-RPC 2.0 `app-server` | 自动拒绝审批请求 |
| `copilot_cli` | GitHub Copilot CLI | 单次调用 AI 额度硬停机 |
| `manual` | 本地文件队列（`extra.queue_dir`） | 人工或外部智能体协作队列 |

其他任意 OpenAI 兼容服务（如 vLLM、Groq、LiteLLM）均可通过 `openai` 配合自定义 `--api-base` 接入。

## MCP 服务器与跨客户端技能配置

一键安装内置 [`evolve-mcp`](./skills/evolve-mcp/SKILL.md) 技能至 Antigravity、Claude Code、Codex 与 Cursor：

```bash
evolve init-skills --target all --scope global
# 或仅安装到当前项目（.claude/skills 与 .agents/skills）：
evolve init-skills --target all --scope project
```

MCP 客户端 JSON 配置（`stdio` 模式下 `stdout` 仅输出 JSON-RPC；HTTP 模式在 `/mcp` 上启用 Host/Origin DNS 重绑定防护）：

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

- **8 个核心工作区优先工具**：`evolve_run_init`（支持 `evaluator_path` 并在省略 `seed_metrics` 时自动评测种子，可配 `max_code_length`，默认 `262144`、`0` 为不限）、`evolve_next_task`（返回 `search_mode`、`specialist_pairs` 与热点）、`evolve_evaluate`（多文件 `candidate_paths`、闭环 `tpe_trial_id`）、`evolve_eval_poll`、`evolve_tpe_suggest`、`evolve_status`、`evolve_search_archive`、`evolve_handoff_brief`。
- **2 个搜索智能工具**：`evolve_probe`（`decompose` / `record_only` 四阶段耗时与范式探测）、`evolve_record_insight`（沉淀被证伪假设与死胡同范式）。
- **11 个 OpenEvolve 兼容工具**：`evolve_init`、`evolve_propose`、`evolve_commit`、`evolve_apply_diff`、`evolve_migrate`、`evolve_checkpoint`、`evolve_resume`、`evolve_best`、`evolve_inspect_program`、`evolve_list_sessions`、`evolve_close`。
- **7 个 `evolve://` 资源模板**：`summary`、`programs/{id}/source{?lines}`、`programs/{id}/diff`、`programs/{id}/profile`、`programs/{id}/log`、`programs/{id}/artifacts` 以及 `evolve://docs/evaluator-contract`（支持 1-indexed 闭区间 `?lines=start-end` 切片，将单次响应控制在 `<400` token）。
- **3 个内置提示词**：`evolve_loop`、`evolve_postmortem`、`evolve_flush_restart`。
- **安全护栏**：所有写入类工具都会在原始 JSON 参数层面拦截密钥/凭证字段；`--transport http` 默认仅绑定回环地址并强制校验来源。

## 嵌入式实时 Web UI

运行 `evolve ui --dir .evolve`（或在 `evolve run` / `evolve mcp --transport http` 中加上 `--with-ui` 复用同一端口）。前端资产直接内嵌进二进制，启用严格 CSP（`default-src 'self'`、`X-Frame-Options: DENY`、`nosniff`、`no-referrer`、`no-store`），提供实时 **EN / 中文** 双语切换（`localStorage`: `evolve_ui_lang`）、**Search Mode** 徽章、**Amdahl 耗时与编译税分解**面板（`overview`）与**死胡同范式账本**表格（`bandit`），覆盖 6 个视图页签（`overview`、`map-elites`、`pareto`、`lineage`、`islands`、`bandit`），底层接口如下：

- `GET /api/health` · `GET /api/runs` · `GET /api/runs/{id}/snapshot`
- `GET /api/runs/{id}/programs/{pid}` · `GET /api/runs/{id}/diff/{pid}`
- `GET /api/runs/{id}/map-elites?island=` · `GET /api/runs/{id}/pareto?frontier_type=`
- `GET /api/runs/{id}/tree` · `GET /api/runs/{id}/bandit` · `GET /api/runs/{id}/migrations` · `GET /api/runs/{id}/insights`
- `GET /events`（实时 SSE 事件流）

## Release 基准测试结果

基于 `--release` 模式对照基线提交 `9bcb821` 实测，core-8 批处理总耗时从 **`66,132.28 ms` 降至 `1,252.21 ms`（提速 `52.81×`）**，**8/8 校验和完全一致**：

| 基准项 | 工作负载 | 基线中位数 (µs) | 优化后中位数 (µs) | 加速比 | 校验和一致 |
| --- | --- | ---: | ---: | ---: | :---: |
| `novelty_check_500` | `LocalNoveltyChecker::check`（500 × 200 行 Python，200 次查询） | 58,971,653.00 | 90,042.21 | **654.93×** | `193.66`（10/10 新颖） |
| `pareto_admit_and_freq_500` | 500 次准入 × 64 桶 + `frequencies()` | 12,931.42 | 877.83 | **14.73×** | `3472.23` |
| `map_elites_admit_rebin_5000` | 5,000 次准入（pop=1000）+ `rebin_all` + 500 次 `top_k` | 226,812.29 | 9,768.58 | **23.22×** | `6975.0` |
| `tpe_ask_tell_300` | `MultivariateTpe` ask+tell，300 轮 × 12 混合参数 | 49,977.46 | 18,012.75 | **2.77×** | `12.4` |
| `sqlite_commit_batch_500` | 500 次 `commit_bundle` + 500 次 `search_candidates` | 297,681.33 | 99,220.08 | **3.00×** | `2960.0` |
| `code_ops_1000` | diff + block 守卫 + 参数替换 × 1,000（300 行文件） | 37,351.38 | 6,673.02 | **5.60×** | `73030.6` |
| `parent_select_1000` | 3 种策略 × 1,000 次选择（500 个程序） | 44,602.71 | 6,077.29 | **7.34×** | `135000.0` |
| `bandit_and_mcts_10000` | `AsymmetricUcb` + `MctsTree` × 10,000 步 | 141,863.71 | 21,486.67 | **6.60×** | `53.65` |

> **实测说明（如实披露局限）**
> - 在 `map_elites_admit_rebin_5000` 中，`admit` 提速 `19.55×`、`top_k_500` 提速 `423.46×`，但 `rebin_all` 子项略有回退（`307.50 µs` → `665.04 µs`，`0.46×`）。
> - 额外 LSH 基准项 `novelty_index_check_500`（`NoveltyIndex::check`，`verify_near=true`）批处理耗时 `106,966.96 µs`（较基线 `551.31×`），单次查询中位数更低（`287.33 µs` vs `368.65 µs`），但尾延迟更高（`p95 1,778.16 µs` vs `805.37 µs`）且 `novel_count` 为 `0`（基线为 `10`，校验和 `194.55` vs `193.66`），原因在于其会对接近阈值（`combined > threshold - 0.08`）的候选重算精确 shingle Jaccard，而 `LocalNoveltyChecker::check` 仅使用 MinHash 估计。
> - `tpe_ask_tell_300`（`2.77×`）与 `sqlite_commit_batch_500`（`3.00×`：写入 `2.15×`、检索 `5.38×`）反映的是算法计算与 SQLite WAL 事务的真实开销边界。

## 构建、CI 与许可证

```bash
# 完整验证门禁：工作区编译、clippy -D warnings、全量测试、gp-ego 特性、
# golden 向量覆盖率、架构边界 lint 以及跟踪文件卫生检查
./scripts/ci_check.sh
```

本项目基于 **Apache-2.0** 许可证开源。
