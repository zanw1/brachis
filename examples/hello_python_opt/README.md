# Hello Python Optimization (`hello_python_opt`)

A zero-dependency starter project demonstrating end-to-end algorithmic discovery with `Brachis`.

- **Baseline (`solution.py`)**: Naive `O(Q * N)` nested loop answering exact range-sum queries (`sum(values[l:r])`).
- **Optimal target**: `O(N + Q)` prefix-sum precomputation (`~50x–80x` faster, `100%` exact parity).
- **Evaluator (`evaluator.py`)**: Checks edge cases + 6 deterministic benchmark instances, replays `BRACHIS_CEGIS_CASES_FILE` if present, and emits `per_instance_cost_ms` + `instance_features`.

## Run Locally

```bash
# 1. Verify the baseline evaluator standalone
python3 examples/hello_python_opt/evaluator.py examples/hello_python_opt/solution.py

# 2. Drive headless zero-API-key workflow with `brachis call` / `brachis step`
cd examples/hello_python_opt
brachis call brachis_workspace --args '{"action":"init","workspace_dir":".","initial_program_path":"solution.py","evaluator_path":"evaluator.py","preset":"adaptive"}'
brachis step --run-id <run_id>

# 3. Or run autonomous optimization with an LLM backend
brachis run -c brachis.toml --iterations 20
```
