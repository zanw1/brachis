# Hello Rust Kernel (`hello_rust_kernel`)

Starter project showcasing Rust micro-kernel evolution and `aegraph` + `egglog` optimization.

- **Kernel (`kernel.rs`)**: `solve_kernel(masks: &[u64], stride: u64) -> u64` with loop-invariant bitmasks, unsigned modulo/multiplication, and bitwise identities.
- **Evaluator (`evaluator.py`)**: Compiles via `rustc -O`, verifies exact 64-bit oracle parity, and reports per-instance latency.
- **Compiled-target cost honesty**: On `rust` (`NativeWord64`), `eqsat_fuse` sets `llvm_o3_equivalent = true` and treats LLVM `-O3`-canonical scalar algebra (`x * 2` vs `x << 1`, unsigned `x % 4` vs `x & 3`) as zero net runtime savings, reporting positive savings only when real LICM hoisting, dead-code removal, or multi-use CSE occurs.

## Quickstart

```bash
python3 examples/hello_rust_kernel/evaluator.py examples/hello_rust_kernel/kernel.rs

cd examples/hello_rust_kernel
brachis call brachis_workspace --args '{"action":"init","workspace_dir":".","initial_program_path":"kernel.rs","evaluator_path":"evaluator.py","language":"rust","preset":"micro_kernel"}'
brachis call brachis_synthesize --args '{"action":"eqsat_fuse","run_id":"<run_id>","source_path":"kernel.rs","function_name":"solve_kernel","target":"native_word64"}'
```
