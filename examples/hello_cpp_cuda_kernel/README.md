# Hello C++ / CUDA Kernel (`hello_cpp_cuda_kernel`)

Starter project demonstrating multi-language `aegraph` + `egglog` lifting on C++ (`kernel.cpp`) and CUDA (`kernel.cu`).

- **`kernel.cu`**: `__global__ void bitmask_reduce_kernel(...)` & `__device__ uint64_t mix_bitmask(...)` with nested loops (`loop_depth = 2`) and unsigned types (`uint32_t`, `uint64_t`) enabling automatic guarded domain-fact inference (`IsNonNeg`, bitmask widths).
- **`kernel.cpp`**: Matching CPU C++ reference kernel compiled & oracle-verified by `evaluator.py`.
- **Compiled-target cost honesty**: For `cpp`/`cuda` (`NativeWord64`), `eqsat_fuse` sets `llvm_o3_equivalent = true` and reports zero net runtime savings on scalar algebraic identities LLVM `-O3` already canonicalizes (e.g., `x * 2` vs `x << 1`, unsigned `x % 4` vs `x & 3`), attributing positive savings only to genuine LICM loop hoisting, dead-code elimination, or multi-use CSE.

## Quickstart

```bash
# Evaluate the portable C++ kernel on host CPU
python3 examples/hello_cpp_cuda_kernel/evaluator.py examples/hello_cpp_cuda_kernel/kernel.cpp

# Lift and optimize the CUDA or C++ kernel via `brachis_synthesize(action="eqsat_fuse")`
cd examples/hello_cpp_cuda_kernel
brachis call brachis_workspace --args '{"action":"init","workspace_dir":".","initial_program_path":"kernel.cpp","evaluator_path":"evaluator.py","language":"cpp","preset":"micro_kernel"}'
brachis call brachis_synthesize --args '{"action":"eqsat_fuse","run_id":"<run_id>","source_path":"kernel.cu","function_name":"bitmask_reduce_kernel","language":"cuda","target":"native_word64"}'
brachis call brachis_synthesize --args '{"action":"eqsat_fuse","run_id":"<run_id>","source_path":"kernel.cpp","function_name":"bitmask_reduce_cpu","language":"cpp","target":"native_word64"}'
```
