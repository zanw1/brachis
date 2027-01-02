//! Proves `monty_alloc::LimitedAllocator` + `set_hard_limit` integration works live.

use std::collections::BTreeMap;

use brachis_sandbox::{
    CodeModeConfig, CodeModeHost, MontyLimitedAllocator, arm_hard_memory_limit, run_code_mode,
};
use serde_json::{Value, json};

#[global_allocator]
static ALLOC: MontyLimitedAllocator = MontyLimitedAllocator;

struct EmptyHost;

impl CodeModeHost for EmptyHost {
    fn allows_function(&self, _name: &str) -> bool {
        false
    }

    fn call_function(
        &mut self,
        name: &str,
        _args: &[Value],
        _kwargs: &BTreeMap<String, Value>,
    ) -> Result<Value, String> {
        Err(format!("disallowed call `{name}`"))
    }
}

#[test]
fn limited_allocator_arms_hard_limit_and_runs_code_mode() {
    arm_hard_memory_limit(Some(64 * 1024 * 1024)).expect("LimitedAllocator installed");
    let mut host = EmptyHost;
    let out = run_code_mode(
        "sum(i * i for i in range(10))",
        &BTreeMap::new(),
        &CodeModeConfig::default(),
        &mut host,
    )
    .expect("execute under LimitedAllocator");
    assert_eq!(out.value, json!(285));
}
