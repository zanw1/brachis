//! Naive Rust bitmask-reduction kernel for Brachis `hello_rust_kernel`.
//!
//! Demonstrates `aegraph` LICM hoisting, GVN, and `eqsat` unsigned/bitwise strength reduction.

use std::io::{self, Read};

/// Reduces `masks` with intentional loop-invariant and bitwise algebraic opportunities.
pub fn solve_kernel(masks: &[u64], stride: u64) -> u64 {
    let mut acc: u64 = 0;
    for &x in masks {
        let low_mask = (1u64 << 5) - 1;
        let scaled = x * 2;
        let cleaned = x & !stride;
        let folded = (scaled & low_mask) ^ (cleaned % 4);
        acc = acc.wrapping_add(folded);
    }
    acc
}

fn main() {
    let mut buf = String::new();
    if io::stdin().read_to_string(&mut buf).is_err() {
        return;
    }
    let nums: Vec<u64> = buf
        .split_whitespace()
        .filter_map(|t| t.parse::<u64>().ok())
        .collect();
    if nums.len() < 2 {
        println!("0");
        return;
    }
    let stride = nums[0];
    let masks = &nums[1..];
    println!("{}", solve_kernel(masks, stride));
}
