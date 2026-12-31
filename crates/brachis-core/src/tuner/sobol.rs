//! Pure-Rust digitally scrambled Sobol sequence generator (Joe & Kuo 2008, dims 2..=32).

use crate::error::{BrachisError, Result};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const BITS: usize = 32;
const JOE_KUO_DIRS: &[(u32, u32, &[u32])] = &[
    (1, 0, &[1]),
    (2, 1, &[1, 3]),
    (3, 1, &[1, 3, 1]),
    (3, 2, &[1, 1, 1]),
    (4, 1, &[1, 1, 3, 3]),
    (4, 4, &[1, 3, 5, 13]),
    (5, 2, &[1, 1, 5, 5, 17]),
    (5, 4, &[1, 1, 5, 5, 5]),
    (5, 7, &[1, 1, 7, 11, 19]),
    (5, 11, &[1, 1, 5, 1, 1]),
    (5, 13, &[1, 1, 1, 3, 11]),
    (5, 14, &[1, 3, 5, 5, 31]),
    (6, 1, &[1, 3, 3, 9, 7, 49]),
    (6, 13, &[1, 1, 1, 15, 21, 21]),
    (6, 16, &[1, 3, 1, 13, 27, 49]),
    (6, 19, &[1, 1, 1, 15, 7, 5]),
    (6, 22, &[1, 3, 1, 15, 13, 25]),
    (6, 25, &[1, 1, 5, 5, 19, 61]),
    (7, 1, &[1, 3, 7, 11, 23, 15, 103]),
    (7, 4, &[1, 3, 7, 13, 13, 15, 69]),
    (7, 7, &[1, 1, 3, 13, 7, 35, 63]),
    (7, 8, &[1, 3, 5, 9, 1, 25, 53]),
    (7, 14, &[1, 3, 1, 13, 9, 35, 107]),
    (7, 19, &[1, 3, 1, 5, 27, 61, 31]),
    (7, 21, &[1, 1, 5, 11, 19, 41, 61]),
    (7, 28, &[1, 3, 5, 3, 3, 13, 69]),
    (7, 31, &[1, 1, 7, 13, 1, 19, 1]),
    (7, 32, &[1, 3, 7, 5, 13, 19, 59]),
    (7, 37, &[1, 1, 3, 9, 25, 29, 41]),
    (7, 41, &[1, 3, 5, 13, 23, 1, 55]),
    (7, 42, &[1, 3, 7, 3, 13, 59, 17]),
];

/// Digitally shifted Sobol low-discrepancy sequence generator over `[0, 1)^dim`.
#[derive(Debug, Clone)]
pub struct Sobol {
    dim: usize,
    index: u64,
    directions: Vec<[u32; BITS]>,
    state: Vec<u32>,
    shifts: Vec<u32>,
}

impl Sobol {
    /// Returns the Sobol sequence dimensionality.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the current 0-based sequence cursor index.
    #[must_use]
    pub const fn index(&self) -> u64 {
        self.index
    }
    /// Initializes a scrambled Sobol generator of dimension `dim` from `seed`.
    pub fn new(dim: usize, seed: u64) -> Result<Self> {
        if dim == 0 {
            return Err(BrachisError::Validation(
                "Sobol dimension must be >= 1".into(),
            ));
        }
        let mut directions = Vec::with_capacity(dim);
        let mut d0 = [0u32; BITS];
        for (i, slot) in d0.iter_mut().enumerate() {
            *slot = 1u32 << (BITS - 1 - i);
        }
        directions.push(d0);
        for d in 1..dim {
            let (s, a, init_m) = JOE_KUO_DIRS[(d - 1) % JOE_KUO_DIRS.len()];
            directions.push(build_direction_numbers(s as usize, a, init_m));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Ok(Self {
            dim,
            index: 0,
            directions,
            state: vec![0u32; dim],
            shifts: (0..dim).map(|_| rng.random::<u32>()).collect(),
        })
    }

    /// Draws the next quasi-random point in `[0, 1)^dim` using Gray-code stepping.
    pub fn next_point(&mut self) -> Vec<f64> {
        let scale = 1.0 / (u32::MAX as f64 + 1.0);
        let out = self
            .state
            .iter()
            .zip(&self.shifts)
            .map(|(&s, &sh)| (s ^ sh) as f64 * scale)
            .collect();
        let c = self.index.trailing_ones() as usize;
        if c < BITS {
            for (d, st) in self.state.iter_mut().enumerate() {
                *st ^= self.directions[d][c];
            }
        }
        self.index = self.index.saturating_add(1);
        out
    }

    /// Generates `n` Sobol points in `[0, 1)^dim`.
    pub fn sample_batch(&mut self, n: usize) -> Vec<Vec<f64>> {
        (0..n).map(|_| self.next_point()).collect()
    }

    /// Advances the Sobol sequence by `steps` points without allocating outputs.
    pub fn advance(&mut self, steps: usize) {
        for _ in 0..steps {
            let c = self.index.trailing_ones() as usize;
            if c < BITS {
                for (d, st) in self.state.iter_mut().enumerate() {
                    *st ^= self.directions[d][c];
                }
            }
            self.index = self.index.saturating_add(1);
        }
    }
}

fn build_direction_numbers(s: usize, a: u32, init_m: &[u32]) -> [u32; BITS] {
    let mut v = [0u32; BITS];
    for i in 0..s.min(BITS) {
        v[i] = init_m[i] << (BITS - 1 - i);
    }
    for i in s..BITS {
        let mut val = v[i - s] ^ (v[i - s] >> s);
        for k in 1..s {
            if ((a >> (s - 1 - k)) & 1) == 1 {
                val ^= v[i - k];
            }
        }
        v[i] = val;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_bounded_low_discrepancy_points() {
        let mut s = Sobol::new(4, 123).unwrap();
        let pts = s.sample_batch(64);
        assert_eq!(pts.len(), 64);
        assert!(
            pts.iter()
                .all(|p| p.len() == 4 && p.iter().all(|&x| (0.0..1.0).contains(&x)))
        );
        for d in 0..4 {
            let mean: f64 = pts.iter().map(|p| p[d]).sum::<f64>() / pts.len() as f64;
            assert!((mean - 0.5).abs() < 0.08, "dim {d} mean={mean}");
        }
    }
}
