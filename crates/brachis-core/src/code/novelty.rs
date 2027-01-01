//! Zero-network local novelty checking with LSH-indexed `NoveltyIndex`, cached MinHash
//! signatures, normalized edit similarity, and operator-conditioned policies.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::Mutex;

use sha2::{Digest, Sha256};
use similar::TextDiff;

use crate::model::{CandidateId, VariationOpKind};

/// Builds a canonical multi-file text snapshot combining `candidate_files` (sorted by path)
/// with `code` fallback so auxiliary-file edits are always visible to novelty checks.
#[must_use]
pub fn canonical_candidate_text(
    code: &str,
    candidate_files: &BTreeMap<String, String>,
    entrypoint_path: Option<&str>,
) -> String {
    if candidate_files.is_empty() {
        return code.to_owned();
    }
    if candidate_files.len() == 1
        && let Some((path, content)) = candidate_files.iter().next()
        && (code.is_empty() || content == code || entrypoint_path.is_some_and(|ep| ep == path))
    {
        return content.clone();
    }
    let mut out = String::new();
    let mut has_entrypoint = false;
    for (path, content) in candidate_files {
        if entrypoint_path.is_some_and(|ep| ep == path) {
            has_entrypoint = true;
        }
        out.push_str("=== FILE: ");
        out.push_str(path);
        out.push_str(" ===\n");
        out.push_str(content);
        if !content.ends_with('\n') {
            out.push('\n');
        }
    }
    if !has_entrypoint && !code.is_empty() && !candidate_files.values().any(|v| v == code) {
        out.push_str("=== ENTRYPOINT ===\n");
        out.push_str(code);
    }
    out
}

const MINHASH_K: usize = 64;
const LSH_BANDS: usize = 16;
const LSH_ROWS: usize = MINHASH_K / LSH_BANDS;
const CHAR_DIFF_MAX_BYTES: usize = 16_384;
const SIG_CACHE_CAP: usize = 16_384;
const HASH_SEEDS: [u64; MINHASH_K] = {
    let (mut out, mut i) = ([0u64; MINHASH_K], 0);
    while i < MINHASH_K {
        out[i] = splitmix64((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        i += 1;
    }
    out
};

/// Novelty gating policy conditioned on the variation operator family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NoveltyPolicy {
    Strict { max_similarity: f64 },
    Relaxed { max_similarity: f64 },
    Bypass,
}

impl NoveltyPolicy {
    pub const fn threshold(self) -> Option<f64> {
        match self {
            Self::Strict { max_similarity } | Self::Relaxed { max_similarity } => {
                Some(max_similarity)
            }
            Self::Bypass => None,
        }
    }
}

/// Minimum structural distance between changed hunks required for changed-hunk novelty override.
pub const CHANGED_HUNK_MIN_DIST: f64 = 0.04;

/// Number of most recent archive hunks inspected alongside parent/champion in changed-hunk override.
pub const RECENT_HUNK_COMPARE_WINDOW: usize = 8;

/// Scoped parent/champion context for localized changed-hunk novelty override.
#[derive(Debug, Clone, Copy)]
pub struct HunkNoveltyContext<'a> {
    pub parent_code: Option<&'a str>,
    pub parent_id: Option<CandidateId>,
    pub champion_id: Option<CandidateId>,
    pub op: VariationOpKind,
    pub language: &'a str,
}

/// Default operator-conditioned novelty policy.
pub const fn policy_for_operator(op: VariationOpKind) -> NoveltyPolicy {
    use VariationOpKind as O;
    match op {
        O::E1Explore | O::FullRewrite => NoveltyPolicy::Strict {
            max_similarity: 0.97,
        },
        O::Diff
        | O::Crossover
        | O::E2Common
        | O::M1Modify
        | O::MctsExpand
        | O::Merge3Way
        | O::GepaMerge => NoveltyPolicy::Relaxed {
            max_similarity: 0.985,
        },
        O::Seed
        | O::M2Parameter
        | O::M3Simplify
        | O::Reflection
        | O::ReEvoShort
        | O::ReEvoLong
        | O::TpeSample
        | O::Manual => NoveltyPolicy::Bypass,
    }
}

/// Exact character-level Levenshtein edit distance (two-row DP).
pub fn levenshtein_distance(code1: &str, code2: &str) -> usize {
    if code1 == code2 {
        return 0;
    }
    let (a, b): (Vec<char>, Vec<char>) = (code1.chars().collect(), code2.chars().collect());
    if a.is_empty() || b.is_empty() {
        return a.len() + b.len();
    }
    let (mut prev, mut curr) = ((0..=b.len()).collect::<Vec<_>>(), vec![0; b.len() + 1]);
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + usize::from(ca != cb));
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn strip_common_affixes<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str, usize, usize, usize) {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let mut p = ab.iter().zip(bb).take_while(|(x, y)| x == y).count();
    while p > 0 && !(a.is_char_boundary(p) && b.is_char_boundary(p)) {
        p -= 1;
    }
    let max_s = (ab.len() - p).min(bb.len() - p);
    let mut s = (0..max_s)
        .take_while(|&i| ab[ab.len() - 1 - i] == bb[bb.len() - 1 - i])
        .count();
    while s > 0 && !(a.is_char_boundary(ab.len() - s) && b.is_char_boundary(bb.len() - s)) {
        s -= 1;
    }
    let (am, bm) = (&a[p..a.len() - s], &b[p..b.len() - s]);
    let cnt = |x: &str| {
        if x.is_ascii() {
            x.len()
        } else {
            x.chars().count()
        }
    };
    (
        am,
        bm,
        cnt(&a[..p]) + cnt(&a[a.len() - s..]),
        cnt(am),
        cnt(bm),
    )
}

/// Normalized edit similarity in `[0.0, 1.0]` (char ratio <= 16 KiB, line ratio above).
pub fn normalized_edit_similarity(a: &str, b: &str) -> f64 {
    if a == b {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a.len() <= CHAR_DIFF_MAX_BYTES && b.len() <= CHAR_DIFF_MAX_BYTES {
        let (am, bm, shared, am_c, bm_c) = strip_common_affixes(a, b);
        let denom = (2 * shared + am_c + bm_c) as f64;
        if am.is_empty() || bm.is_empty() {
            return (2 * shared) as f64 / denom;
        }
        (2.0 * shared as f64 + TextDiff::from_chars(am, bm).ratio() as f64 * (am_c + bm_c) as f64)
            / denom
    } else {
        TextDiff::from_lines(a, b).ratio() as f64
    }
}

/// Cosine similarity between two equal-length float vectors.
pub fn cosine_similarity(vec1: &[f64], vec2: &[f64]) -> f64 {
    if vec1.is_empty() || vec1.len() != vec2.len() {
        return 0.0;
    }
    let (dot, na, nb) = vec1
        .iter()
        .zip(vec2)
        .fold((0.0, 0.0, 0.0), |(d, a, b), (&x, &y)| {
            (d + x * y, a + x * x, b + y * y)
        });
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        dot / denom
    }
}

#[derive(Default)]
struct FxU64Hasher(u64);
impl Hasher for FxU64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("u64-only hasher")
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = i.wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
#[derive(Default, Clone, Copy)]
struct FxU64BuildHasher;
impl BuildHasher for FxU64BuildHasher {
    type Hasher = FxU64Hasher;
    fn build_hasher(&self) -> FxU64Hasher {
        FxU64Hasher(0)
    }
}
type U64Set = HashSet<u64, FxU64BuildHasher>;

/// Deterministic 64-hash MinHash signature over token + line shingles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinHashSignature {
    values: [u64; MINHASH_K],
}

impl MinHashSignature {
    pub fn from_code(code: &str, shingle_size: usize) -> Self {
        Self::from_code_into(
            code,
            shingle_size,
            &mut Vec::new(),
            &mut U64Set::with_hasher(FxU64BuildHasher),
        )
    }

    pub fn from_code_with_scratch(
        code: &str,
        shingle_size: usize,
        token_spans: &mut Vec<(usize, usize)>,
        shingle_buf: &mut HashSet<u64>,
    ) -> Self {
        shingle_buf.clear();
        fill_shingles(code, shingle_size.max(1), token_spans, |h| {
            shingle_buf.insert(h);
        });
        Self::from_hashes(shingle_buf.iter().copied(), shingle_buf.is_empty())
    }

    fn from_code_into(
        code: &str,
        shingle_size: usize,
        spans: &mut Vec<(usize, usize)>,
        buf: &mut U64Set,
    ) -> Self {
        buf.clear();
        fill_shingles(code, shingle_size.max(1), spans, |h| {
            buf.insert(h);
        });
        Self::from_hashes(buf.iter().copied(), buf.is_empty())
    }

    #[inline]
    fn from_hashes(hashes: impl Iterator<Item = u64>, empty: bool) -> Self {
        if empty {
            return Self {
                values: [0; MINHASH_K],
            };
        }
        let mut values = [u64::MAX; MINHASH_K];
        for h in hashes {
            for (slot, &seed) in values.iter_mut().zip(&HASH_SEEDS) {
                let p = splitmix64(h ^ seed);
                if p < *slot {
                    *slot = p;
                }
            }
        }
        Self { values }
    }

    #[inline]
    pub fn jaccard_estimate(&self, other: &Self) -> f64 {
        self.values
            .iter()
            .zip(&other.values)
            .filter(|(a, b)| a == b)
            .count() as f64
            / MINHASH_K as f64
    }
}

/// Exact Jaccard similarity over token/line shingles of length `shingle_size`.
pub fn exact_shingle_jaccard(a: &str, b: &str, shingle_size: usize) -> f64 {
    if a == b {
        return 1.0;
    }
    let (k, mut spans) = (shingle_size.max(1), Vec::new());
    let (mut sa, mut sb) = (
        U64Set::with_hasher(FxU64BuildHasher),
        U64Set::with_hasher(FxU64BuildHasher),
    );
    fill_shingles(a, k, &mut spans, |h| {
        sa.insert(h);
    });
    fill_shingles(b, k, &mut spans, |h| {
        sb.insert(h);
    });
    if sa.is_empty() && sb.is_empty() {
        return 1.0;
    }
    let inter = sa.intersection(&sb).count();
    let union = sa.len() + sb.len() - inter;
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

fn fill_shingles(
    code: &str,
    k: usize,
    spans: &mut Vec<(usize, usize)>,
    mut insert: impl FnMut(u64),
) {
    spans.clear();
    let mut start: Option<usize> = None;
    let bytes = code.as_bytes();
    if code.is_ascii() {
        for (i, &b) in bytes.iter().enumerate() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                start.get_or_insert(i);
            } else if let Some(s) = start.take() {
                spans.push((s, i));
            }
        }
    } else {
        for (i, ch) in code.char_indices() {
            if ch.is_alphanumeric() || ch == '_' {
                start.get_or_insert(i);
            } else if let Some(s) = start.take() {
                spans.push((s, i));
            }
        }
    }
    if let Some(s) = start {
        spans.push((s, code.len()));
    }
    if spans.len() >= k {
        for win in spans.windows(k) {
            let h = win
                .iter()
                .fold(0xcbf2_9ce4_8422_2325u64 ^ 0x9e37_79b9, |acc, &(s, e)| {
                    let acc = bytes[s..e].iter().fold(acc, |x, &b| {
                        (x ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
                    });
                    (acc ^ 0xff).wrapping_mul(0x0100_0000_01b3)
                });
            insert(h);
        }
    } else {
        for &(s, e) in spans.iter() {
            insert(fnv1a_bytes(&bytes[s..e], 0x9e37_79b9));
        }
    }
    for line in code.lines() {
        let t = line.trim();
        if !t.is_empty() {
            insert(fnv1a_bytes(t.as_bytes(), 0x517c_c1b7));
        }
    }
}

#[inline]
fn fnv1a_bytes(bytes: &[u8], tag: u64) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64 ^ tag, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[inline]
fn fast_hash128(bytes: &[u8]) -> (u64, u64) {
    const K1: u64 = 0x9e37_79b9_7f4a_7c15;
    const K2: u64 = 0xbf58_476d_1ce4_e5b9;
    const K3: u64 = 0x94d0_49bb_1331_11eb;
    let (mut h1, mut h2, mut h3, mut h4) = (
        bytes.len() as u64 ^ K1,
        (bytes.len() as u64).rotate_left(32) ^ K2,
        K3,
        K1 ^ K3,
    );
    let (chunks, rem) = bytes.as_chunks::<32>();
    for c in chunks {
        h1 = (h1 ^ u64::from_le_bytes(c[0..8].try_into().unwrap())).wrapping_mul(K2);
        h2 = (h2 ^ u64::from_le_bytes(c[8..16].try_into().unwrap())).wrapping_mul(K3);
        h3 = (h3 ^ u64::from_le_bytes(c[16..24].try_into().unwrap())).wrapping_mul(K1);
        h4 = (h4 ^ u64::from_le_bytes(c[24..32].try_into().unwrap())).wrapping_mul(K2);
    }
    let mut t = [0u8; 32];
    t[..rem.len()].copy_from_slice(rem);
    let [a, b, d, e] = [0, 8, 16, 24].map(|o| u64::from_le_bytes(t[o..o + 8].try_into().unwrap()));
    (
        splitmix64(h1 ^ a ^ h3.rotate_left(17)) ^ splitmix64(h3 ^ d),
        splitmix64(h2 ^ b ^ h4.rotate_left(29) ^ d.wrapping_mul(K1) ^ e.wrapping_mul(K3))
            ^ splitmix64(h4 ^ e),
    )
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn band_key(v: &[u64; MINHASH_K], band: usize) -> u64 {
    let b = band * LSH_ROWS;
    splitmix64(
        v[b] ^ v[b + 1].rotate_left(17) ^ v[b + 2].rotate_left(31) ^ v[b + 3].rotate_left(47),
    )
}

/// Outcome of zero-network local novelty pre-checking.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalNoveltyReport {
    pub is_novel: bool,
    pub policy: NoveltyPolicy,
    pub max_similarity: f64,
    pub edit_similarity: f64,
    pub minhash_similarity: f64,
    pub closest_id: Option<CandidateId>,
    pub reason: String,
}
impl LocalNoveltyReport {
    fn bypass(policy: NoveltyPolicy, reason: String) -> Self {
        Self {
            is_novel: true,
            policy,
            max_similarity: 0.0,
            edit_similarity: 0.0,
            minhash_similarity: 0.0,
            closest_id: None,
            reason,
        }
    }
    fn duplicate(policy: NoveltyPolicy, id: CandidateId) -> Self {
        Self {
            is_novel: false,
            policy,
            max_similarity: 1.0,
            edit_similarity: 1.0,
            minhash_similarity: 1.0,
            closest_id: Some(id),
            reason: format!("exact duplicate of {id}"),
        }
    }
}

/// Exact upper-bound verifier over candidates ranked descending by MinHash similarity.
fn verify_ranked<'a>(
    code: &str,
    policy: NoveltyPolicy,
    (edit_w, mh_w, shingle_size, verify_near): (f64, f64, usize, bool),
    mut ranked: Vec<(f64, usize)>,
    item: impl Fn(usize) -> (CandidateId, &'a str),
) -> LocalNoveltyReport {
    let threshold = policy.threshold().unwrap_or(1.0);
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let total_w = (edit_w + mh_w).max(1e-9);
    let (mut max_sim, mut best_edit, mut best_mh, mut closest_id) = (-1.0f64, 0.0, 0.0, None);
    for (mh, idx) in ranked {
        if (edit_w + mh_w * mh) / total_w <= max_sim {
            break;
        }
        let (id, other) = item(idx);
        let edit = normalized_edit_similarity(code, other);
        let mut used_mh = mh;
        let mut combined = (edit_w * edit + mh_w * used_mh) / total_w;
        if verify_near && combined > threshold - 0.08 {
            used_mh = exact_shingle_jaccard(code, other, shingle_size);
            combined = (edit_w * edit + mh_w * used_mh) / total_w;
        }
        if combined > max_sim {
            (max_sim, best_edit, best_mh, closest_id) = (combined, edit, used_mh, Some(id));
        }
    }
    let max_sim = max_sim.max(0.0);
    let is_novel = max_sim <= threshold;
    let reason = if is_novel {
        format!("novel (max_sim={max_sim:.3} <= {threshold:.3})")
    } else {
        format!("too similar (max_sim={max_sim:.3} > {threshold:.3})")
    };
    LocalNoveltyReport {
        is_novel,
        policy,
        max_similarity: max_sim,
        edit_similarity: best_edit,
        minhash_similarity: best_mh,
        closest_id,
        reason,
    }
}

type SigKey = (usize, u64, u64, usize);

/// Local novelty checker combining cached MinHash signatures, exact upper-bound pruning, and edit similarity.
pub struct LocalNoveltyChecker {
    shingle_size: usize,
    edit_weight: f64,
    minhash_weight: f64,
    cache: Mutex<HashMap<SigKey, MinHashSignature>>,
}
impl std::fmt::Debug for LocalNoveltyChecker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalNoveltyChecker")
            .field("shingle_size", &self.shingle_size)
            .field("edit_weight", &self.edit_weight)
            .field("minhash_weight", &self.minhash_weight)
            .finish()
    }
}
impl Clone for LocalNoveltyChecker {
    fn clone(&self) -> Self {
        Self::new(self.shingle_size, self.edit_weight, self.minhash_weight)
    }
}
impl Default for LocalNoveltyChecker {
    fn default() -> Self {
        Self::new(3, 0.5, 0.5)
    }
}

impl LocalNoveltyChecker {
    /// Creates a local novelty checker with k-shingle width and edit/MinHash blend weights.
    #[must_use]
    pub fn new(shingle_size: usize, edit_weight: f64, minhash_weight: f64) -> Self {
        Self {
            shingle_size,
            edit_weight,
            minhash_weight,
            cache: Mutex::new(HashMap::new()),
        }
    }
    /// Returns the configured token shingle width `k`.
    #[must_use]
    pub const fn shingle_size(&self) -> usize {
        self.shingle_size
    }
    /// Returns the relative weight placed on edit similarity.
    #[must_use]
    pub const fn edit_weight(&self) -> f64 {
        self.edit_weight
    }
    /// Returns the relative weight placed on MinHash Jaccard similarity.
    #[must_use]
    pub const fn minhash_weight(&self) -> f64 {
        self.minhash_weight
    }
    /// Checks `candidate_code` against `existing` using cached MinHash + exact upper-bound pruning.
    pub fn check(
        &self,
        candidate_code: &str,
        op: VariationOpKind,
        existing: &[(CandidateId, &str)],
    ) -> LocalNoveltyReport {
        let policy = policy_for_operator(op);
        if policy.threshold().is_none() {
            return LocalNoveltyReport::bypass(
                policy,
                format!("novelty check bypassed for {op:?}"),
            );
        }
        if existing.is_empty() {
            return LocalNoveltyReport::bypass(policy, "archive empty".to_owned());
        }
        let (k, cand_h) = (self.shingle_size, fast_hash128(candidate_code.as_bytes()));
        let (mut spans, mut buf, mut ranked, mut exact_dup) = (
            Vec::new(),
            U64Set::with_hasher(FxU64BuildHasher),
            Vec::with_capacity(existing.len()),
            None,
        );
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if cache.len() > SIG_CACHE_CAP {
                cache.clear();
            }
            let cs = *cache
                .entry((candidate_code.len(), cand_h.0, cand_h.1, k))
                .or_insert_with(|| {
                    MinHashSignature::from_code_into(candidate_code, k, &mut spans, &mut buf)
                });
            for (idx, &(id, code)) in existing.iter().enumerate() {
                let h = fast_hash128(code.as_bytes());
                if h == cand_h && code == candidate_code {
                    exact_dup = Some(id);
                    break;
                }
                let rs = *cache.entry((code.len(), h.0, h.1, k)).or_insert_with(|| {
                    MinHashSignature::from_code_into(code, k, &mut spans, &mut buf)
                });
                ranked.push((cs.jaccard_estimate(&rs), idx));
            }
        }
        if let Some(id) = exact_dup {
            return LocalNoveltyReport::duplicate(policy, id);
        }
        verify_ranked(
            candidate_code,
            policy,
            (self.edit_weight, self.minhash_weight, k, false),
            ranked,
            |i| existing[i],
        )
    }
}

/// Persistent O(1) SHA-256 dedup + 16-band LSH MinHash novelty index covering the full archive.
#[derive(Debug, Clone)]
pub struct NoveltyIndex {
    policy: NoveltyPolicy,
    use_op_policy: bool,
    shingle_size: usize,
    edit_weight: f64,
    minhash_weight: f64,
    exact: HashMap<[u8; 32], u32>,
    exact_rejected: HashSet<[u8; 32]>,
    entries: Vec<(CandidateId, MinHashSignature, String)>,
    hunk_sigs: Vec<Vec<String>>,
    bands: HashMap<(u8, u64), Vec<u32>>,
}
impl Default for NoveltyIndex {
    fn default() -> Self {
        Self {
            policy: NoveltyPolicy::Strict {
                max_similarity: 0.97,
            },
            use_op_policy: true,
            shingle_size: 3,
            edit_weight: 0.5,
            minhash_weight: 0.5,
            exact: HashMap::new(),
            exact_rejected: HashSet::new(),
            entries: Vec::new(),
            hunk_sigs: Vec::new(),
            bands: HashMap::new(),
        }
    }
}
impl NoveltyIndex {
    #[must_use]
    pub fn new(policy: NoveltyPolicy) -> Self {
        Self {
            policy,
            use_op_policy: false,
            ..Self::default()
        }
    }
    /// Creates an operator-conditioned novelty index with an explicit upper similarity cap.
    #[must_use]
    pub fn with_similarity_threshold(max_similarity: f64) -> Self {
        let clamped = max_similarity.clamp(0.0, 1.0);
        Self {
            policy: NoveltyPolicy::Strict {
                max_similarity: clamped,
            },
            use_op_policy: false,
            ..Self::default()
        }
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts a candidate into the SHA-256 dedup table and 16-band LSH index.
    pub fn insert(&mut self, id: CandidateId, code: &str) {
        self.insert_with_hunk(id, code, Vec::new());
    }

    /// Records only the exact SHA-256 hash of a rejected/failed candidate so byte-identical
    /// resubmissions are blocked by [`Self::contains_exact`] without polluting MinHash LSH.
    pub fn insert_exact(&mut self, text: &str) {
        let sha: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        if !self.exact.contains_key(&sha) {
            self.exact_rejected.insert(sha);
        }
    }

    /// Inserts a candidate along with its normalized changed-hunk signature for localized novelty checks.
    pub fn insert_with_hunk(&mut self, id: CandidateId, code: &str, hunk_sig: Vec<String>) {
        let sha: [u8; 32] = Sha256::digest(code.as_bytes()).into();
        if self.exact.contains_key(&sha) {
            return;
        }
        self.exact_rejected.remove(&sha);
        let (idx, sig) = (
            self.entries.len() as u32,
            MinHashSignature::from_code(code, self.shingle_size),
        );
        for band in 0..LSH_BANDS {
            self.bands
                .entry((band as u8, band_key(&sig.values, band)))
                .or_default()
                .push(idx);
        }
        self.exact.insert(sha, idx);
        self.entries.push((id, sig, code.to_owned()));
        self.hunk_sigs.push(hunk_sig);
    }

    /// Returns `true` if `code` matches an already indexed candidate by exact SHA-256 hash.
    #[must_use]
    pub fn contains_exact(&self, code: &str) -> bool {
        let sha: [u8; 32] = Sha256::digest(code.as_bytes()).into();
        self.exact.contains_key(&sha) || self.exact_rejected.contains(&sha)
    }

    /// Checks `code` against the index using exact SHA-256 lookup, LSH bands, and changed-hunk
    /// structural override (`min_hunk_dist = 0.04`) scoped to parent, champion, and the last 8
    /// recent hunks rather than the entire archive history.
    pub fn check_with_hunk(
        &self,
        code: &str,
        parent_code: Option<&str>,
        op: VariationOpKind,
        language: &str,
    ) -> LocalNoveltyReport {
        self.check_with_hunk_scoped(
            code,
            HunkNoveltyContext {
                parent_code,
                parent_id: None,
                champion_id: None,
                op,
                language,
            },
        )
    }

    /// Checks `code` with explicit parent/champion scoping and parent-relative structural
    /// exemption so localized algorithmic edits are compared only against parent, champion,
    /// closest neighbor, and the last [`RECENT_HUNK_COMPARE_WINDOW`] hunks.
    pub fn check_with_hunk_scoped(
        &self,
        code: &str,
        ctx: HunkNoveltyContext<'_>,
    ) -> LocalNoveltyReport {
        let mut rep = self.check(code, ctx.op);
        if rep.is_novel || self.contains_exact(code) {
            return rep;
        }
        let base_text = ctx.parent_code.or_else(|| {
            rep.closest_id
                .and_then(|cid| self.entries.iter().find(|(id, _, _)| *id == cid))
                .map(|(_, _, text)| text.as_str())
        });
        let Some(base) = base_text else {
            return rep;
        };
        let min_hunk_dist = CHANGED_HUNK_MIN_DIST;
        let cand_sig = crate::code::diff_novelty::changed_hunk_signature(base, code, ctx.language);
        if cand_sig.is_empty() {
            return rep;
        }
        let parent_structural_exempt = ctx.parent_code.is_some_and(|p| {
            crate::code::diff_novelty::changed_region_structural_ratio(
                &BTreeMap::new(),
                p,
                &BTreeMap::new(),
                code,
                ctx.language,
            ) >= min_hunk_dist
        });
        let eligible_size = code.len() >= 128
            || crate::code::diff_novelty::is_large_or_multifile_text(code)
            || parent_structural_exempt;
        let sim_in_range = rep.max_similarity >= 0.90;
        if !eligible_size || !sim_in_range {
            return rep;
        }

        // Scope hunk comparisons to parent + champion + closest neighbor + last 8 recent hunks.
        let recent_start = self
            .hunk_sigs
            .len()
            .saturating_sub(RECENT_HUNK_COMPARE_WINDOW);
        let mut scoped_indices: Vec<usize> = (recent_start..self.hunk_sigs.len()).collect();
        for target_id in [ctx.parent_id, ctx.champion_id, rep.closest_id]
            .into_iter()
            .flatten()
        {
            if let Some(pos) = self.entries.iter().position(|(id, _, _)| *id == target_id) {
                scoped_indices.push(pos);
            }
        }
        scoped_indices.sort_unstable();
        scoped_indices.dedup();

        let literal_tweak = is_literal_only_diff(base, code, ctx.language);
        let distinct_from_scoped = literal_tweak
            || scoped_indices.iter().all(|&idx| {
                let prev_sig = &self.hunk_sigs[idx];
                if !prev_sig.is_empty() {
                    crate::code::diff_novelty::hunk_structural_distance(&cand_sig, prev_sig)
                        >= min_hunk_dist
                } else if Some(self.entries[idx].0) == rep.closest_id {
                    let region_ratio = crate::code::diff_novelty::changed_region_structural_ratio(
                        &BTreeMap::new(),
                        &self.entries[idx].2,
                        &BTreeMap::new(),
                        code,
                        ctx.language,
                    );
                    region_ratio >= min_hunk_dist || self.entries[idx].2 != code
                } else {
                    true
                }
            });
        if distinct_from_scoped {
            rep.is_novel = true;
            rep.reason = if parent_structural_exempt && !literal_tweak {
                format!(
                    "novel via parent-relative changed-hunk override (global_sim={:.3}, hunk_distinct>={:.0}%)",
                    rep.max_similarity,
                    min_hunk_dist * 100.0
                )
            } else {
                format!(
                    "novel via changed-hunk override (global_sim={:.3}, hunk_distinct>={:.0}%)",
                    rep.max_similarity,
                    min_hunk_dist * 100.0
                )
            };
        }
        rep
    }

    /// Checks `code` against the index using only exact SHA-256 lookup and LSH band collisions.
    pub fn check(&self, code: &str, op: VariationOpKind) -> LocalNoveltyReport {
        let op_policy = policy_for_operator(op);
        let policy = if matches!(op_policy, NoveltyPolicy::Bypass) {
            NoveltyPolicy::Bypass
        } else if self.use_op_policy {
            op_policy
        } else {
            self.policy
        };
        if policy.threshold().is_none() {
            return LocalNoveltyReport::bypass(
                policy,
                format!("novelty check bypassed for {op:?}"),
            );
        }
        if self.entries.is_empty() {
            return LocalNoveltyReport::bypass(policy, "archive empty".to_owned());
        }
        let sha: [u8; 32] = Sha256::digest(code.as_bytes()).into();
        if let Some(&idx) = self.exact.get(&sha) {
            return LocalNoveltyReport::duplicate(policy, self.entries[idx as usize].0);
        }
        let sig = MinHashSignature::from_code(code, self.shingle_size);
        let mut hits = Vec::new();
        for band in 0..LSH_BANDS {
            if let Some(bucket) = self.bands.get(&(band as u8, band_key(&sig.values, band))) {
                hits.extend_from_slice(bucket);
            }
        }
        hits.sort_unstable();
        hits.dedup();
        let ranked = hits
            .into_iter()
            .map(|i| {
                (
                    sig.jaccard_estimate(&self.entries[i as usize].1),
                    i as usize,
                )
            })
            .collect();
        verify_ranked(
            code,
            policy,
            (
                self.edit_weight,
                self.minhash_weight,
                self.shingle_size,
                true,
            ),
            ranked,
            |i| (self.entries[i].0, &self.entries[i].2),
        )
    }

    /// Checks `code` and inserts it when novel.
    pub fn check_and_insert(
        &mut self,
        id: CandidateId,
        code: &str,
        op: VariationOpKind,
    ) -> LocalNoveltyReport {
        let rep = self.check(code, op);
        if rep.is_novel {
            self.insert(id, code);
        }
        rep
    }
}

/// Returns `true` when `parent` and `child` have identical normalized token sequences
/// after stripping comments/whitespace and replacing numeric & string literals with `<LIT>`.
pub fn is_literal_only_diff(parent: &str, child: &str, language: &str) -> bool {
    normalize_structural_tokens(parent, language) == normalize_structural_tokens(child, language)
}

/// Computes structural token change ratio in `[0.0, 1.0]` ignoring comments, whitespace,
/// and numeric/string literal values (`0.0` = structurally identical, `1.0` = completely different).
#[must_use]
pub fn structural_change_ratio(parent: &str, child: &str, language: &str) -> f64 {
    let ta = normalize_structural_tokens(parent, language);
    let tb = normalize_structural_tokens(child, language);
    if ta == tb {
        return 0.0;
    }
    if ta.is_empty() || tb.is_empty() {
        return 1.0;
    }
    let ta_refs: Vec<&str> = ta.iter().map(String::as_str).collect();
    let tb_refs: Vec<&str> = tb.iter().map(String::as_str).collect();
    (1.0 - TextDiff::from_slices(&ta_refs, &tb_refs).ratio() as f64).clamp(0.0, 1.0)
}

/// Computes token-weighted structural change ratio across single-file or multi-file candidates.
#[must_use]
pub fn weighted_structural_change_ratio(
    parent_files: &std::collections::BTreeMap<String, String>,
    parent_code: &str,
    child_files: &std::collections::BTreeMap<String, String>,
    child_code: &str,
    language: &str,
) -> f64 {
    if parent_files.is_empty() && child_files.is_empty() {
        return structural_change_ratio(parent_code, child_code, language);
    }
    let mut keys = std::collections::BTreeSet::new();
    keys.extend(parent_files.keys().cloned());
    keys.extend(child_files.keys().cloned());
    let mut weighted_sum = 0.0;
    let mut total_weight = 0.0;
    for key in keys {
        let old_src = parent_files.get(&key).map_or("", String::as_str);
        let new_src = child_files.get(&key).map_or("", String::as_str);
        let ta = normalize_structural_tokens(old_src, language);
        let tb = normalize_structural_tokens(new_src, language);
        let weight = ta.len().max(tb.len()).max(1) as f64;
        let ratio = if ta == tb {
            0.0
        } else if ta.is_empty() || tb.is_empty() {
            1.0
        } else {
            let ta_refs: Vec<&str> = ta.iter().map(String::as_str).collect();
            let tb_refs: Vec<&str> = tb.iter().map(String::as_str).collect();
            (1.0 - TextDiff::from_slices(&ta_refs, &tb_refs).ratio() as f64).clamp(0.0, 1.0)
        };
        weighted_sum += ratio * weight;
        total_weight += weight;
    }
    if total_weight <= 0.0 {
        0.0
    } else {
        (weighted_sum / total_weight).clamp(0.0, 1.0)
    }
}

/// Detects newly introduced version-suffixed code symbols (`_v1`, `_v2`, `V16`) not present in parent.
#[must_use]
pub fn detect_new_versioned_symbols(parent: &str, child: &str, language: &str) -> Vec<String> {
    let extract = |src: &str| -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        let tokens = normalize_structural_tokens(src, language);
        for pair in tokens.windows(2) {
            if matches!(
                pair[0].as_str(),
                "def" | "class" | "fn" | "struct" | "enum" | "trait" | "mod"
            ) {
                let name = &pair[1];
                if crate::dream::contains_versioned_identifier(name) {
                    out.insert(name.clone());
                }
            }
        }
        out
    };
    let old_syms = extract(parent);
    extract(child).difference(&old_syms).cloned().collect()
}

pub(crate) fn normalize_structural_tokens(code: &str, language: &str) -> Vec<String> {
    let lang = language.trim().to_ascii_lowercase();
    let hash_comments = matches!(
        lang.as_str(),
        "python" | "py" | "sh" | "bash" | "zsh" | "ruby" | "rb" | "yaml" | "yml" | "toml" | "r"
    );
    let dash_comments = matches!(lang.as_str(), "sql" | "lua" | "haskell" | "hs");
    let is_python = matches!(lang.as_str(), "python" | "py");
    let slash_comments = !hash_comments && !dash_comments;

    let bytes = code.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comments.
        if (hash_comments || !slash_comments && !dash_comments) && b == b'#' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if slash_comments && b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if slash_comments && b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        if dash_comments && b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // String / char literals (including Python triple-quoted strings/docstrings).
        if b == b'"' || b == b'\'' {
            let quote = b;
            if is_python && i + 2 < len && bytes[i + 1] == quote && bytes[i + 2] == quote {
                i += 3;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                        continue;
                    }
                    if i + 2 < len
                        && bytes[i] == quote
                        && bytes[i + 1] == quote
                        && bytes[i + 2] == quote
                    {
                        i += 3;
                        break;
                    }
                    i += 1;
                }
            } else {
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(len);
                        continue;
                    }
                    if bytes[i] == quote {
                        i += 1;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        break;
                    }
                    i += 1;
                }
            }
            tokens.push("<LIT>".to_owned());
            continue;
        }
        // Numeric literals (integers, hex/bin/oct, floats, scientific notation, underscores, suffixes).
        if b.is_ascii_digit() || (b == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            i += 1;
            while i < len {
                let c = bytes[i];
                if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' {
                    if (c == b'e' || c == b'E')
                        && i + 1 < len
                        && (bytes[i + 1] == b'+' || bytes[i + 1] == b'-')
                    {
                        i += 2;
                        continue;
                    }
                    i += 1;
                } else {
                    break;
                }
            }
            tokens.push("<LIT>".to_owned());
            continue;
        }
        // Identifiers / keywords.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            tokens.push(code[start..i].to_owned());
            continue;
        }
        // Non-ASCII UTF-8 character or single-byte operator/punctuation.
        let ch = code[i..].chars().next().unwrap();
        tokens.push(ch.to_string());
        i += ch.len_utf8();
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_distance_and_minhash_behave_sensibly() {
        assert_eq!(levenshtein_distance("kitten", "sitting"), 3);
        let a = "fn solve(x: i32) -> i32 { x + 1 }\n";
        let c = "pub struct Matrix { data: Vec<f64> }\nfn inv(m: &Matrix) -> f64 { 0.0 }\n";
        assert!((normalized_edit_similarity(a, a) - 1.0).abs() < 1e-12);
        assert!(normalized_edit_similarity(a, c) < 0.5 && exact_shingle_jaccard(a, c, 2) < 0.3);
        assert!(
            (MinHashSignature::from_code(a, 2)
                .jaccard_estimate(&MinHashSignature::from_code(a, 2))
                - 1.0)
                .abs()
                < 1e-12
        );
        assert!((normalized_edit_similarity("aaa", "aa") - 0.8).abs() < 1e-6);
    }

    #[test]
    fn operator_policy_gates_explore_and_bypasses_param_tuning() {
        let checker = LocalNoveltyChecker::default();
        let (id, base) = (CandidateId::new(), "def f(x):\n    return x * 2 + 1\n");
        assert!(
            !checker
                .check(base, VariationOpKind::E1Explore, &[(id, base)])
                .is_novel
        );
        assert!(
            checker
                .check(base, VariationOpKind::M2Parameter, &[(id, base)])
                .is_novel
        );
        assert!(
            checker
                .check(base, VariationOpKind::M3Simplify, &[(id, base)])
                .is_novel
        );
    }

    #[test]
    fn novelty_index_dedups_and_respects_lsh_and_policy() {
        let mut idx = NoveltyIndex::default();
        assert!(idx.is_empty());
        let (id1, id2) = (CandidateId::new(), CandidateId::new());
        let base = "def solve(xs):\n    total = 0\n    for x in xs:\n        total += x * 2\n    return total\n";
        let other = "pub struct Node { val: i64, next: Option<Box<Node>> }\nfn walk(n: &Node) -> i64 { n.val }\n";
        assert!(
            idx.check_and_insert(id1, base, VariationOpKind::E1Explore)
                .is_novel
        );
        let dup = idx.check(base, VariationOpKind::E1Explore);
        assert!(!dup.is_novel && dup.closest_id == Some(id1));
        assert!(idx.check(base, VariationOpKind::M2Parameter).is_novel);
        assert!(
            idx.check_and_insert(id2, other, VariationOpKind::E1Explore)
                .is_novel
        );
        assert_eq!(idx.len(), 2);

        let mut strict = NoveltyIndex::new(NoveltyPolicy::Strict {
            max_similarity: 0.50,
        });
        strict.insert(id1, base);
        let near = "def solve(xs):\n    total = 0\n    for x in xs:\n        total += x * 3\n    return total\n";
        assert!(!strict.check(near, VariationOpKind::Diff).is_novel);
    }

    #[test]
    fn structural_diff_detects_literal_only_vs_algorithm_changes() {
        let p = "def solve(xs):  # old comment\n    return sum(xs) * 2 + 1.5\n";
        let lit = "def solve(xs): # new comment\n    return sum(xs)*3 + 4.25\n";
        let alg = "def solve(xs):\n    return max(xs) - min(xs)\n";
        assert!(is_literal_only_diff(p, lit, "python"));
        assert!((structural_change_ratio(p, lit, "python") - 0.0).abs() < 1e-12);
        assert!(!is_literal_only_diff(p, alg, "python"));
        assert!(structural_change_ratio(p, alg, "python") > 0.15);
    }
}
