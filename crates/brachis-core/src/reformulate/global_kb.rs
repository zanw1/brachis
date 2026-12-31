//! Cross-project SQLite knowledge base of zero-frame inline micro-architecture cards.
//!
//! Unlike per-run tables in `runs.db`, this store persists reusable, verified micro-kernel
//! optimization specs across runs and projects at `~/.local/share/evolve/global_primitives.db`
//! (or `$EVOLVE_GLOBAL_KB_PATH`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use chrono::Utc;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::error::{BrachisError, Result};

/// Environment variable overriding the default global primitive database location.
pub const GLOBAL_KB_PATH_ENV: &str = "EVOLVE_GLOBAL_KB_PATH";

const GLOBAL_KB_PRAGMAS: &str = "
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;
PRAGMA busy_timeout = 5000;
";

const CARD_SELECT_COLS: &str = "card_id, title, language, problem_tags_json, triggers_json, \
    speedup_hint, avoids_overhead, inline_invariant_spec, forbidden_antipatterns_json, \
    max_local_slots, verified_count, source_run_id, updated_at";

const GLOBAL_KB_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS inline_micro_kernels (
    card_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    language TEXT NOT NULL,
    problem_tags_json TEXT NOT NULL,
    triggers_json TEXT NOT NULL,
    speedup_hint TEXT NOT NULL,
    avoids_overhead TEXT NOT NULL,
    inline_invariant_spec TEXT NOT NULL,
    forbidden_antipatterns_json TEXT NOT NULL,
    max_local_slots INTEGER NOT NULL,
    verified_count INTEGER NOT NULL DEFAULT 0,
    source_run_id TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inline_micro_kernels_lang ON inline_micro_kernels (language);
";

/// Reusable zero-frame inline micro-architecture specification card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroKernelCard {
    pub card_id: String,
    pub title: String,
    pub language: String,
    pub problem_tags: Vec<String>,
    pub triggers: Vec<String>,
    pub speedup_hint: String,
    pub avoids_overhead: String,
    pub inline_invariant_spec: String,
    pub forbidden_antipatterns: Vec<String>,
    pub max_local_slots: usize,
    pub verified_count: u64,
    pub source_run_id: Option<String>,
    pub updated_at: String,
}

/// Persistent SQLite store for cross-project zero-frame micro-kernel cards.
pub struct GlobalPrimitiveStore {
    conn: Connection,
}

impl GlobalPrimitiveStore {
    /// Opens the default global knowledge base (`$EVOLVE_GLOBAL_KB_PATH` or
    /// `$HOME/.local/share/evolve/global_primitives.db`).
    pub fn open_default() -> Result<Self> {
        let path = resolve_default_db_path()?;
        Self::open_at(&path)
    }

    /// Opens or creates the SQLite WAL knowledge base at an explicit path.
    pub fn open_at(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(GLOBAL_KB_PRAGMAS)?;
        conn.execute_batch(GLOBAL_KB_SCHEMA)?;
        Ok(Self { conn })
    }

    /// Idempotently seeds the verified built-in zero-frame inline micro-kernel and atlas cards.
    ///
    /// Existing cards are left untouched so accumulated `verified_count` and customizations are
    /// preserved. Returns the number of newly inserted cards.
    pub fn seed_builtin_cards(&self) -> Result<usize> {
        let builtins = builtin_micro_kernel_cards();
        let tx = self.conn.unchecked_transaction()?;
        let mut inserted = 0usize;
        {
            let mut stmt = tx.prepare(&format!(
                "INSERT OR IGNORE INTO inline_micro_kernels ({CARD_SELECT_COLS})
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)"
            ))?;
            for card in &builtins {
                let (tags_json, triggers_json, anti_json, max_slots, verified) =
                    serialize_card_fields(card)?;
                let rows = stmt.execute(params![
                    card.card_id,
                    card.title,
                    card.language,
                    tags_json,
                    triggers_json,
                    card.speedup_hint,
                    card.avoids_overhead,
                    card.inline_invariant_spec,
                    anti_json,
                    max_slots,
                    verified,
                    card.source_run_id,
                    card.updated_at,
                ])?;
                inserted += rows;
            }
        }
        tx.commit()?;
        Ok(inserted)
    }

    /// Inserts or updates a [`MicroKernelCard`] by `card_id`.
    pub fn upsert_card(&self, card: &MicroKernelCard) -> Result<()> {
        if card.card_id.trim().is_empty() {
            return Err(BrachisError::Validation(
                "micro-kernel card_id must not be empty".to_owned(),
            ));
        }
        let updated_at = if card.updated_at.trim().is_empty() {
            Utc::now().to_rfc3339()
        } else {
            card.updated_at.clone()
        };
        let (tags_json, triggers_json, anti_json, max_slots, verified) =
            serialize_card_fields(card)?;

        self.conn.execute(
            &format!(
                "INSERT INTO inline_micro_kernels ({CARD_SELECT_COLS})
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                 ON CONFLICT(card_id) DO UPDATE SET
                     title = excluded.title, language = excluded.language,
                     problem_tags_json = excluded.problem_tags_json,
                     triggers_json = excluded.triggers_json,
                     speedup_hint = excluded.speedup_hint,
                     avoids_overhead = excluded.avoids_overhead,
                     inline_invariant_spec = excluded.inline_invariant_spec,
                     forbidden_antipatterns_json = excluded.forbidden_antipatterns_json,
                     max_local_slots = excluded.max_local_slots,
                     verified_count = excluded.verified_count,
                     source_run_id = excluded.source_run_id,
                     updated_at = excluded.updated_at"
            ),
            params![
                card.card_id,
                card.title,
                card.language,
                tags_json,
                triggers_json,
                card.speedup_hint,
                card.avoids_overhead,
                card.inline_invariant_spec,
                anti_json,
                max_slots,
                verified,
                card.source_run_id,
                updated_at,
            ],
        )?;
        Ok(())
    }

    /// Queries matching micro-kernel cards using case-insensitive relevance scoring across
    /// `problem_tags`, `triggers`, `title`, and `card_id`.
    pub fn query_matching(
        &self,
        tags_or_keywords: &[String],
        language: &str,
        limit: usize,
    ) -> Result<Vec<MicroKernelCard>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let all_cards = self.load_all_cards()?;
        let lang_filter = language.trim();
        let keywords: Vec<String> = tags_or_keywords
            .iter()
            .map(|k| k.trim().to_ascii_lowercase())
            .filter(|k| !k.is_empty())
            .collect();

        let mut scored: Vec<(u64, MicroKernelCard)> = Vec::new();
        for card in all_cards {
            if !lang_filter.is_empty()
                && !card.language.eq_ignore_ascii_case(lang_filter)
                && !card.language.eq_ignore_ascii_case("any")
            {
                continue;
            }
            if keywords.is_empty() {
                scored.push((card.verified_count, card));
            } else {
                let score = score_card_relevance(&card, &keywords);
                if score > 0 {
                    scored.push((score, card));
                }
            }
        }

        scored.sort_by(|(sa, ca), (sb, cb)| {
            sb.cmp(sa)
                .then_with(|| cb.verified_count.cmp(&ca.verified_count))
                .then_with(|| ca.card_id.cmp(&cb.card_id))
        });
        Ok(scored.into_iter().take(limit).map(|(_, c)| c).collect())
    }

    /// Increments `verified_count` and refreshes `updated_at` for an existing card.
    pub fn record_card_verified(&self, card_id: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let affected = self.conn.execute(
            "UPDATE inline_micro_kernels
             SET verified_count = verified_count + 1, updated_at = ?1
             WHERE card_id = ?2",
            params![now, card_id],
        )?;
        if affected == 0 {
            return Err(BrachisError::NotFound(format!(
                "micro-kernel card {card_id:?} not found"
            )));
        }
        Ok(())
    }

    /// Fetches a single card by `card_id` if present.
    pub fn get_card(&self, card_id: &str) -> Result<Option<MicroKernelCard>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {CARD_SELECT_COLS} FROM inline_micro_kernels WHERE card_id = ?1"
        ))?;
        stmt.query_row(params![card_id], row_to_card)
            .optional()
            .map_err(BrachisError::from)
    }

    fn load_all_cards(&self) -> Result<Vec<MicroKernelCard>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {CARD_SELECT_COLS} FROM inline_micro_kernels"
        ))?;
        let rows = stmt.query_map([], row_to_card)?;
        let mut cards = Vec::new();
        for row in rows {
            cards.push(row?);
        }
        Ok(cards)
    }
}

fn serialize_card_fields(card: &MicroKernelCard) -> Result<(String, String, String, i64, i64)> {
    Ok((
        serde_json::to_string(&card.problem_tags)?,
        serde_json::to_string(&card.triggers)?,
        serde_json::to_string(&card.forbidden_antipatterns)?,
        i64::try_from(card.max_local_slots).unwrap_or(i64::MAX),
        i64::try_from(card.verified_count).unwrap_or(i64::MAX),
    ))
}

fn resolve_default_db_path() -> Result<PathBuf> {
    if let Some(override_path) = std::env::var_os(GLOBAL_KB_PATH_ENV)
        && !override_path.is_empty()
    {
        return Ok(PathBuf::from(override_path));
    }
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .ok_or_else(|| {
            BrachisError::Config(
                "HOME environment variable is unset; cannot resolve global_primitives.db"
                    .to_owned(),
            )
        })?;
    Ok(PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("brachis")
        .join("global_primitives.db"))
}

fn row_to_card(row: &rusqlite::Row<'_>) -> rusqlite::Result<MicroKernelCard> {
    let tags_json: String = row.get(3)?;
    let triggers_json: String = row.get(4)?;
    let anti_json: String = row.get(8)?;
    let max_slots_i64: i64 = row.get(9)?;
    let verified_i64: i64 = row.get(10)?;

    let problem_tags: Vec<String> = serde_json::from_str(&tags_json).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, Box::new(e))
    })?;
    let triggers: Vec<String> = serde_json::from_str(&triggers_json).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(e))
    })?;
    let forbidden_antipatterns: Vec<String> = serde_json::from_str(&anti_json).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(8, rusqlite::types::Type::Text, Box::new(e))
    })?;

    Ok(MicroKernelCard {
        card_id: row.get(0)?,
        title: row.get(1)?,
        language: row.get(2)?,
        problem_tags,
        triggers,
        speedup_hint: row.get(5)?,
        avoids_overhead: row.get(6)?,
        inline_invariant_spec: row.get(7)?,
        forbidden_antipatterns,
        max_local_slots: usize::try_from(max_slots_i64.max(0)).unwrap_or(usize::MAX),
        verified_count: u64::try_from(verified_i64.max(0)).unwrap_or(0),
        source_run_id: row.get(11)?,
        updated_at: row.get(12)?,
    })
}

fn score_term_list(terms: &[String], kw: &str, exact_pts: u64, sub_pts: u64) -> u64 {
    let mut best = 0_u64;
    for term in terms {
        let lower = term.to_ascii_lowercase();
        if lower == kw {
            best = best.max(exact_pts);
        } else if lower.contains(kw) {
            best = best.max(sub_pts);
        }
    }
    best
}

#[must_use]
fn score_card_relevance(card: &MicroKernelCard, keywords: &[String]) -> u64 {
    let id_lower = card.card_id.to_ascii_lowercase();
    let title_lower = card.title.to_ascii_lowercase();
    let mut matched_keywords = BTreeSet::new();
    let mut field_score = 0_u64;

    for kw in keywords {
        let tag_pts = score_term_list(&card.problem_tags, kw, 24, 12);
        let trig_pts = score_term_list(&card.triggers, kw, 20, 10);
        let id_pts = if id_lower == *kw {
            24
        } else if id_lower.contains(kw.as_str()) {
            10
        } else {
            0
        };
        let title_pts = if title_lower.contains(kw.as_str()) {
            8
        } else {
            0
        };
        let kw_total = tag_pts + trig_pts + id_pts + title_pts;
        if kw_total > 0 {
            field_score += kw_total;
            matched_keywords.insert(kw.as_str());
        }
    }

    if matched_keywords.is_empty() {
        0
    } else {
        (matched_keywords.len() as u64) * 32 + field_score
    }
}

type BuiltinTuple<'a> = (
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    usize,
);

const BUILTIN_SPECS: &[BuiltinTuple<'_>] = &[
    (
        "chunked_stream_int_parser",
        "Chunked 64 KiB Streaming Integer Parser",
        "io|stdin-parsing|streaming|gvisor",
        "large integer stdin|sys.stdin.buffer.read|page fault|parsing bottleneck",
        "Read 64 KiB chunks with tail carry-over and extend(map(int, chunk.split())) to cap working-set pages.",
        "Avoids full-buffer raw.split() 4 KiB page-fault burst and peak temporary token-list RSS spike under gVisor.",
        "Maintain a bounded 65536-byte read buffer; locate the last ASCII whitespace boundary before splitting so multi-digit tokens spanning chunk borders stay intact.",
        "sys.stdin.read().split() on >1M ints|per-token helper function call inside parse loop",
        12,
    ),
    (
        "packed_int_timsort_key",
        "64-Bit Packed Integer Timsort Key",
        "sorting|graph|kruskal|bit-packing|timsort",
        "tuple sort|edge list sort|unsafe_long_compare|list.sort",
        "Pack composite sort keys into a single non-negative integer (w << 28) | (u << 14) | v to trigger CPython unsafe_long_compare.",
        "Eliminates tuple allocation per element and generic rich-compare dispatch inside Timsort.",
        "Verify non-negativity and strict bit-width disjointness on u and v fields before shifting; unpack via bitmasking ((packed >> 14) & mask) in a flat loop.",
        "sorting (w, u, v) tuples in hot edge loops|Python key=lambda comparator closure",
        14,
    ),
    (
        "wheel_pigeonhole_gcd_gate",
        "WHEEL_47 Disjoint Cascaded Pigeonhole GCD Gate",
        "subset-sum|gcd|number-theory|modular-arithmetic|pruning",
        "WHEEL_47|pigeonhole|divisibility gate|coprime filter",
        "Strip prime powers with WHEEL_47 and gate candidates via a 4x6 disjoint cascaded pigeonhole GCD check before exact DP.",
        "Prunes >90% redundant modular probes and prevents full-table DP allocations on infeasible or GCD-blocked instances.",
        "Pre-reduce values by global GCD; test four disjoint 6-element block products against target residue congruences inline in local scalars before fallback DP.",
        "per-probe Python gcd helper function calls|unfiltered quadratic DP on coprime-blocked inputs",
        16,
    ),
    (
        "bigint_bitboard_bidir_bfs",
        "Bigint Bitboard Bidirectional BFS & Balsub Shift DP",
        "bfs|grid|bitboard|bigint|subset-sum|dp",
        "shortest path grid|int(s, 2)|bidirectional bfs|balsub|bit-shift dp",
        "Represent open grid cells as a padded stride (W+1) single-bigint bitboard via int(s, 2) and alternate expanding the smaller frontier; for subset-sum use Balsub balanced bit-shift DP.",
        "Replaces millions of tuple-coordinate deque pushes and Python set hashes with C-level multi-word integer bit shifts.",
        "Pad each grid row with one sentinel zero bit so horizontal shifts (+1/-1) cannot wrap across row boundaries; advance whichever frontier bigint has lower bit_count() until fwd & bwd != 0.",
        "collections.deque of (r, c) tuples on dense grids|nested Python loops over cells inside BFS step",
        18,
    ),
    (
        "light_chasing_boundary_gf2",
        "Light-Chasing 1D Boundary GF(2) Linear Recurrence",
        "lights-out|gf2|linear-algebra|gaussian-elimination|grid",
        "toggle grid|xor matrix|gf2 elimination|row chasing",
        "Collapse (R*C)x(R*C) GF(2) Gaussian elimination into a CxC boundary system via 1D row-chasing linear recurrence.",
        "Reduces O((R*C)^3) full-grid matrix elimination to O(R*C^2 + C^3) integer bitmask XOR operations.",
        "Express each row state as an affine XOR function of the top-row C-bit mask; propagate R rows via inline bit shifts (m ^ (m << 1) ^ (m >> 1)) & row_mask and solve only the bottom C-bit boundary.",
        "building full (R*C)x(R*C) 2D list matrix|per-cell Python function call for neighbor XOR",
        16,
    ),
    (
        "bitmask_cc_pivot_dp_kernel",
        "Dominance-Peeling Bitmask CC Split & Pivot DP",
        "bitmask|dp|connected-components|dominance-peeling|graph",
        "once & ~twice|connected component split|pivot dp|hitting set",
        "Apply (once & ~twice) dominance peeling, split connected components via fixed-point bitmask closure, and solve residual small components with pivot bitmask DP.",
        "Eliminates redundant branching on dominated variables and avoids exponential cross-component product states.",
        "Compute once/twice bitmasks in one pass to force unique-cover elements; flood-fill adjacency masks with mask |= adj[lsb] until fixed point before memoizing residual pivot DP over reduced component masks.",
        "Python set union/intersection inside branching search|solving disconnected components in one joint DP state",
        18,
    ),
    (
        "ksubset_wordram_bitset_shift_dp",
        "k-Subset Sum Word-RAM Bitset Shift DP",
        "k-subset-sum|subset-sum|bitset-dp|word-ram|bigint",
        "fixed cardinality subset sum|dp[c] |= dp[c - 1] << x|multi-word shift dp",
        "Maintain one Python bigint (or fixed limb array) bitset per cardinality layer c and update dp[c] |= dp[c - 1] << x backward.",
        "Replaces nested O(n*k*T) scalar DP table loops with word-level C multi-limb shifts and zero per-state object overhead.",
        "Mask shifted words strictly to target bits (1 << (T + 1)) - 1 and iterate c downward from min(i + 1, k) to 1 to enforce each item is used at most once.",
        "2D Python list[list[bool]] updated element by element|per-transition helper call in cardinality loop",
        14,
    ),
    (
        "ksubset_pisinger_balanced_core",
        "k-Subset Sum Pisinger Balanced-Horizon Core DP",
        "k-subset-sum|subset-sum|pisinger|balanced-core|pseudo-polynomial",
        "break solution|bounded sum window|pisinger core|large target k-subset",
        "Seed the break prefix summing just below target T, then run balanced-horizon DP strictly over residual window [T - r, T + r] and cardinality drift.",
        "Collapses pseudo-polynomial O(n*k*T) state space to O(n*r) centered on the break item weight without scanning unreachable sums.",
        "Sort or partition items around break index b where prefix sum <= T < prefix sum + w[b]; track reachable deviations in [-r, +r] (shifted by offset r) using swap/insert moves with cardinality balance.",
        "allocating full [0..T] DP arrays when max weight r << T|branching on items far outside the balanced core",
        16,
    ),
    (
        "ksubset_pigeonhole_gcd_residue_dp",
        "k-Subset Sum Pigeonhole Difference-GCD & Residue Quotient DP",
        "k-subset-sum|subset-sum|difference-gcd|residue-dp|pigeonhole|quotient-dp",
        "difference gcd|T - k*x0|modular residue gate|pigeonhole quotient",
        "Shift every weight by x_0, extract g = gcd(x_i - x_0), reject immediately if (T - k*x_0) % g != 0, and run exact DP on reduced quotients (x_i - x_0) // g.",
        "Eliminates infeasible residue classes in O(1) after linear GCD scan and shrinks target horizon by factor g before DP.",
        "Normalize shifted values d_i = x_i - min_x; compute global g with math.gcd and short-circuit on remainder != 0 before scaling target to (T - k * min_x) // g.",
        "running full DP on unreduced affine-shifted integers|checking residue congruence inside the inner DP loop",
        16,
    ),
    (
        "ksubset_bivariate_ntt_poly",
        "k-Subset Sum Bivariate Characteristic Polynomial Modular NTT",
        "k-subset-sum|subset-sum|ntt|polynomial|generating-function|crt",
        "characteristic polynomial|bivariate product|modular ntt|subset count",
        "Compute prod_i (1 + y * x^{a_i}) via balanced binary-tree multiplication with modular NTT (or Kronecker packing over NTT-friendly primes) and extract coeff [y^k x^T].",
        "Turns dense large-n k-Subset Sum counting and feasibility from O(n*k*T) DP into near-linear O(k*T*log(k*T)) polynomial convolution.",
        "Truncate degrees to x <= T and y <= k at every divide-and-conquer node; pick prime modulus (e.g. 998244353) with primitive root or dual-prime CRT when exact counts exceed 32-bit range.",
        "naive O((k*T)^2) nested convolution loops|floating-point FFT rounding on exact integer subset counts",
        16,
    ),
    (
        "gf2_four_russians_row_chasing",
        "GF(2) Bitboard Row-Chasing & Four-Russians Chunked Lookup",
        "gf2|four-russians|bitboard|row-chasing|gaussian-elimination|linear-algebra",
        "chunked xor lookup|four russians|packed gf2 rows|stripe elimination",
        "Pack GF(2) matrix rows as integer bitboards and process B-bit column stripes using a 2^B precomputed XOR subset table combined with row-chasing elimination.",
        "Reduces dense GF(2) matrix elimination and matrix-vector products by an O(B) word-table factor while eliminating per-bit branching.",
        "Fix stripe width B (typically 4..8 bits) so the 2^B lookup table stays L1-resident; populate table[m] = table[m & (m - 1)] ^ row[lsb] inline and XOR full row masks in one step.",
        "bit-by-bit inner loops over GF(2) matrix columns|2D list[list[int]] row arrays with % 2 arithmetic",
        16,
    ),
    (
        "sparse_graph_dominance_kernelization",
        "Sparse-Graph Row/Column Dominance & Low-Degree Kernelization",
        "sparse-graph|kernelization|dominance|low-degree|set-cover|bitmask",
        "dominated row|degree-1 peel|column dominance|fixed-point reduction",
        "Iteratively peel degree-0/1 forced vertices and eliminate dominated rows ((row[u] | row[v]) == row[v]) and covering columns using bitmask adjacency until fixed point.",
        "Shrinks exponential branching instances to a minimal core before exact search, often solving sparse inputs purely during reduction.",
        "Track active row and column bitmasks explicitly; remove duplicate subsets only when strictly weaker in objective cost and re-queue neighbors whenever a forced selection deletes covered edges.",
        "branching before low-degree peeling and dominance checks|re-scanning adjacency lists instead of integer bitmasks",
        16,
    ),
    (
        "gvisor_systrap_fstat_chunked_scanner",
        "gVisor Systrap Zero-Minor-Fault fstat & 64 KiB Chunked Scanner",
        "gvisor|systrap|io|stdin-parsing|page-fault|fstat|chunked",
        "readinto|os.fstat|minor page fault|64 KiB scanner|systrap io",
        "Probe input size with os.fstat(fd).st_size, allocate one reusable 65536-byte bytearray, and scan ASCII integers directly via readinto without eager mmap or huge read() bursts.",
        "Caps resident working set to a single 64 KiB slice so gVisor Systrap avoids thousands of 4 KiB minor page faults and temporary token-list allocations.",
        "Carry trailing partial-digit bytes across chunk boundaries in a scalar accumulator (`val = val * 10 + (b - 48)`) and flush strictly on ASCII whitespace bytes (<= 32).",
        "mmap on large stdin streams under Systrap|calling bytes.split() over entire multi-megabyte input buffer",
        14,
    ),
];

fn split_pipe(s: &str) -> Vec<String> {
    s.split('|').map(str::to_owned).collect()
}

fn builtin_micro_kernel_cards() -> Vec<MicroKernelCard> {
    let ts = "2026-01-01T00:00:00Z";
    BUILTIN_SPECS
        .iter()
        .map(
            |&(card_id, title, tags, triggers, speedup, avoids, spec, anti, max_local_slots)| {
                MicroKernelCard {
                    card_id: card_id.to_owned(),
                    title: title.to_owned(),
                    language: "python".to_owned(),
                    problem_tags: split_pipe(tags),
                    triggers: split_pipe(triggers),
                    speedup_hint: speedup.to_owned(),
                    avoids_overhead: avoids.to_owned(),
                    inline_invariant_spec: spec.to_owned(),
                    forbidden_antipatterns: split_pipe(anti),
                    max_local_slots,
                    verified_count: 1,
                    source_run_id: None,
                    updated_at: ts.to_owned(),
                }
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use uuid::Uuid;

    use super::*;

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            if self.0.exists()
                && let Err(err) = fs::remove_dir_all(&self.0)
            {
                eprintln!("tempdir cleanup failed for {}: {err}", self.0.display());
            }
        }
    }

    fn make_temp_dir(prefix: &str) -> TempDirGuard {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::now_v7().simple()));
        fs::create_dir_all(&dir).expect("create tempdir");
        TempDirGuard(dir)
    }

    #[test]
    fn seeding_is_idempotent_and_persists_across_reopen() {
        let dir = make_temp_dir("evolve-global-kb");
        let db_path = dir.0.join("nested").join("global_primitives.db");

        {
            let store = GlobalPrimitiveStore::open_at(&db_path).expect("open store");
            let first = store.seed_builtin_cards().expect("seed builtins");
            assert_eq!(first, 13);
            let second = store.seed_builtin_cards().expect("re-seed idempotent");
            assert_eq!(second, 0);

            store
                .record_card_verified("wheel_pigeonhole_gcd_gate")
                .expect("increment verified count");

            let custom = MicroKernelCard {
                card_id: "custom_simd_popcount".to_owned(),
                title: "Custom Bitmask Popcount Kernel".to_owned(),
                language: "python".to_owned(),
                problem_tags: vec!["bitmask".to_owned(), "popcount".to_owned()],
                triggers: vec!["bit_count".to_owned()],
                speedup_hint: "Use int.bit_count() inline.".to_owned(),
                avoids_overhead: "Avoids bin(x).count('1') string allocation.".to_owned(),
                inline_invariant_spec: "Integer mask >= 0.".to_owned(),
                forbidden_antipatterns: vec!["bin(x).count('1')".to_owned()],
                max_local_slots: 8,
                verified_count: 3,
                source_run_id: Some("run-alpha".to_owned()),
                updated_at: String::new(),
            };
            store.upsert_card(&custom).expect("upsert custom card");
        }

        // Reopen DB from disk and verify persistence & idempotency.
        let reopened = GlobalPrimitiveStore::open_at(&db_path).expect("reopen store");
        assert_eq!(reopened.seed_builtin_cards().expect("re-seed"), 0);

        let gcd_card = reopened
            .get_card("wheel_pigeonhole_gcd_gate")
            .expect("get gcd card")
            .expect("gcd card exists");
        assert_eq!(gcd_card.verified_count, 2);

        let custom_card = reopened
            .get_card("custom_simd_popcount")
            .expect("get custom card")
            .expect("custom card exists");
        assert_eq!(custom_card.verified_count, 3);
        assert_eq!(custom_card.source_run_id.as_deref(), Some("run-alpha"));
    }

    #[test]
    fn keyword_matching_retrieves_expected_micro_kernels() {
        let dir = make_temp_dir("evolve-global-kb-query");
        let db_path = dir.0.join("global_primitives.db");
        let store = GlobalPrimitiveStore::open_at(&db_path).expect("open store");
        store.seed_builtin_cards().expect("seed builtins");

        let subset_hits = store
            .query_matching(&["subset-sum".to_owned(), "gcd".to_owned()], "python", 4)
            .expect("query subset-sum gcd");
        let subset_ids: Vec<&str> = subset_hits.iter().map(|c| c.card_id.as_str()).collect();
        assert!(subset_ids.contains(&"wheel_pigeonhole_gcd_gate"));
        assert!(subset_ids.contains(&"bigint_bitboard_bidir_bfs"));
        assert_eq!(subset_ids[0], "wheel_pigeonhole_gcd_gate");

        let gf2_hits = store
            .query_matching(&["lights-out".to_owned(), "gf2".to_owned()], "python", 2)
            .expect("query lights-out gf2");
        assert!(!gf2_hits.is_empty());
        assert_eq!(gf2_hits[0].card_id, "light_chasing_boundary_gf2");
    }

    #[test]
    fn expanded_atlas_matches_ksubset_gf2_kernelization_and_systrap() {
        let dir = make_temp_dir("evolve-global-kb-atlas");
        let db_path = dir.0.join("global_primitives.db");
        let store = GlobalPrimitiveStore::open_at(&db_path).expect("open store");
        assert_eq!(store.seed_builtin_cards().expect("seed atlas"), 13);

        let ksubset_hits = store
            .query_matching(&["k-subset-sum".to_owned(), "ntt".to_owned()], "python", 4)
            .expect("query k-subset-sum ntt");
        assert_eq!(ksubset_hits[0].card_id, "ksubset_bivariate_ntt_poly");

        let pisinger_hits = store
            .query_matching(
                &["k-subset-sum".to_owned(), "pisinger".to_owned()],
                "python",
                2,
            )
            .expect("query pisinger");
        assert_eq!(pisinger_hits[0].card_id, "ksubset_pisinger_balanced_core");

        let four_rus_hits = store
            .query_matching(&["gf2".to_owned(), "four-russians".to_owned()], "python", 2)
            .expect("query four russians");
        assert_eq!(four_rus_hits[0].card_id, "gf2_four_russians_row_chasing");

        let dom_hits = store
            .query_matching(
                &["sparse-graph".to_owned(), "dominance".to_owned()],
                "python",
                2,
            )
            .expect("query dominance kernelization");
        assert_eq!(dom_hits[0].card_id, "sparse_graph_dominance_kernelization");

        let systrap_hits = store
            .query_matching(&["systrap".to_owned(), "fstat".to_owned()], "python", 2)
            .expect("query systrap fstat");
        assert_eq!(
            systrap_hits[0].card_id,
            "gvisor_systrap_fstat_chunked_scanner"
        );
    }
}
