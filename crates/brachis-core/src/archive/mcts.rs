//! MCTS-AHD search tree with incremental Max-Backup, virtual visits, progressive widening,
//! normalized UCT with linear lambda decay, and O(1) candidate thought lookup.
//!
//! Ported from `references/llm4ad-next/src/llm4ad/orchestrator/{mcts_tree.py,mcts_ahd.py}`.

use serde::{Deserialize, Serialize};

use crate::archive::FastMap;
use crate::model::CandidateId;

fn neg_inf() -> f64 {
    f64::NEG_INFINITY
}

mod f64_or_neg_inf {
    use serde::{Deserialize, Deserializer, Serializer};

    /// Serializes finite values as numbers and non-finite sentinels (such as `NEG_INFINITY`) as `null`.
    pub(super) fn serialize<S: Serializer>(val: &f64, ser: S) -> Result<S::Ok, S::Error> {
        if val.is_finite() {
            ser.serialize_f64(*val)
        } else {
            ser.serialize_none()
        }
    }

    /// Deserializes JSON numbers directly and maps `null` back to `f64::NEG_INFINITY`.
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(de)?.unwrap_or(f64::NEG_INFINITY))
    }
}

/// Arena-allocated node inside [`MctsTree`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MctsNode {
    pub id: usize,
    pub candidate_id: Option<CandidateId>,
    pub algorithm_desc: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub subtree: Vec<usize>,
    pub depth: usize,
    #[serde(default = "neg_inf", with = "f64_or_neg_inf")]
    pub q: f64,
    #[serde(default = "neg_inf", with = "f64_or_neg_inf")]
    pub best_child_q: f64,
    pub visits: usize,
    pub virtual_visits: usize,
}

impl MctsNode {
    /// Total visits including async virtual visits.
    #[inline]
    pub const fn effective_visits(&self) -> usize {
        self.visits.saturating_add(self.virtual_visits)
    }
}

/// Send+Sync arena-backed Monte Carlo search tree for heuristic design.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MctsTree {
    nodes: Vec<MctsNode>,
    alpha: f64,
    lambda_0: f64,
    max_depth: usize,
    discount_factor: f64,
    epsilon: f64,
    q_min: f64,
    q_max: f64,
    #[serde(default)]
    candidate_to_node: FastMap<CandidateId, usize>,
}

impl MctsTree {
    /// Initializes an MCTS-AHD tree with a synthetic root node at index `0`.
    #[must_use]
    pub fn new(alpha: f64, lambda_0: f64, max_depth: usize) -> Self {
        let root = MctsNode {
            id: 0,
            candidate_id: None,
            algorithm_desc: "Root".to_owned(),
            parent: None,
            children: Vec::new(),
            subtree: Vec::new(),
            depth: 0,
            q: 0.0,
            best_child_q: f64::NEG_INFINITY,
            visits: 0,
            virtual_visits: 0,
        };
        Self {
            nodes: vec![root],
            alpha,
            lambda_0,
            max_depth,
            discount_factor: 1.0,
            epsilon: 1e-10,
            q_min: 0.0,
            q_max: -10_000.0,
            candidate_to_node: FastMap::default(),
        }
    }

    /// Returns all arena-allocated tree nodes (index `0` is the synthetic root).
    #[must_use]
    pub fn nodes(&self) -> &[MctsNode] {
        &self.nodes
    }

    /// Returns the node at arena index `node_id`, if present.
    #[must_use]
    pub fn node(&self, node_id: usize) -> Option<&MctsNode> {
        self.nodes.get(node_id)
    }

    /// Returns the progressive widening exponent `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns the initial UCT exploration coefficient `lambda_0`.
    #[must_use]
    pub const fn lambda_0(&self) -> f64 {
        self.lambda_0
    }

    /// Returns the maximum permitted tree depth.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Returns the Max-Backup discount factor.
    #[must_use]
    pub const fn discount_factor(&self) -> f64 {
        self.discount_factor
    }

    /// Returns the numerical stability epsilon used when normalizing UCT.
    #[must_use]
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the observed minimum backpropagated Q-value.
    #[must_use]
    pub const fn q_min(&self) -> f64 {
        self.q_min
    }

    /// Returns the observed maximum backpropagated Q-value.
    #[must_use]
    pub const fn q_max(&self) -> f64 {
        self.q_max
    }

    /// Returns the number of non-root nodes.
    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }

    /// Looks up the arena node ID associated with `candidate_id`, if present.
    #[inline]
    #[must_use]
    pub fn node_id_for_candidate(&self, cid: CandidateId) -> Option<usize> {
        self.candidate_to_node.get(&cid).copied()
    }

    /// Rebuilds the `candidate_to_node` index after deserialization from SQLite/JSON.
    pub fn rebuild_index(&mut self) {
        self.candidate_to_node.clear();
        for node in &self.nodes {
            if let Some(cid) = node.candidate_id {
                self.candidate_to_node.insert(cid, node.id);
            }
        }
    }

    /// Updates the thought description for `candidate_id` (MCTS-AHD `ThoughtAlign`).
    pub fn update_thought(&mut self, cid: CandidateId, thought: &str) -> bool {
        let Some(&nid) = self.candidate_to_node.get(&cid) else {
            return false;
        };
        let Some(node) = self.nodes.get_mut(nid) else {
            return false;
        };
        node.algorithm_desc.clear();
        node.algorithm_desc.push_str(thought);
        true
    }

    /// Adds a child node under `parent_id` with initial `visits = 1` and returns its node ID.
    pub fn add_child(
        &mut self,
        parent_id: usize,
        cid: CandidateId,
        desc: impl Into<String>,
        q: f64,
    ) -> usize {
        let (id, depth) = (self.nodes.len(), self.nodes[parent_id].depth + 1);
        self.nodes.push(MctsNode {
            id,
            candidate_id: Some(cid),
            algorithm_desc: desc.into(),
            parent: Some(parent_id),
            children: Vec::new(),
            subtree: Vec::new(),
            depth,
            q,
            best_child_q: f64::NEG_INFINITY,
            visits: 1,
            virtual_visits: 0,
        });
        self.nodes[parent_id].children.push(id);
        self.candidate_to_node.insert(cid, id);
        id
    }

    fn shift_virtual(&mut self, mut nid: usize, add: bool) {
        while let Some(node) = self.nodes.get_mut(nid) {
            node.virtual_visits = if add {
                node.virtual_visits + 1
            } else {
                node.virtual_visits.saturating_sub(1)
            };
            let Some(p) = node.parent else { break };
            nid = p;
        }
    }

    /// Reserves a virtual visit along the path from `node_id` to the root.
    pub fn add_virtual_visit(&mut self, node_id: usize) {
        self.shift_virtual(node_id, true);
    }
    /// Releases a previously reserved virtual visit along the path from `node_id` to the root.
    pub fn release_virtual_visit(&mut self, node_id: usize) {
        self.shift_virtual(node_id, false);
    }

    /// Progressive widening test: `max(1, floor(N(n)^alpha)) > |children(n)|`.
    #[inline]
    pub fn progressive_widening_allows(&self, node_id: usize) -> bool {
        let node = &self.nodes[node_id];
        if node.depth >= self.max_depth {
            return false;
        }
        if node.children.is_empty() {
            return true;
        }
        let n = node.effective_visits() as f64;
        let p = if self.alpha == 0.5 {
            n.sqrt()
        } else {
            n.powf(self.alpha)
        };
        (p.floor() as usize).max(1) > node.children.len()
    }

    /// Backpropagates `node_id`'s value to the root via incremental Max-Backup.
    pub fn backpropagate(&mut self, node_id: usize) {
        let mut child_q = self.nodes[node_id].q;
        let mut prop = child_q.is_finite();
        if prop {
            self.q_min = self.q_min.min(child_q);
            self.q_max = self.q_max.max(child_q);
        }
        let (d, mut rescan, mut parent) = (self.discount_factor, false, self.nodes[node_id].parent);
        while let Some(pid) = parent {
            let max_q = (prop && rescan).then(|| {
                self.nodes[pid]
                    .children
                    .iter()
                    .map(|&c| self.nodes[c].q)
                    .fold(f64::NEG_INFINITY, f64::max)
            });
            let p = &mut self.nodes[pid];
            if prop {
                if let Some(best) = max_q {
                    p.best_child_q = best;
                    rescan = false;
                } else if child_q > p.best_child_q {
                    p.best_child_q = child_q;
                }
                if p.best_child_q.is_finite() {
                    let old_q = p.q;
                    p.q = if d == 1.0 {
                        p.best_child_q
                    } else {
                        old_q * (1.0 - d) + p.best_child_q * d
                    };
                    if d == 1.0 && p.q == old_q {
                        prop = false;
                    } else {
                        rescan = d == 1.0 && p.q < old_q;
                        child_q = p.q;
                    }
                }
            }
            p.visits += 1;
            if p.parent == Some(0) {
                p.subtree.push(node_id);
            }
            parent = p.parent;
        }
    }

    #[inline]
    fn uct_params(&self, parent_visits: usize, eval_remain: f64) -> (f64, f64, f64) {
        let span = self.q_max - self.q_min;
        let denom = if span != 0.0 && span.is_finite() {
            span
        } else {
            self.epsilon
        };
        (
            self.lambda_0 * eval_remain.clamp(0.0, 1.0) * (parent_visits as f64 + 1.0).ln().sqrt(),
            1.0 / denom,
            self.q_min,
        )
    }

    #[inline]
    fn child_uct(&self, node: &MctsNode, explore_sqrt_ln: f64, inv_denom: f64, q_min: f64) -> f64 {
        let nv = node.effective_visits();
        let nd = if nv > 0 { nv as f64 } else { self.epsilon };
        (node.q - q_min) * inv_denom + explore_sqrt_ln / nd.sqrt()
    }

    /// Normalized UCT score with linear lambda decay.
    pub fn uct(&self, node_id: usize, eval_remain: f64) -> f64 {
        let node = &self.nodes[node_id];
        let pv = node
            .parent
            .map_or(1, |pid| self.nodes[pid].effective_visits());
        let (e, inv_d, qmin) = self.uct_params(pv, eval_remain);
        self.child_uct(node, e, inv_d, qmin)
    }

    /// Walks from root selecting children by UCT until reaching a leaf, `max_depth`, or widenable node.
    pub fn select_node(&self, eval_remain: f64) -> usize {
        let mut cur = 0usize;
        while !self.nodes[cur].children.is_empty() && self.nodes[cur].depth < self.max_depth {
            if cur != 0 && self.progressive_widening_allows(cur) {
                break;
            }
            let (e, inv_d, qmin) = self.uct_params(self.nodes[cur].effective_visits(), eval_remain);
            let (mut best_id, mut best_s) = (self.nodes[cur].children[0], f64::NEG_INFINITY);
            for &cid in &self.nodes[cur].children {
                let s = self.child_uct(&self.nodes[cid], e, inv_d, qmin);
                if s.total_cmp(&best_s).is_gt() {
                    best_s = s;
                    best_id = cid;
                }
            }
            cur = best_id;
        }
        cur
    }

    /// Returns candidate lineage path from `node_id` up to (excluding) the root for `s1`.
    pub fn path_to_root(&self, node_id: usize) -> Vec<CandidateId> {
        let (mut path, mut cur) = (Vec::new(), Some(node_id));
        while let Some(idx) = cur {
            if let Some(cid) = self.nodes[idx].candidate_id {
                path.push(cid);
            }
            cur = self.nodes[idx].parent;
        }
        path
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_backup_and_uct_decay_match_upstream() {
        let mut tree = MctsTree::new(0.5, 1.0, 5);
        let (c1, c2) = (CandidateId::new(), CandidateId::new());
        let n1 = tree.add_child(0, c1, "child1", 2.0);
        tree.backpropagate(n1);
        let n2 = tree.add_child(n1, c2, "child2", 5.0);
        tree.backpropagate(n2);
        assert!((tree.nodes[n1].q - 5.0).abs() < 1e-12);
        assert!((tree.nodes[0].q - 5.0).abs() < 1e-12);
        assert_eq!(tree.nodes[n1].subtree, vec![n2]);
        assert!(tree.update_thought(c2, "refined thought"));
        assert_eq!(tree.nodes[n2].algorithm_desc, "refined thought");
        let before = tree.uct(n1, 1.0);
        tree.add_virtual_visit(n1);
        assert!(tree.uct(n1, 1.0) < before);
        tree.release_virtual_visit(n1);
        assert!((tree.uct(n1, 1.0) - before).abs() < 1e-12);
        assert!(tree.uct(n1, 1.0) > tree.uct(n1, 0.0));
        assert_eq!(tree.path_to_root(n2), vec![c2, c1]);
    }

    #[test]
    fn progressive_widening_controls_expansion() {
        let mut tree = MctsTree::new(0.5, 1.0, 5);
        let n1 = tree.add_child(0, CandidateId::new(), "c1", 1.0);
        assert!(tree.progressive_widening_allows(n1));
        let _ = tree.add_child(n1, CandidateId::new(), "c2", 1.0);
        assert!(!tree.progressive_widening_allows(n1));
        tree.nodes[n1].visits = 4;
        assert!(tree.progressive_widening_allows(n1));
        let _ = tree.add_child(n1, CandidateId::new(), "c3", 1.0);
        assert!(!tree.progressive_widening_allows(n1));
        tree.nodes[n1].visits = 9;
        assert!(tree.progressive_widening_allows(n1));
    }

    #[test]
    fn serde_round_trip_handles_neg_infinity_and_legacy_null() {
        let mut tree = MctsTree::new(0.5, 1.0, 5);
        let cid = CandidateId::new();
        let nid = tree.add_child(0, cid, "unvisited", f64::NEG_INFINITY);
        assert!(tree.nodes[0].best_child_q.is_infinite());
        assert!(tree.nodes[nid].best_child_q.is_infinite());
        assert!(tree.nodes[nid].q.is_infinite());

        let json = serde_json::to_value(&tree).expect("serialize MctsTree");
        assert!(json["nodes"][0]["best_child_q"].is_null());
        assert!(json["nodes"][nid]["q"].is_null());

        let mut restored: MctsTree = serde_json::from_value(json).expect("deserialize legacy null");
        restored.rebuild_index();
        assert_eq!(restored.nodes[0].best_child_q, f64::NEG_INFINITY);
        assert_eq!(restored.nodes[nid].best_child_q, f64::NEG_INFINITY);
        assert_eq!(restored.nodes[nid].q, f64::NEG_INFINITY);
        assert_eq!(restored.node_id_for_candidate(cid), Some(nid));
        assert!(restored.update_thought(cid, "aligned thought"));
        assert_eq!(restored.nodes[nid].algorithm_desc, "aligned thought");
    }
}
