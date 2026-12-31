//! Git worktree DAG workspace store implementing [`WorkspaceStore`] via `git` CLI.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use async_trait::async_trait;
use chrono::Utc;
use similar::TextDiff;

use crate::error::{BrachisError, Result};
use crate::model::{
    CandidateId, CommitMeta, DiffReport, GitOid, Proposal, RunId, SandboxHandle, ScopePolicy,
};
use crate::storage::blobs::sanitize_segment;
use crate::traits::{GitOidRef, WorkspaceStore};

/// Ref namespace under which every candidate commit DAG node is persisted.
pub const CANDIDATE_REF_PREFIX: &str = "refs/evo/candidates/";
/// Strict-ratchet ref pointing to the current accepted best commit.
pub const ACCEPTED_REF: &str = "refs/evo/accepted";

/// Configuration for [`GitWorktreeStore`].
#[derive(Debug, Clone)]
pub struct GitWorktreeConfig {
    pub repo_dir: PathBuf,
    pub worktrees_dir: PathBuf,
    pub target_file: Option<PathBuf>,
    pub strict_empty_scope: bool,
}

impl GitWorktreeConfig {
    /// Creates a config rooted at `repo_dir` storing worktrees under `<state_dir>/worktrees`.
    #[must_use]
    pub fn new(repo_dir: impl Into<PathBuf>, state_dir: impl AsRef<Path>) -> Self {
        Self {
            repo_dir: repo_dir.into(),
            worktrees_dir: state_dir.as_ref().join("worktrees"),
            target_file: None,
            strict_empty_scope: false,
        }
    }
}

/// Manages isolated git worktrees, scope checks, candidate DAG refs, and the accepted ratchet.
#[derive(Debug, Clone)]
pub struct GitWorktreeStore {
    config: GitWorktreeConfig,
}

impl GitWorktreeStore {
    /// Creates a new [`GitWorktreeStore`] from the given workspace configuration.
    #[must_use]
    pub fn new(config: GitWorktreeConfig) -> Self {
        Self { config }
    }
    /// Returns the root path of the source git repository.
    #[must_use]
    pub fn repo_dir(&self) -> &Path {
        &self.config.repo_dir
    }
    /// Returns the directory under which isolated candidate worktrees are created.
    #[must_use]
    pub fn worktrees_dir(&self) -> &Path {
        &self.config.worktrees_dir
    }

    /// Resolves `HEAD` to its full commit SHA.
    pub fn head_oid(&self) -> Result<GitOid> {
        Ok(GitOid::new(
            self.git(&self.config.repo_dir, &["rev-parse", "--verify", "HEAD"])?
                .trim(),
        ))
    }

    /// Returns the commit currently pointed to by `refs/evo/accepted`, if initialized.
    pub fn accepted_oid(&self) -> Result<Option<GitOid>> {
        let (code, out, _) = self.git_raw(
            &self.config.repo_dir,
            &["rev-parse", "--verify", ACCEPTED_REF],
        )?;
        Ok((code == 0).then(|| GitOid::new(out.trim())))
    }

    /// Ensures `refs/evo/accepted` exists (initializing it to `HEAD` on first run).
    pub fn ensure_accepted_ref(&self) -> Result<GitOid> {
        if let Some(oid) = self.accepted_oid()? {
            return Ok(oid);
        }
        let head = self.head_oid()?;
        self.git(
            &self.config.repo_dir,
            &["update-ref", ACCEPTED_REF, head.as_str()],
        )?;
        Ok(head)
    }

    /// Computes the physical per-branch worktree directory `<state_dir>/runs/<run_id>/branches/b<idx>`.
    #[must_use]
    pub fn branch_worktree_path(&self, run_id: &RunId, branch_index: usize) -> PathBuf {
        let state_root = self
            .config
            .worktrees_dir
            .parent()
            .unwrap_or(&self.config.worktrees_dir);
        state_root
            .join("runs")
            .join(sanitize_segment(run_id.as_str()))
            .join("branches")
            .join(format!("b{branch_index}"))
    }

    /// Checks out or refreshes a persistent physical per-branch git worktree at
    /// `<state_dir>/runs/<run_id>/branches/b<branch_index>`.
    pub fn checkout_branch_worktree(
        &self,
        run_id: &RunId,
        branch_index: usize,
        base_oid: &GitOidRef,
        reset_to_base: bool,
    ) -> Result<SandboxHandle> {
        let wt_path = self.branch_worktree_path(run_id, branch_index);
        if let Some(parent) = wt_path.parent() {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        let base = match base_oid {
            GitOidRef::Head => self.head_oid()?,
            GitOidRef::Oid(oid) => oid.clone(),
        };
        let branch_name = format!("evo/{}/b{branch_index}", sanitize_segment(run_id.as_str()));
        let mut healthy_existing = false;
        if wt_path.join(".git").exists() {
            healthy_existing = self.is_healthy_branch_worktree(&wt_path, base.as_str());
            if !healthy_existing {
                tracing::warn!(
                    path = %wt_path.display(),
                    "detected stale or foreign branch worktree; pruning and recreating cleanly"
                );
                if let Err(err) = self.git(&self.config.repo_dir, &["worktree", "prune"]) {
                    tracing::debug!(error = %err, "git worktree prune returned non-zero");
                }
                if let Err(err) = self.discard_worktree_path(&wt_path) {
                    tracing::warn!(path = %wt_path.display(), error = %err, "failed removing unhealthy branch worktree");
                }
            }
        }
        if healthy_existing {
            if reset_to_base {
                self.git(&wt_path, &["reset", "--hard"])?;
                self.git(&wt_path, &["clean", "-fd"])?;
                self.git(
                    &wt_path,
                    &["checkout", "--force", "--detach", base.as_str()],
                )?;
            }
        } else {
            if wt_path.exists()
                && let Err(err) = self.discard_worktree_path(&wt_path)
            {
                tracing::warn!(path = %wt_path.display(), error = %err, "cleaning stale branch directory");
            }
            if let Err(err) = self.git(&self.config.repo_dir, &["worktree", "prune"]) {
                tracing::debug!(error = %err, "git worktree prune before add returned non-zero");
            }
            let wt_str = wt_path.to_string_lossy();
            self.git(
                &self.config.repo_dir,
                &["worktree", "add", "--detach", &wt_str, base.as_str()],
            )?;
        }
        Ok(SandboxHandle {
            id: format!(
                "branch-{}-b{branch_index}",
                sanitize_segment(run_id.as_str())
            ),
            worktree_path: wt_path,
            branch: Some(branch_name),
            base_oid: base,
            created_at: Utc::now(),
        })
    }

    /// Checks whether an existing branch worktree belongs to `self.config.repo_dir` and can read `base_oid`.
    fn is_healthy_branch_worktree(&self, wt_path: &Path, base_oid: &str) -> bool {
        let Ok((code_common, common_out, _)) = self.git_raw(
            wt_path,
            &["rev-parse", "--path-format=absolute", "--git-common-dir"],
        ) else {
            return false;
        };
        if code_common != 0 {
            return false;
        }
        let Ok((code_repo, repo_out, _)) = self.git_raw(
            &self.config.repo_dir,
            &["rev-parse", "--path-format=absolute", "--git-common-dir"],
        ) else {
            return false;
        };
        if code_repo != 0 {
            return false;
        }
        let wt_common = fs::canonicalize(common_out.trim())
            .unwrap_or_else(|_| PathBuf::from(common_out.trim()));
        let repo_common =
            fs::canonicalize(repo_out.trim()).unwrap_or_else(|_| PathBuf::from(repo_out.trim()));
        if wt_common != repo_common {
            return false;
        }
        matches!(
            self.git_raw(wt_path, &["cat-file", "-e", base_oid]),
            Ok((0, _, _))
        )
    }

    /// Writes candidate file contents into a checked-out branch worktree directory.
    pub fn sync_files_into_worktree(
        &self,
        wt_path: &Path,
        candidate_files: &BTreeMap<String, String>,
        fallback_code: Option<&str>,
        target_file: Option<&Path>,
    ) -> Result<()> {
        if !candidate_files.is_empty() {
            for (rel_str, content) in candidate_files {
                let rel = Path::new(rel_str);
                if rel_str.is_empty()
                    || rel.is_absolute()
                    || rel.components().any(|c| {
                        matches!(
                            c,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    })
                {
                    return Err(BrachisError::Validation(format!(
                        "candidate_file escapes branch worktree: {rel_str}"
                    )));
                }
                let dest = wt_path.join(rel);
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
                }
                fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
            }
        } else if let (Some(code), Some(rel)) = (
            fallback_code,
            target_file.or(self.config.target_file.as_deref()),
        ) {
            if rel.is_absolute()
                || rel.components().any(|c| {
                    matches!(
                        c,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    )
                })
            {
                return Err(BrachisError::Validation(format!(
                    "target_file escapes branch worktree: {}",
                    rel.display()
                )));
            }
            let dest = wt_path.join(rel);
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
            }
            fs::write(&dest, code).map_err(|e| BrachisError::io_path(&dest, e))?;
        }
        Ok(())
    }

    /// Creates an isolated detached git worktree rooted at `base_oid`.
    pub fn create_worktree(
        &self,
        candidate_id: CandidateId,
        base_oid: &GitOidRef,
    ) -> Result<SandboxHandle> {
        fs::create_dir_all(&self.config.worktrees_dir)
            .map_err(|e| BrachisError::io_path(&self.config.worktrees_dir, e))?;
        let base = match base_oid {
            GitOidRef::Head => self.head_oid()?,
            GitOidRef::Oid(oid) => oid.clone(),
        };
        let handle_id = format!("{candidate_id}-{}", uuid::Uuid::now_v7().simple());
        let wt_path = self.config.worktrees_dir.join(sanitize_segment(&handle_id));
        if wt_path.exists()
            && let Err(err) = self.discard_worktree_path(&wt_path)
        {
            tracing::warn!(path = %wt_path.display(), error = %err, "failed removing stale worktree before recreate");
        }
        let wt_str = wt_path.to_string_lossy();
        self.git(
            &self.config.repo_dir,
            &["worktree", "add", "--detach", &wt_str, base.as_str()],
        )?;
        Ok(SandboxHandle {
            id: handle_id,
            worktree_path: wt_path,
            branch: None,
            base_oid: base,
            created_at: Utc::now(),
        })
    }

    /// Checks changed files inside `worktree_path` against `policy` and returns a [`DiffReport`].
    pub fn verify_scope(
        &self,
        worktree_path: &Path,
        base_oid: &GitOid,
        policy: &ScopePolicy,
    ) -> Result<DiffReport> {
        let changed = self.changed_files_in_worktree(worktree_path, base_oid)?;
        let outside = check_scope_violations(&changed, policy, self.config.strict_empty_scope);
        let (mut unified_diff, mut added_lines, mut removed_lines) =
            (String::new(), 0usize, 0usize);

        for rel in &changed {
            let old_text = self
                .show_file_at_commit(worktree_path, base_oid, rel)
                .unwrap_or_default();
            let new_path = worktree_path.join(rel);
            let new_text = if new_path.is_file() {
                fs::read_to_string(&new_path).unwrap_or_default()
            } else {
                String::new()
            };
            let diff = TextDiff::from_lines(&old_text, &new_text);
            for ch in diff.iter_all_changes() {
                match ch.tag() {
                    similar::ChangeTag::Insert => added_lines += 1,
                    similar::ChangeTag::Delete => removed_lines += 1,
                    similar::ChangeTag::Equal => {}
                }
            }
            unified_diff.push_str(
                &diff
                    .unified_diff()
                    .context_radius(3)
                    .header(&format!("a/{rel}"), &format!("b/{rel}"))
                    .to_string(),
            );
        }

        Ok(DiffReport {
            added_lines,
            removed_lines,
            changed_files: changed,
            unified_diff,
            outside_scope_paths: outside,
            blocks_intact: true,
        })
    }

    /// Commits changes in `handle.worktree_path` and stores a DAG ref at `refs/evo/candidates/<id>`.
    pub fn commit_candidate(&self, handle: &SandboxHandle, meta: &CommitMeta) -> Result<GitOid> {
        self.git(&handle.worktree_path, &["add", "-A"])?;
        let status = self.git(&handle.worktree_path, &["status", "--porcelain"])?;
        if !status.trim().is_empty() {
            let mut msg = meta.message.trim().to_owned();
            if msg.is_empty() {
                msg = format!("evolve candidate iter {}", meta.iteration);
            }
            if let Some(score) = meta.score {
                msg.push_str(&format!("\n\nScore: {score:.6}"));
            }
            msg.push_str(&format!("\nRun-Id: {}", meta.run_id));
            if let Some(cid) = meta.candidate_id {
                msg.push_str(&format!("\nCandidate-Id: {cid}"));
            }
            if let Some(iid) = meta.island_id {
                msg.push_str(&format!("\nIsland-Id: {}", iid.index()));
            }
            self.git(
                &handle.worktree_path,
                &[
                    "-c",
                    "user.name=Brachis",
                    "-c",
                    "user.email=Brachis@local",
                    "commit",
                    "--no-verify",
                    "-m",
                    &msg,
                ],
            )?;
        }
        let oid = GitOid::new(
            self.git(&handle.worktree_path, &["rev-parse", "--verify", "HEAD"])?
                .trim(),
        );
        if let Some(cid) = meta.candidate_id {
            let ref_name = format!("{CANDIDATE_REF_PREFIX}{cid}");
            self.git(
                &self.config.repo_dir,
                &["update-ref", &ref_name, oid.as_str()],
            )?;
        }
        Ok(oid)
    }

    /// Strict ratchet promoting `refs/evo/accepted` to `candidate_oid` (CAS when `expected_prev` is `Some`).
    pub fn promote_accepted(
        &self,
        candidate_oid: &GitOid,
        expected_prev: Option<&GitOid>,
    ) -> Result<GitOid> {
        self.git(
            &self.config.repo_dir,
            &[
                "cat-file",
                "-e",
                &format!("{}^{{commit}}", candidate_oid.as_str()),
            ],
        )?;
        match expected_prev {
            Some(prev) => self.git(
                &self.config.repo_dir,
                &[
                    "update-ref",
                    ACCEPTED_REF,
                    candidate_oid.as_str(),
                    prev.as_str(),
                ],
            )?,
            None => self.git(
                &self.config.repo_dir,
                &["update-ref", ACCEPTED_REF, candidate_oid.as_str()],
            )?,
        };
        Ok(candidate_oid.clone())
    }

    /// Removes a worktree created by [`Self::create_worktree`].
    pub fn discard_worktree(&self, handle: &SandboxHandle) -> Result<()> {
        self.discard_worktree_path(&handle.worktree_path)
    }

    fn discard_worktree_path(&self, wt_path: &Path) -> Result<()> {
        if wt_path.exists() {
            let wt_str = wt_path.to_string_lossy();
            let (code, _, stderr) = self.git_raw(
                &self.config.repo_dir,
                &["worktree", "remove", "--force", &wt_str],
            )?;
            if code != 0 {
                if let Err(err) = fs::remove_dir_all(wt_path) {
                    tracing::warn!(path = %wt_path.display(), error = %err, "fallback remove_dir_all failed");
                }
                if let Err(err) = self.git_raw(&self.config.repo_dir, &["worktree", "prune"]) {
                    tracing::warn!(error = %err, "git worktree prune failed after fallback cleanup");
                }
                if wt_path.exists() {
                    return Err(BrachisError::Git(format!(
                        "failed to remove worktree {}: {stderr}",
                        wt_path.display()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Prunes stale git worktree records and orphaned subdirectories under `worktrees_dir`.
    pub fn prune(&self) -> Result<usize> {
        self.git(&self.config.repo_dir, &["worktree", "prune"])?;
        let active: BTreeSet<PathBuf> = self
            .git(&self.config.repo_dir, &["worktree", "list", "--porcelain"])?
            .lines()
            .filter_map(|l| l.strip_prefix("worktree "))
            .map(|p| fs::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p)))
            .collect();
        let mut removed = 0usize;
        if self.config.worktrees_dir.is_dir() {
            for entry in fs::read_dir(&self.config.worktrees_dir)
                .map_err(|e| BrachisError::io_path(&self.config.worktrees_dir, e))?
            {
                let path = entry
                    .map_err(|e| BrachisError::io_path(&self.config.worktrees_dir, e))?
                    .path();
                if path.is_dir()
                    && !active.contains(&fs::canonicalize(&path).unwrap_or_else(|_| path.clone()))
                {
                    fs::remove_dir_all(&path).map_err(|e| BrachisError::io_path(&path, e))?;
                    removed += 1;
                }
            }
        }
        Ok(removed)
    }

    /// Lists all `refs/evo/candidates/*` entries as `(candidate_id_str, oid)`.
    pub fn list_candidate_refs(&self) -> Result<Vec<(String, GitOid)>> {
        let out = self.git(
            &self.config.repo_dir,
            &[
                "for-each-ref",
                "--format=%(refname) %(objectname)",
                CANDIDATE_REF_PREFIX,
            ],
        )?;
        Ok(out
            .lines()
            .filter_map(|l| l.split_once(' '))
            .map(|(name, oid)| {
                (
                    name.strip_prefix(CANDIDATE_REF_PREFIX)
                        .unwrap_or(name)
                        .to_owned(),
                    GitOid::new(oid),
                )
            })
            .collect())
    }

    fn resolve_target_file(
        &self,
        worktree_path: &Path,
        proposal: &Proposal,
    ) -> Result<Option<PathBuf>> {
        let Some(rel) = proposal
            .effective_target_file()
            .map(PathBuf::from)
            .or_else(|| self.config.target_file.clone())
        else {
            return Ok(None);
        };
        if rel.is_absolute()
            || rel.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(BrachisError::Validation(format!(
                "target_file escapes worktree: {}",
                rel.display()
            )));
        }
        let dest = worktree_path.join(&rel);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
        }
        Ok(Some(dest))
    }

    fn changed_files_in_worktree(
        &self,
        worktree_path: &Path,
        base_oid: &GitOid,
    ) -> Result<Vec<String>> {
        let mut files = BTreeSet::new();
        for line in self
            .git(worktree_path, &["diff", "--name-only", base_oid.as_str()])?
            .lines()
        {
            let t = line.trim();
            if !t.is_empty() {
                files.insert(normalize_rel(t));
            }
        }
        for line in self.git(worktree_path, &["status", "--porcelain"])?.lines() {
            if line.len() < 4 {
                continue;
            }
            let part = &line[3..];
            for seg in part.split(" -> ") {
                let t = seg.trim();
                if !t.is_empty() {
                    files.insert(normalize_rel(t));
                }
            }
        }
        Ok(files.into_iter().collect())
    }

    fn show_file_at_commit(
        &self,
        worktree_path: &Path,
        oid: &GitOid,
        rel_path: &str,
    ) -> Option<String> {
        let (code, stdout, _) = self
            .git_raw(
                worktree_path,
                &["show", &format!("{}:{rel_path}", oid.as_str())],
            )
            .ok()?;
        (code == 0).then_some(stdout)
    }

    fn git(&self, cwd: &Path, args: &[&str]) -> Result<String> {
        let (code, stdout, stderr) = self.git_raw(cwd, args)?;
        if code != 0 {
            return Err(BrachisError::Git(format!(
                "git {} failed (exit {code}): {}",
                args.join(" "),
                stderr.trim()
            )));
        }
        Ok(stdout)
    }

    fn git_raw(&self, cwd: &Path, args: &[&str]) -> Result<(i32, String, String)> {
        let output = Command::new("git")
            .env("LC_ALL", "C")
            .args(["-c", "core.quotepath=false"])
            .args(args)
            .current_dir(cwd)
            .output()
            .map_err(|e| BrachisError::Git(format!("failed to invoke git: {e}")))?;
        Ok((
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ))
    }
}

/// Checks changed relative paths against [`ScopePolicy`], returning every violating path.
pub fn check_scope_violations(
    changed_files: &[String],
    policy: &ScopePolicy,
    strict_empty_scope: bool,
) -> Vec<String> {
    let norm_list = |xs: &[String]| -> Vec<String> {
        xs.iter()
            .map(|s| normalize_rel(s))
            .filter(|s| !s.is_empty())
            .collect()
    };
    let allowed = norm_list(&policy.allowed_paths);
    let forbidden = norm_list(&policy.forbidden_paths);

    changed_files
        .iter()
        .filter_map(|raw| {
            let norm = normalize_rel(raw);
            if norm.is_empty() {
                return None;
            }
            let invalid = norm.starts_with('/')
                || norm.split('/').any(|seg| seg == "..")
                || matches_any(&norm, &forbidden)
                || if allowed.is_empty() {
                    strict_empty_scope
                } else {
                    !matches_any(&norm, &allowed)
                };
            invalid.then_some(norm)
        })
        .collect()
}

fn normalize_rel(path: &str) -> String {
    let mut s = path.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    s
}

fn matches_any(file_path: &str, patterns: &[String]) -> bool {
    patterns.iter().any(|entry| {
        if let Some(prefix) = entry.strip_suffix('/') {
            !prefix.is_empty()
                && file_path.starts_with(prefix)
                && file_path.as_bytes().get(prefix.len()) == Some(&b'/')
        } else {
            file_path == entry
        }
    })
}

async fn run_blocking<T, F>(label: &'static str, f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| BrachisError::Internal(format!("{label} join error: {e}")))?
}

#[async_trait]
impl WorkspaceStore for GitWorktreeStore {
    async fn create_sandbox(
        &self,
        candidate_id: CandidateId,
        base_oid: &GitOidRef,
    ) -> Result<SandboxHandle> {
        let (this, base_oid) = (self.clone(), base_oid.clone());
        run_blocking("worktree", move || {
            this.create_worktree(candidate_id, &base_oid)
        })
        .await
    }

    async fn apply_and_diff(
        &self,
        handle: &SandboxHandle,
        proposal: &Proposal,
        policy: &ScopePolicy,
    ) -> Result<DiffReport> {
        let (this, handle, proposal, policy) = (
            self.clone(),
            handle.clone(),
            proposal.clone(),
            policy.clone(),
        );
        run_blocking("apply_and_diff", move || {
            if !proposal.candidate_files.is_empty() {
                let mut rel_paths = Vec::with_capacity(proposal.candidate_files.len());
                for rel_str in proposal.candidate_files.keys() {
                    let rel = Path::new(rel_str);
                    if rel_str.is_empty()
                        || rel.is_absolute()
                        || rel.components().any(|c| {
                            matches!(
                                c,
                                Component::ParentDir | Component::RootDir | Component::Prefix(_)
                            )
                        })
                    {
                        return Err(BrachisError::Validation(format!(
                            "candidate_file escapes worktree: {rel_str}"
                        )));
                    }
                    rel_paths.push(normalize_rel(rel_str));
                }
                let violations =
                    check_scope_violations(&rel_paths, &policy, this.config.strict_empty_scope);
                if !violations.is_empty() {
                    return Err(BrachisError::Validation(format!(
                        "candidate_files violate ScopePolicy: {}",
                        violations.join(", ")
                    )));
                }
                for (rel_str, content) in &proposal.candidate_files {
                    let dest = handle.worktree_path.join(rel_str);
                    if let Some(parent) = dest.parent() {
                        fs::create_dir_all(parent).map_err(|e| BrachisError::io_path(parent, e))?;
                    }
                    fs::write(&dest, content).map_err(|e| BrachisError::io_path(&dest, e))?;
                }
            } else if let Some(target_path) =
                this.resolve_target_file(&handle.worktree_path, &proposal)?
            {
                fs::write(&target_path, &proposal.proposed_code)
                    .map_err(|e| BrachisError::io_path(&target_path, e))?;
            }
            this.verify_scope(&handle.worktree_path, &handle.base_oid, &policy)
        })
        .await
    }

    async fn commit(&self, handle: &SandboxHandle, meta: &CommitMeta) -> Result<GitOid> {
        let (this, handle, meta) = (self.clone(), handle.clone(), meta.clone());
        run_blocking("commit", move || this.commit_candidate(&handle, &meta)).await
    }

    async fn rollback(&self, handle: &SandboxHandle, oid: &GitOid) -> Result<()> {
        let (this, wt, oid) = (self.clone(), handle.worktree_path.clone(), oid.clone());
        run_blocking("rollback", move || {
            this.git(&wt, &["reset", "--hard", oid.as_str()])?;
            this.git(&wt, &["clean", "-fd"])?;
            Ok(())
        })
        .await
    }

    async fn cleanup(&self, handle: &SandboxHandle) -> Result<()> {
        let (this, handle) = (self.clone(), handle.clone());
        run_blocking("cleanup", move || this.discard_worktree(&handle)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{IslandId, VariationOpKind};
    use std::collections::BTreeMap;

    #[tokio::test]
    async fn apply_and_diff_writes_multifile_and_blocks_traversal_and_scope() {
        let base =
            std::env::temp_dir().join(format!("evolve-ws-mf-{}", uuid::Uuid::now_v7().simple()));
        let repo = base.join("repo");
        fs::create_dir_all(&repo).unwrap();
        let run_git = |args: &[&str]| {
            assert!(
                Command::new("git")
                    .args(args)
                    .current_dir(&repo)
                    .status()
                    .unwrap()
                    .success()
            );
        };
        run_git(&["init", "-b", "main"]);
        run_git(&["config", "user.name", "t"]);
        run_git(&["config", "user.email", "t@local"]);
        fs::write(repo.join("main.py"), "x = 1\n").unwrap();
        run_git(&["add", "-A"]);
        run_git(&["commit", "-m", "init"]);

        let store = GitWorktreeStore::new(GitWorktreeConfig::new(&repo, base.join(".brachis")));
        let wt = store
            .create_sandbox(CandidateId::new(), &GitOidRef::Head)
            .await
            .unwrap();
        let policy = ScopePolicy {
            allowed_paths: vec!["src/".to_owned(), "main.py".to_owned()],
            ..ScopePolicy::default()
        };

        let mk_prop = |files: BTreeMap<String, String>| Proposal {
            id: CandidateId::new(),
            parent_id: None,
            secondary_parent_ids: Vec::new(),
            island_id: IslandId::new(0),
            variation_op: VariationOpKind::Diff,
            proposed_code: String::new(),
            diff_patch: None,
            rationale: None,
            thought: None,
            model: None,
            cost_usd: None,
            latency_ms: None,
            tpe_trial: None,
            candidate_files: files,
            entrypoint_path: Some("main.py".to_owned()),
            paradigm: None,
            search_mode: None,
            ticket_id: None,
            branch_index: None,
            mcts_node_id: None,
            tpe_trial_id: None,
            tokens_used: None,
            require_structural_change: false,
            metadata: BTreeMap::new(),
        };

        let ok_prop = mk_prop(BTreeMap::from([
            ("main.py".to_owned(), "x = 2\n".to_owned()),
            ("src/helper.py".to_owned(), "def h(): return 3\n".to_owned()),
        ]));
        let diff = store
            .apply_and_diff(&wt, &ok_prop, &policy)
            .await
            .expect("apply ok");
        assert!(diff.outside_scope_paths.is_empty());
        assert!(wt.worktree_path.join("src/helper.py").is_file());

        let trav = mk_prop(BTreeMap::from([(
            "../evil.py".to_owned(),
            "bad".to_owned(),
        )]));
        assert!(store.apply_and_diff(&wt, &trav, &policy).await.is_err());

        let oos = mk_prop(BTreeMap::from([("README.md".to_owned(), "bad".to_owned())]));
        assert!(store.apply_and_diff(&wt, &oos, &policy).await.is_err());
        assert!(!wt.worktree_path.join("README.md").exists());

        let _ = store.cleanup(&wt).await;
        let _ = fs::remove_dir_all(&base);
    }
}
