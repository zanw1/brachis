#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REF_DIR="${REPO_ROOT}/references"

mkdir -p "${REF_DIR}"

# Format: "<dir_name>|<git_url>"
REPOS=(
  "openevolve|https://github.com/algorithmicsuperintelligence/openevolve.git"
  "shinkaevolve|https://github.com/SakanaAI/ShinkaEvolve.git"
  "gepa|https://github.com/gepa-ai/gepa.git"
  "skydiscover|https://github.com/skydiscover-ai/skydiscover.git"
  "llm4ad-next|https://github.com/Optima-CityU/LLM4AD_Next.git"
  "evolution-kernel|https://github.com/Protocol-zero-0/evolution-kernel.git"
  "algotune|https://github.com/oripress/AlgoTune.git"
  "openevolve-mcp|https://github.com/debe/openevolve-mcp.git"
  "autoresearch|https://github.com/karpathy/autoresearch.git"
  "autoresearch-skill|https://github.com/uditgoenka/autoresearch.git"
  "dream-rsi|https://github.com/google-research/dream-rsi.git"
)

TMP_STATUS_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_STATUS_DIR}"' EXIT

clone_one() {
  local name="$1"
  local url="$2"
  local dest="${REF_DIR}/${name}"
  local status_file="${TMP_STATUS_DIR}/${name}.status"
  local log_file="${TMP_STATUS_DIR}/${name}.log"

  local action="cloned"
  if [[ -d "${dest}/.git" ]]; then
    action="skipped"
  elif [[ -e "${dest}" ]]; then
    printf "%s|FAILED|non-git directory already exists at %s\n" "${name}" "${dest}" > "${status_file}"
    return 1
  else
    if ! git clone --depth 1 --single-branch "${url}" "${dest}" > "${log_file}" 2>&1; then
      local err
      err="$(tr '\n' ' ' < "${log_file}" | sed 's/[[:space:]]\+/ /g' | cut -c1-240)"
      printf "%s|FAILED|%s\n" "${name}" "${err}" > "${status_file}"
      return 1
    fi
  fi

  local sha
  sha="$(git -C "${dest}" rev-parse HEAD 2>/dev/null || echo "unknown")"
  local count
  count="$(git -C "${dest}" ls-files 2>/dev/null | wc -l | tr -d ' ')"
  printf "%s|%s|%s|%s\n" "${name}" "${action}" "${sha}" "${count}" > "${status_file}"
  return 0
}

pids=()
for entry in "${REPOS[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  clone_one "${name}" "${url}" &
  pids+=("$!")
done

failures=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failures=$((failures + 1))
  fi
done

echo "=== Reference Repository Status ==="
for entry in "${REPOS[@]}"; do
  name="${entry%%|*}"
  status_file="${TMP_STATUS_DIR}/${name}.status"
  if [[ -f "${status_file}" ]]; then
    cat "${status_file}"
  else
    echo "${name}|FAILED|missing status output"
    failures=$((failures + 1))
  fi
done

if [[ "${failures}" -gt 0 ]]; then
  echo "Completed with ${failures} failure(s)." >&2
  exit 1
fi

echo "All ${#REPOS[@]} reference repositories are ready."
