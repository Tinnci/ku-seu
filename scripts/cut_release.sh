#!/usr/bin/env bash
# cut_release.sh — Deterministic SemVer release cutting workflow for ku-seu.
#
# Usage:
#   ./scripts/cut_release.sh <version> [--dry-run] [--push] [--skip-build]
#
# Examples:
#   ./scripts/cut_release.sh 0.1.0 --dry-run
#   ./scripts/cut_release.sh 0.2.0-rc.1 --push
#   ./scripts/cut_release.sh 0.2.0 --push
set -euo pipefail

usage() {
  echo "Usage: $0 <MAJOR.MINOR.PATCH[-prerelease]> [--dry-run] [--push] [--skip-build]"
  exit 1
}

[[ $# -ge 1 ]] || usage

NEW_VER="$1"
shift

DRY_RUN=false
DO_PUSH=false
SKIP_BUILD=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)    DRY_RUN=true ;;
    --push)       DO_PUSH=true ;;
    --skip-build) SKIP_BUILD=true ;;
    *)            echo "Unknown option: $1"; usage ;;
  esac
  shift
done

# 1. Validate SemVer (e.g. 0.1.0, 1.2.3-rc.1, 0.2.0-beta.2)
if [[ ! "${NEW_VER}" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "ERROR: Invalid SemVer '${NEW_VER}'. Expected MAJOR.MINOR.PATCH[-prerelease]"
  exit 1
fi

TAG="v${NEW_VER}"
REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

# 2. Pre-flight git hygiene checks
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "${BRANCH}" != "main" ]]; then
  echo "ERROR: Releases must be cut from 'main' (current branch: '${BRANCH}')."
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: Working tree is dirty. Commit or stash changes before cutting a release."
  exit 1
fi

if git rev-parse "${TAG}" >/dev/null 2>&1; then
  echo "ERROR: Tag '${TAG}' already exists."
  exit 1
fi

LAST_TAG="$(git describe --tags --abbrev=0 2>/dev/null || true)"
TODAY="$(date +%Y-%m-%d)"
CUR_VER="$(tr -d '[:space:]' < VERSION)"

echo "=== ku-seu Cut Release ==="
echo "  Current VERSION : ${CUR_VER}"
echo "  Target Release  : ${NEW_VER} (tag: ${TAG})"
echo "  Previous Tag    : ${LAST_TAG:-<none (initial release)>}"
echo "  Dry Run         : ${DRY_RUN}"
echo "  Auto Push       : ${DO_PUSH}"

# 3. Preview changelog commits since previous tag
if [[ -n "${LAST_TAG}" ]]; then
  COMMIT_RANGE="${LAST_TAG}..HEAD"
else
  COMMIT_RANGE="HEAD"
fi
COMMITS="$(git log "${COMMIT_RANGE}" --no-merges --pretty=format:"- %s (%h)")"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo ""
  echo "[dry-run] Would update VERSION -> ${NEW_VER}"
  echo "[dry-run] Would prepend section '## [${NEW_VER}] - ${TODAY}' to CHANGELOG.md with:"
  echo "${COMMITS}" | head -n 20
  echo "[dry-run] Would run: cmake --build build && ctest --test-dir build --output-on-failure"
  echo "[dry-run] Would create commit 'chore(release): cut ${TAG}' and annotated tag '${TAG}'"
  exit 0
fi

# 4. Update VERSION (single source of truth)
printf '%s\n' "${NEW_VER}" > VERSION

# 5. Update CHANGELOG.md if section does not already exist
if ! grep -q "^## \[${NEW_VER}\]" CHANGELOG.md; then
  python3 - "${NEW_VER}" "${TODAY}" "${COMMITS}" <<'PY'
import sys
from pathlib import Path

ver, today, commits = sys.argv[1], sys.argv[2], sys.argv[3]
p = Path("CHANGELOG.md")
text = p.read_text(encoding="utf-8")
marker = "## [Unreleased]\n"
section = f"## [{ver}] - {today}\n### Changed\n{commits}\n\n"
if marker in text:
    text = text.replace(marker, marker + "\n" + section, 1)
else:
    text = section + text
p.write_text(text, encoding="utf-8")
PY
fi

# 6. Local verification gate (CMake re-reads VERSION, rebuilds, validates CTest + binary version)
if [[ "${SKIP_BUILD}" == "false" ]]; then
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target ku-seu kuseu-cli kuseu_tests --parallel
  ctest --test-dir build --output-on-failure
  CLI_VER="$(./build/kuseu-cli --version)"
  if [[ "${CLI_VER}" != "kuseu-cli ${NEW_VER}" ]]; then
    echo "ERROR: Version mismatch in kuseu-cli binary: got '${CLI_VER}', expected 'kuseu-cli ${NEW_VER}'"
    exit 1
  fi
fi

# 7. Commit release bump & create annotated tag
if [[ -n "$(git status --porcelain VERSION CHANGELOG.md)" ]]; then
  git add VERSION CHANGELOG.md
  git commit -m "chore(release): cut ${TAG}"
fi
git tag -a "${TAG}" -m "ku-seu ${TAG}"

echo ""
echo "✓ Release ${TAG} cut locally!"
if [[ "${DO_PUSH}" == "true" ]]; then
  git push origin main
  git push origin "${TAG}"
  echo "✓ Pushed main and ${TAG} -> GitHub Actions Release workflow triggered!"
else
  echo "Next step to publish:"
  echo "  git push origin main && git push origin ${TAG}"
fi
