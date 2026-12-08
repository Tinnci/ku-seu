#!/usr/bin/env bash
# cut_release.sh — Offline local fallback for ku-seu SemVer release cutting.
# Shares scripts/version_tool.py with .github/workflows/cut-release.yml for 100% parity.
#
# Usage:
#   ./scripts/cut_release.sh <release|patch|minor|major|rc|dev|X.Y.Z[-pre]> [--dry-run] [--push] [--skip-build]
set -euo pipefail

usage() {
  echo "Usage: $0 <release|patch|minor|major|rc|dev|MAJOR.MINOR.PATCH[-pre]> [--dry-run] [--push] [--skip-build]"
  exit 1
}

[[ $# -ge 1 ]] || usage
ARG="$1"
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

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "${BRANCH}" != "main" ]]; then
  echo "ERROR: Releases must be cut from 'main' (current branch: '${BRANCH}')."
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: Working tree is dirty. Commit or stash changes first."
  exit 1
fi

case "${ARG}" in
  release|patch|minor|major|rc|dev)
    META="$(python3 scripts/version_tool.py bump "${ARG}")"
    ;;
  *)
    META="$(python3 scripts/version_tool.py bump custom --custom "${ARG}")"
    ;;
esac

NEW_VER="$(echo "${META}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["version"])')"
TAG="$(echo "${META}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag"])')"
CHANNEL="$(echo "${META}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["channel"])')"

if git rev-parse "${TAG}" >/dev/null 2>&1; then
  echo "ERROR: Tag '${TAG}' already exists."
  exit 1
fi

echo "=== ku-seu Cut Release (Local Fallback) ==="
echo "  Target  : ${NEW_VER} (tag: ${TAG}, channel: ${CHANNEL})"
echo "  Dry Run : ${DRY_RUN}"

if [[ "${DRY_RUN}" == "true" ]]; then
  echo ""
  python3 scripts/version_tool.py changelog "${NEW_VER}" --dry-run
  exit 0
fi

printf '%s\n' "${NEW_VER}" > VERSION
python3 scripts/version_tool.py changelog "${NEW_VER}"

if [[ "${SKIP_BUILD}" == "false" ]]; then
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKUSEU_CHANNEL="${CHANNEL}"
  cmake --build build --target ku-seu kuseu-cli kuseu_tests --parallel
  ctest --test-dir build --output-on-failure
  CLI_VER="$(./build/kuseu-cli --version-short)"
  if [[ "${CLI_VER}" != "${NEW_VER}" ]]; then
    echo "ERROR: Version mismatch: got '${CLI_VER}', expected '${NEW_VER}'"
    exit 1
  fi
fi

if [[ -n "$(git status --porcelain VERSION CHANGELOG.md)" ]]; then
  git add VERSION CHANGELOG.md
  git commit -m "chore(release): cut ${TAG} (${CHANNEL})"
fi
git tag -a "${TAG}" -m "ku-seu ${TAG} (${CHANNEL})"

echo "✓ Release ${TAG} (${CHANNEL}) cut locally!"
if [[ "${DO_PUSH}" == "true" ]]; then
  git push origin main
  git push origin "${TAG}"
  echo "✓ Pushed main and ${TAG} -> GitHub Actions Release workflow triggered!"
else
  echo "Next step: git push origin main && git push origin ${TAG}"
fi
