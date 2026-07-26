#!/usr/bin/env bash
# Reproduces the pinned BlogWatcher binaries checked into deployment/bin/.
#
# Pinned: v0.0.3, commit 60a413a, github.com/Hyaxia/blogwatcher (Cobra CLI).
# Builds two targets:
#   - deployment/bin/blogwatcher-linux-amd64   (for the Agent Engine bundle,
#     via extra_packages in deployment/m0_spike/deploy.py)
#   - deployment/bin/blogwatcher-darwin-arm64  (for local dev/testing on Apple
#     Silicon Macs; adjust GOARCH/GOOS below for other local platforms)
#
# NOTE: this is a plain `go build`, no -ldflags version injection, matching
# the binaries already committed under deployment/bin/ (`blogwatcher
# --version` reports "dev" -- see internal/version/version.go, whose
# `Version` var defaults to "dev" and is presumably only overridden by the
# project's own release tooling, not by this ad hoc build). Set
# BLOGWATCHER_LDFLAGS below if you want the version string to read v0.0.3
# instead.
#
# Usage:
#   ./deployment/build_blogwatcher.sh [/path/to/blogwatcher/checkout]
#
# If no checkout path is given, this clones github.com/Hyaxia/blogwatcher
# into a temp dir and checks out the pinned commit.

set -euo pipefail

PINNED_COMMIT="60a413a"
REPO_URL="https://github.com/Hyaxia/blogwatcher.git"
MAIN_PKG="./cmd/blogwatcher"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/bin"
mkdir -p "${OUT_DIR}"

CHECKOUT_DIR="${1:-}"
CLEANUP_CHECKOUT=0

if [[ -z "${CHECKOUT_DIR}" ]]; then
  CHECKOUT_DIR="$(mktemp -d -t blogwatcher-src-XXXXXX)"
  CLEANUP_CHECKOUT=1
  echo "Cloning ${REPO_URL} into ${CHECKOUT_DIR} ..."
  git clone "${REPO_URL}" "${CHECKOUT_DIR}"
fi

cleanup() {
  if [[ "${CLEANUP_CHECKOUT}" -eq 1 ]]; then
    rm -rf "${CHECKOUT_DIR}"
  fi
}
trap cleanup EXIT

pushd "${CHECKOUT_DIR}" >/dev/null

ACTUAL_COMMIT="$(git rev-parse --short HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}"* ]]; then
  echo "Checking out pinned commit ${PINNED_COMMIT} (was ${ACTUAL_COMMIT}) ..."
  git checkout "${PINNED_COMMIT}"
fi

echo "Building blogwatcher-linux-amd64 ..."
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build \
  -o "${OUT_DIR}/blogwatcher-linux-amd64" \
  "${MAIN_PKG}"

echo "Building blogwatcher-darwin-arm64 ..."
GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build \
  -o "${OUT_DIR}/blogwatcher-darwin-arm64" \
  "${MAIN_PKG}"

popd >/dev/null

chmod +x "${OUT_DIR}/blogwatcher-linux-amd64" "${OUT_DIR}/blogwatcher-darwin-arm64"

echo "Done. Binaries:"
ls -la "${OUT_DIR}/blogwatcher-linux-amd64" "${OUT_DIR}/blogwatcher-darwin-arm64"
