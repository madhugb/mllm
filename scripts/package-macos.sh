#!/usr/bin/env bash
set -euo pipefail

# Packages a portable macOS arm64 mllm release archive with embedded mllm.metallib
# (zero Xcode CLT or Rust runtime dependencies) and verifies dynamic library linkage.

VERSION="${1:-v$(grep '^version =' Cargo.toml | head -n 1 | cut -d'"' -f2)}"
TARGET="aarch64-apple-darwin"
OUT_DIR="dist"
ARCHIVE="mllm-${VERSION}-${TARGET}.tar.gz"

echo "==> Building mllm (${VERSION}) for ${TARGET}..."
cargo build --release --target "${TARGET}"

BIN="target/${TARGET}/release/mllm"

echo "==> Verifying zero non-system dylib dependencies (otool -L)..."
otool -L "${BIN}"
NON_SYS="$(otool -L "${BIN}" | tail -n +2 | awk '{print $1}' | grep -Ev '^(/System/Library/|/usr/lib/)' || true)"
if [[ -n "${NON_SYS}" ]]; then
  echo "ERROR: unexpected non-system dynamic dependencies:" >&2
  echo "${NON_SYS}" >&2
  exit 1
fi

if [[ -n "${APPLE_SIGNING_IDENTITY:-}" ]]; then
  echo "==> Signing binary with identity: ${APPLE_SIGNING_IDENTITY}..."
  codesign --force --options runtime --timestamp --sign "${APPLE_SIGNING_IDENTITY}" "${BIN}"
  codesign --verify --strict --verbose=2 "${BIN}"
fi

rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"
cp "${BIN}" "${OUT_DIR}/mllm"
cp LICENSE-MIT LICENSE-APACHE README.md "${OUT_DIR}/"

tar -czf "${OUT_DIR}/${ARCHIVE}" -C "${OUT_DIR}" mllm LICENSE-MIT LICENSE-APACHE README.md
shasum -a 256 "${OUT_DIR}/${ARCHIVE}" | tee "${OUT_DIR}/SHA256SUMS.txt"

echo "==> Smoke test:"
"${OUT_DIR}/mllm" --version
"${OUT_DIR}/mllm" list
echo "==> Done: ${OUT_DIR}/${ARCHIVE}"
