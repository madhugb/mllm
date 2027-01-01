#!/usr/bin/env bash
set -euo pipefail

# Builds MLLMFFI.xcframework for SwiftPM MLLMKit (macOS arm64 + optional iOS arm64).
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SDK_DIR="${ROOT_DIR}/sdk/swift/MLLMKit"
HEADERS_DIR="${ROOT_DIR}/crates/mllm-ffi/include"
OUT_XCFRAMEWORK="${SDK_DIR}/MLLMFFI.xcframework"

echo "==> Building mllm-ffi (macOS aarch64-apple-darwin)..."
cargo build --release -p mllm-ffi --target aarch64-apple-darwin

XC_ARGS=(
  -library "${ROOT_DIR}/target/aarch64-apple-darwin/release/libmllm_ffi.a"
  -headers "${HEADERS_DIR}"
)

if rustup target list --installed | grep -q "^aarch64-apple-ios$"; then
  echo "==> Building mllm-ffi (iOS aarch64-apple-ios)..."
  cargo build --release -p mllm-ffi --target aarch64-apple-ios
  XC_ARGS+=(
    -library "${ROOT_DIR}/target/aarch64-apple-ios/release/libmllm_ffi.a"
    -headers "${HEADERS_DIR}"
  )
else
  echo "==> Note: iOS target not installed (run 'rustup target add aarch64-apple-ios' to include iOS arm64 slice)."
fi

rm -rf "${OUT_XCFRAMEWORK}"
echo "==> Creating ${OUT_XCFRAMEWORK}..."
xcodebuild -create-xcframework "${XC_ARGS[@]}" -output "${OUT_XCFRAMEWORK}"
echo "==> Ready: ${OUT_XCFRAMEWORK}"
