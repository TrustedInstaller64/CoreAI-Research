#!/bin/zsh
# Explicitly invoked by the operator after offline preparation. Two build jobs.
set -euo pipefail
deployment_dir="${0:A:h}"
build_product="${1:?Usage: build_swift_offline.sh llm-server|llm-runner}"
case "$build_product" in
  llm-server|llm-runner) ;;
  *) print -u2 "Unsupported build product: $build_product"; exit 2 ;;
esac
exec env \
  -u ENABLE_HB_BENCHMARKS -u SPI_GENERATE_DOCS \
  -u SWIFT_PREVIEW_DOCS -u ENABLE_ALL_TRAITS \
  CLANG_MODULE_CACHE_PATH="$deployment_dir/cache/clang-modules" \
  SWIFTPM_MODULECACHE_OVERRIDE="$deployment_dir/cache/clang-modules" \
  xcrun swift build \
  --package-path "$deployment_dir/swift-workspace" \
  --cache-path "$deployment_dir/cache/swiftpm" \
  --config-path "$deployment_dir/cache/swift-config" \
  --security-path "$deployment_dir/cache/swift-security" \
  --scratch-path "$deployment_dir/cache/swift-build" \
  --disable-sandbox --disable-prefetching \
  --configuration release --jobs 2 --product "$build_product"
