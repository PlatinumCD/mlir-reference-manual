#!/usr/bin/env bash
set -euo pipefail

driver=${1:?Usage: bash test.sh /path/to/manual-opt}
cases=$(dirname "$0")
greedy='builtin.module(func.func(expand-signed-max))'

"$driver" "$cases/maximum.mlir" --pass-pipeline="$greedy" |
  FileCheck "$cases/maximum.mlir" --implicit-check-not=arith.maxsi
"$driver" "$cases/maximum.mlir" --require-no-signed-max |
  FileCheck "$cases/maximum.mlir" --implicit-check-not=arith.maxsi
"$driver" "$cases/narrow.mlir" --pass-pipeline="$greedy" |
  FileCheck "$cases/narrow.mlir"
if diagnostic=$("$driver" "$cases/narrow.mlir" --require-no-signed-max 2>&1); then
  echo "Expected full conversion to reject i16 maximum" >&2
  exit 1
fi
FileCheck "$cases/narrow.mlir" --check-prefix=REJECT <<< "$diagnostic"
"$driver" "$cases/maximum.mlir" \
  --pass-pipeline='builtin.module(require-no-signed-max,canonicalize)' |
  FileCheck "$cases/maximum.mlir" --check-prefix=RESTORED
"$driver" "$cases/maximum.mlir" \
  --pass-pipeline='builtin.module(canonicalize,require-no-signed-max)' |
  FileCheck "$cases/maximum.mlir" --implicit-check-not=arith.maxsi
