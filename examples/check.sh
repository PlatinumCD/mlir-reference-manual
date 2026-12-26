#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# An expected rejection is a successful diagnostic test.
mlir-opt bad-yield.mlir --verify-diagnostics
mlir-opt --irdl-file=photo.mlir adjust.mlir -o /dev/null

# Read the bytecode, simplify the counter and lower only its control flow.
control=$(mlir-opt counter.mlir --emit-bytecode |
  mlir-opt --canonicalize --convert-scf-to-cf)
if [[ $control != *cf.cond_br* || $control == *scf.if* ]]; then
  echo "counter.mlir: expected a conditional branch instead of scf.if" >&2
  exit 1
fi

check_result() {
  local expected=$1 file=$2 actual
  shift 2
  actual=$(mlir-opt "$file" "$@" --convert-to-llvm --reconcile-unrealized-casts |
    mlir-runner -e main --entry-point-result=i32)
  if [[ $actual != "$expected" ]]; then
    echo "$file: expected $expected, got $actual" >&2
    exit 1
  fi
  printf '%s: %s\n' "$file" "$actual"
}

check_result 42 counter.mlir --convert-scf-to-cf
check_result 1 rounding.mlir
check_result 17 tail.mlir --convert-vector-to-scf='full-unroll target-rank=0' \
  --canonicalize --convert-vector-to-llvm

# Optionally verify every upstream input, including target-specific dialects.
if [[ ${1:-} == --all ]]; then
  for input in *.mlir maximum/*.mlir; do
    case $input in
      adjust.mlir|bad-yield.mlir) continue ;;
      coprocessor.mlir) mlir-translate --mlir-to-llvmir "$input" -o /dev/null ;;
      *) mlir-opt "$input" -o /dev/null ;;
    esac
  done
  echo "All upstream inputs verified."
fi
