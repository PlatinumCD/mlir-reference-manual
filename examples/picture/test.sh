#!/usr/bin/env bash
set -euo pipefail
driver=${1:?Usage: bash test.sh /path/to/picture-opt}
cases=$(dirname "$0")
input="$cases/clip.mlir"

"$driver" "$cases/invalid.mlir" --split-input-file --verify-diagnostics
"$driver" "$input" --verify-roundtrip -o /dev/null
"$driver" "$input" --canonicalize |
  FileCheck "$input" --check-prefix=CLEAN
"$driver" "$input" --lower-picture |
  FileCheck "$input" --check-prefix=LOWER --implicit-check-not=picture.clip

# Both schedules must preserve the two different users of the shared clip.
for pipeline in 'lower-picture' 'canonicalize,lower-picture'; do
  result=$("$driver" "$input" --pass-pipeline="builtin.module($pipeline)" |
    mlir-opt --convert-to-llvm | mlir-runner --entry-point-result=i32)
  if [[ $result != 100 ]]; then
    echo "$pipeline: expected 100, got $result" >&2
    exit 1
  fi
  printf '%s: %s\n' "$pipeline" "$result"
done
