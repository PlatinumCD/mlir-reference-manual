# Tooling

A compiler experiment is easier to reproduce when it answers one
question at a time. Can the tool read this operation? What changed
after one pass? Is the result acceptable to the next compiler? Does
it compute the expected number? Each question has a different test.

This lab uses the examples shipped with the manual. Commands assume
you are in the manual's source directory with the LLVM and MLIR
executables on your path. The standalone inputs are linked below.
You need the optional C++ build only for the last structural test.

## Check the tool before changing the program

```bash
mlir-opt --version
mlir-opt --show-dialects
mlir-opt --help
```

The first command identifies the build. Keep this information with
a bug report. The second lists dialects registered in *that executable*.
The third lists available passes and their option spelling. Two
executables linked against the same MLIR libraries can expose
different operations and passes.

For example, the book's `manual-opt` knows our two maximum passes.
Stock `mlir-opt` does not. Conversely, the smaller driver cannot read
the `scf.if` in [counter.mlir](../../examples/counter.mlir). When a
tool reports a missing dialect, check which driver the project uses.
Accepting an unregistered generic operation for inspection does not
install its parser, verifier, interfaces or transformations.

## Inspect the structure behind a short spelling

```bash
mlir-opt examples/brightness.mlir
mlir-opt examples/brightness.mlir --mlir-print-op-generic
```

Find the extended addition in [brightness.mlir](../../examples/brightness.mlir)
and then find the select. Two lines in the generic output look like
this on the reference build.

```mlir
%1:2 = "arith.addui_extended"(%arg0, %arg1) : (i8, i8) -> (i8, i1)
%2 = "arith.select"(%1#1, %0, %1#0) : (i1, i8, i8) -> i8
```

The addition defines two results. Result number one is the one-bit
carry and result zero is the low byte. The generic form makes that
relationship visible even when the printer chose a shared name. The
all-ones byte may print as `-1 : i8`. Its bit pattern is still the
one used for unsigned brightness 255.

To check a different input format, try a bytecode round trip. The
first invocation writes MLIR bytecode to the pipe. The second reads
that bytecode and prints textual IR.

```bash
mlir-opt examples/counter.mlir --emit-bytecode | mlir-opt --canonicalize
```

Bytecode here is a serialized MLIR program. It is not machine code
you can invoke with a shell.

## Isolate one change

```bash
mlir-opt examples/counter.mlir --canonicalize \
  --mlir-print-ir-before-all --mlir-print-ir-after-all \
  --mlir-disable-threading --verify-each
```

Start at the false arm and explain why the addition of zero vanished.
Do not compare SSA numbering line by line. Compare the values the
return depends on. For a longer experiment, print only changed IR or
narrow the [pipeline](pass-pipeline.md) to the first step where a
specific property changes.

For a source-level diagnostic, add `--mlir-print-debuginfo`. If
location aliases at the end of the file make reading difficult, add
`--mlir-print-local-scope`. [Source Location and Source Maps](source-map.md)
explains how to trace the location back to a frontend or a rewrite.

## Ask a second tool to consume the result

```bash
mlir-opt examples/counter.mlir --convert-scf-to-cf --convert-to-llvm \
  --reconcile-unrealized-casts |
  mlir-translate --mlir-to-llvmir
```

The output should contain an LLVM IR definition of `@main`. This
checks translation. It says nothing yet about the answer when the
program runs. To test that, start again from the MLIR file and use
the runner on the LLVM dialect output.

```bash
mlir-opt examples/counter.mlir --convert-scf-to-cf --convert-to-llvm \
  --reconcile-unrealized-casts |
  mlir-runner -e main -entry-point-result=i32
```

Expect 42 on a build with host execution support. The runner expects
an entry point of the indicated result type. This example supplies
its own inputs inside `@main`. A function that accepts a memref would
need a caller that constructs the appropriate argument representation.
An unresolved external symbol is a linking or runtime issue, not a
reason to edit unrelated arithmetic.

## Test relationships, not temporary names

The [maximum example](pass.md) includes
[FileCheck directives](../../examples/maximum/maximum.mlir). Here is
one of them and its consumer.

```text
// CHECK: %[[FLAG:.*]] = arith.cmpi sgt, %[[X]], %[[Y]] : i32
// CHECK: %[[MAX:.*]] = arith.select %[[FLAG]], %[[X]], %[[Y]] : i32
```

Earlier directives capture the argument names as `X` and `Y`. The
first line records the comparison result. The second checks that
*that same result* drives the select and that the arms use the
expected inputs in the expected order. A test that only looked for
the words `cmpi` and `select` would miss a reversed choice.

```bash
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --require-no-signed-max |
  FileCheck examples/maximum/maximum.mlir --implicit-check-not=arith.maxsi
```

Success is quiet. The absence check catches a leftover signed
maximum. The [test script](../../examples/maximum/test.sh) also
tests an unsigned input, a narrow input and two pipeline orders.

## Test a failure deliberately

```bash
mlir-opt examples/bad-yield.mlir --verify-diagnostics
```

The [input](../../examples/bad-yield.mlir) has a mismatched yield.
A successful test means the expected diagnostic and note occurred,
not that the function became valid. [Verification](verification.md)
walks through the two source locations. For several independent
diagnostic cases in one file, a line containing `// -----` and the
option `--split-input-file` let the tool process chunks separately.

## Run the checks together

From the manual's source directory, run the [example checks](../../examples/check.sh)
with `mlir-opt` and `mlir-runner` from the same build on your path.

```bash
bash examples/check.sh
```

The first checks are quiet: a diagnostic, a dynamically loaded
[IRDL dialect](../irdl.md) and a bytecode round trip ending in
a conditional branch. Then look for three numerical results:

| File | Expected | What a different answer would prompt you to inspect |
|---|---:|---|
| [counter.mlir](../../examples/counter.mlir) | 42 | Which arm passed its value to the join? |
| [rounding.mlir](../../examples/rounding.mlir) | 1 | Did the fused multiply-add retain the small negative difference that the separate multiply lost? |
| [tail.mlir](../../examples/tail.mlir) | 17 | Did the last two lanes contribute zero padding? |

A machine without a GPU can run all three. Adding `--all` also
checks the upstream inputs with their dialect-specific requirements,
including [VCIX](../vcix.md) via `mlir-translate`. It does not run
a kernel on every target or supply the separate compiler projects
from the [ecosystem guide](../external-ecosystem.md).

When reporting a bug, include a small input, the exact command,
the build version, the first unexpected result and the expected
one. That is enough for another reader to distinguish a missing
registration from a failed rewrite, a translation failure and a
wrong numerical answer. The [mlir-opt tutorial](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/Tutorials/MlirOpt.md)
describes more ways to inspect a pass run.
