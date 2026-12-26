# Pass Pipeline

Suppose a backend reports that it cannot translate `scf.if`. The
last pass in the log is a cast cleanup. Should you change the cast
cleanup? Start by asking a different question: at what point was the
conditional supposed to become a graph of branches?

A **pass pipeline** is an ordered, nested plan for running compiler
passes. Its order tells us what representation each pass can expect.
Its nesting tells us which parts of the IR each pass visits together.
Understanding both lets you diagnose a failure several steps before
the place it finally becomes visible.

## Predict four checkpoints

Use the [counter program](../../examples/counter.mlir) from
[Lowering](lowering.md). It contains an `scf.if` whose false arm
adds zero. Before executing the pipeline, make a prediction at the
end of each stage.

| Stage | Expected change in `@increment_if` | What can still remain |
|---|---|---|
| `canonicalize` | The addition of zero disappears. | Structured control flow and the addition of one. |
| `convert-scf-to-cf` | Branches carry the chosen answer to a block argument. | `func` and `arith` operations. |
| `convert-to-llvm` | The functions, branches and additions use the LLVM dialect. | Temporary casts where representations meet. |
| `reconcile-unrealized-casts` | Redundant cast paths can disappear. | Any disagreement that needs a real conversion. |

Run this from the manual source directory.

```bash
mlir-opt examples/counter.mlir \
  --pass-pipeline='builtin.module(canonicalize,convert-scf-to-cf,convert-to-llvm,reconcile-unrealized-casts)' \
  --verify-each --mlir-disable-threading \
  --mlir-print-ir-after-all --mlir-print-ir-after-change
```

This build prints three changed-stage dumps followed by the final
output. The fourth pass ran, but there was no cast left to remove.
The change filter suppresses its dump. Remove
`--mlir-print-ir-after-change` to see the pass even when its input
and output match.

The dumps go to standard error. The final IR goes to standard output.
That distinction matters if the next command in a shell pipeline
expects to parse MLIR. Mixing the debug log into the IR can turn a
successful compilation into a confusing parser error.

## Read nesting like a schedule

Here is another valid arrangement for this example.

```bash
mlir-opt examples/counter.mlir \
  --pass-pipeline='builtin.module(func.func(canonicalize,convert-scf-to-cf),convert-to-llvm,reconcile-unrealized-casts)' \
  --dump-pass-pipeline
```

The outer manager owns the module. The nested manager runs both
local passes on each immediate `func.func`. One function can finish
both before another begins, and the functions can also be processed
in parallel. There is no promise that all functions finish
canonicalization before the first one starts control-flow conversion.

After the nested manager completes, module-level conversion sees the
whole module. This is a useful place to coordinate function signatures,
calls and declarations. A pass that creates a shared helper cannot
be moved into the nested function pipeline just because it happens
to need information about each body.

The anchor also selects which operations are visited. A directly
nested function pipeline will not automatically descend through
every intervening nested module. The two scopes in
[Symbol Table](symbol-table.md) are a good test. When a pass seems
to have missed a function, inspect its ancestors before changing
the pattern.

## Find the first unexpected representation

Remove `convert-scf-to-cf` from the first pipeline. On this example
the LLVM conversion still rewrites the function and arithmetic, but
a structured conditional remains in the body. The final translator
does not know how to translate it. Now we can explain the original
failure: cast cleanup never promised to create branches.

For a long pipeline, first reproduce the problem with exactly the
original pass options. Then run a prefix and check a specific fact:
does the IR still contain `scf.if`, did a result type change, or
did the number of copies increase? Extend or shorten that prefix.
When the symptom can disappear and come back, inspect each relevant
change instead of assuming that once absent it stays absent.

## A later pass can undo the representation you need

Try both orders with the [maximum driver](pass.md).

```bash
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --pass-pipeline='builtin.module(require-no-signed-max,canonicalize)'
build/maximum/manual-opt examples/maximum/maximum.mlir \
  --pass-pipeline='builtin.module(canonicalize,require-no-signed-max)'
```

The first pipeline expands the signed maximum and then recognizes
the compare-and-select idiom as a signed maximum again. The second
ends with the required compare and select. Both can return the same
number and verify after every pass. Only the second order satisfies
the example consumer.

The lesson is practical. Put a check for forbidden operations at the
actual handoff. Verification after each pass catches malformed IR.
It cannot infer an unstated device restriction. If you need a stable
form, run simplifications that can undo it before the final conversion
or restrict those simplifications appropriately.

## Turn a debugging session into a regression test

Keep the smallest input that distinguishes the failing pipeline from
the working one. Record the operation at which you start the pipeline,
the exact pass options, and the output fact that matters. An explicit
match for `arith.cmpi sgt` is stronger than searching for any
comparison. An absence check for `arith.maxsi` is useful in addition
to checking the intended replacement.

For performance questions, measure the same input with the same
build before changing the order. A faster compiler and a faster
compiled program are separate outcomes. Dumping every pass can
dominate compile time, so disable diagnostic dumps when measuring it.

[Tooling](tooling.md) walks through executable and structural checks.
[Pass management](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/docs/PassManagement.md) covers
anchoring, pass options, analysis invalidation and instrumentation.
