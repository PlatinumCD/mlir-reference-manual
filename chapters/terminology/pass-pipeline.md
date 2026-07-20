# Pass Pipeline

A pass pipeline is an ordered composition of passes. It describes not only which
transformations run, but also where they run in the IR hierarchy and with which
options. MLIR pipelines are often written as command-line strings passed to
tools such as `mlir-opt`.

The intuitive model is: **a pass pipeline is the compiler recipe for moving IR
from one useful state to the next**.

## Supporting Concepts

```text
Pass Pipeline
├── Pass
├── Pipeline String
├── Pass Manager
├── Nesting
├── Anchor Operation
├── Pass Options
├── Verification
├── Analysis Preservation
├── IR Printing
├── Crash Reproducer
├── Testing
└── Tool Integration
```

## Pass

A pass performs one compiler action over some scope of IR. It might
canonicalize, lower a dialect, run an analysis, fuse loops, bufferize tensors,
or verify invariants.

A pipeline gives passes order and context. The same pass can have different
effects depending on what ran before it.

## Pipeline String

MLIR tools commonly accept a textual pipeline:

```bash
mlir-opt input.mlir --pass-pipeline='builtin.module(func.func(canonicalize),cse)'
```

The string says which passes run and how they are nested. This makes pipelines
easy to save in tests, scripts, documentation, and bug reports.

## Pass Manager

The pass manager owns and runs passes. It handles sequencing, nesting,
verification, analysis management, diagnostics, and instrumentation.

Pass managers can be nested. A module pass manager can contain a function pass
manager, which runs function passes on each function-like operation.

## Nesting

Nesting controls where passes run. A pass that operates on `func.func` should
run inside a function-level pipeline, not over the whole module.

Example:

```text
builtin.module(
  func.func(canonicalize,cse),
  symbol-dce
)
```

Here `canonicalize` and `cse` run on functions. `symbol-dce` runs at the module
level.

Nesting is one of the most important parts of reading MLIR pipelines.

## Anchor Operation

An anchor operation is the operation type a nested pipeline targets. In
`func.func(canonicalize)`, the anchor is `func.func`. The pass manager applies
the nested pipeline to operations of that type.

This is how MLIR avoids forcing every pass to operate on the whole module.

## Pass Options

Passes may have options. Options tune behavior such as target architecture,
lowering mode, tile sizes, legal dialect sets, or diagnostic behavior.

The exact syntax depends on the pass, but conceptually:

```text
pass-name{option=value option2=value2}
```

Options should be documented because they can change semantics, not just
performance.

## Verification

Pass managers can run verification between passes. This catches invalid IR close
to the pass that created it.

Verification is especially useful in long lowering pipelines. Without it, a bad
rewrite may produce invalid IR that only crashes many passes later.

## Analysis Preservation

Analyses can be cached and reused when passes preserve them. If a pass changes
the IR in a way that invalidates an analysis, the pass manager must not reuse the
old result.

This matters for performance and correctness. A stale dominance analysis or
symbol table analysis can lead to wrong transformations.

## IR Printing

IR printing instrumentation lets developers print IR before or after passes.
This is one of the most practical ways to understand a pipeline.

Common debugging questions include:

```text
Pipeline Debugging
├── Which pass introduced this operation?
├── Which pass removed this operation?
├── When did this type change?
├── When did verification start failing?
└── Which pass failed to legalize the IR?
```

IR printing helps answer those questions.

## Crash Reproducer

When a pass crashes, MLIR can generate a reproducer that records the IR and
pipeline needed to reproduce the failure. This is valuable for bug reports and
for reducing failures to small test cases.

A good reproducer lets another developer run the same failing pipeline without
reconstructing the original build system or frontend.

## Testing

Pipelines are often tested with `mlir-opt` and `FileCheck`. A test feeds input
IR to a pipeline and checks that expected operations, types, or diagnostics
appear.

Pipeline tests should check behavior that matters, not every incidental printed
detail.

## Tool Integration

Tools such as `mlir-opt`, project-specific optimizers, compilers, and test
drivers all build pass pipelines. Some expose a user-facing pipeline string.
Others assemble pipelines programmatically in C++.

Understanding the pipeline tells you where a dialect participates in the
compiler.

## Example

```bash
mlir-opt matmul.mlir \
  --pass-pipeline='builtin.module(func.func(canonicalize,cse),convert-linalg-to-loops,canonicalize)'
```

Conceptually:

```text
1. Clean up function bodies
2. Remove common subexpressions
3. Lower linalg operations to loops
4. Clean up the result
```

The order matters. Cleanup before lowering may expose simpler lowering cases.
Cleanup after lowering removes artifacts introduced by conversion.

## Common Mistakes

Do not ignore nesting. A pass may not run at all if placed under the wrong
anchor operation.

Do not assume pass order is interchangeable. Many passes depend on invariants
created by earlier passes.

Do not debug a long pipeline only at the final output. Print IR around the
suspect pass.

## Related Concepts

Pass pipelines connect to [Pass](pass.md), [Analysis](analysis.md),
[Transformation](transformation.md), [Dialect Conversion](dialect-conversion.md),
[Verification](verification.md), and [Tooling](tooling.md).
