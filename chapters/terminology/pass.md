# Pass

A pass is a compiler action that runs on an operation. Passes are how MLIR
pipelines analyze, rewrite, verify, optimize, and lower IR.

The intuitive model is: **a pass is one compiler step with a declared scope and
job**.

## Supporting Concepts

```text
Pass
├── Name
├── Summary
├── Anchor Operation
├── Options
├── Statistics
├── Dependent Dialects
├── Analyses Used
├── Analyses Preserved
├── Rewrite Patterns
├── Conversion Target
├── Type Converter
├── Pipeline Position
├── Pass Registration
└── Tests
```

## Name And Summary

A pass has a command-line name, such as `canonicalize` or
`convert-scf-to-cf`. The summary explains what it does.

Pass names appear in tools and pipelines:

```bash
mlir-opt input.mlir --canonicalize
```

## Anchor Operation

A pass runs on an anchor operation type. Some passes run on `builtin.module`.
Some run on each `func.func`. Some run on dialect-specific operations.

The anchor matters because it controls what the pass sees. A function pass does
not automatically see sibling functions. A module pass can.

## Options And Statistics

Pass options configure behavior. Statistics count what happened. Options are
useful for experiments and target choices. Statistics are useful for debugging
and measuring transformations.

## Dependent Dialects

If a pass creates operations from a dialect, it should declare that dialect as
a dependency. This ensures the dialect is loaded before the pass tries to build
those operations.

## Analyses Used And Preserved

Passes can request analyses. If a pass modifies IR, it may invalidate analyses.
If it preserves facts, it can say so. This avoids unnecessary recomputation and
keeps the pass manager correct.

## Rewrite Patterns, Conversion Targets, And Type Converters

Many passes are pattern drivers. A canonicalization pass applies rewrite
patterns. A conversion pass applies conversion patterns toward a conversion
target and may use a type converter.

Not every pass uses patterns, but many MLIR transformations are pattern-based.

## Pipeline Position

A pass makes sense at a particular point in a pipeline. Running bufferization
before tensor optimization may miss opportunities. Running LLVM conversion too
early may destroy high-level structure. The same pass can be useful or harmful
depending on position.

## Registration And Tests

Pass registration makes the pass available to tools. Tests usually show the
input IR, pass invocation, and expected output or diagnostics.

## Example

```bash
mlir-opt example.mlir --canonicalize --cse
```

This pipeline first applies canonicalization patterns, then common subexpression
elimination.

## Common Mistakes

Do not assume a pass name tells the whole story. Check options and legality
requirements. Do not assume a pass works on every operation; anchor operation
and dialect legality matter.

## Related Concepts

Passes connect to [Pass Pipeline](pass-pipeline.md), [Analysis](analysis.md),
[Rewrite Pattern](rewrite-pattern.md), [Dialect Conversion](dialect-conversion.md),
[Type Conversion](type-conversion.md), and [Tooling](tooling.md).
