# MLIR Terminology And Core Concepts

This section explains the core vocabulary used throughout the manual. The
dialect chapters describe specific dialects, but every dialect relies on the
same underlying MLIR ideas: operations, values, types, attributes, regions,
blocks, passes, rewrites, conversions, legality, and lowering.

The goal here is not just to define words. The goal is to make each concept
usable. Every page explains the mental model, the pieces that belong under the
concept, a small example, common mistakes, and how that concept connects to the
rest of MLIR.

## Reading Strategy

Read this section after [What Is MLIR?](../what-is-mlir.md) and before the
dialect chapters if you are new to MLIR. You do not need to memorize every
subtopic on the first pass. Instead, build a rough map:

- operations are the things in the IR;
- values are the SSA edges between operations;
- types describe values;
- attributes and properties store compile-time operation data;
- blocks and regions create nesting and control structure;
- traits and interfaces make generic compiler infrastructure possible;
- passes, analyses, patterns, and conversions change or reason about IR;
- legality, type conversion, and lowering explain how pipelines move between
  dialects.

When a dialect chapter says that an operation has operands, regions, effects,
canonicalization patterns, or conversion support, return to these pages for the
supporting terminology.

## Pages In This Section

1. [Operation](operation.md)
2. [Dialect](dialect.md)
3. [Value](value.md)
4. [Type](type.md)
5. [Attribute](attribute.md)
6. [Block](block.md)
7. [Region](region.md)
8. [Module](module.md)
9. [Symbol](symbol.md)
10. [Function](function.md)
11. [Trait](trait.md)
12. [Interface](interface.md)
13. [Verification](verification.md)
14. [Parsing And Printing](parsing-and-printing.md)
15. [Custom Assembly Syntax](custom-assembly-syntax.md)
16. [Pass](pass.md)
17. [Analysis](analysis.md)
18. [Transformation](transformation.md)
19. [Canonicalization](canonicalization.md)
20. [Folding](folding.md)
21. [Rewrite Pattern](rewrite-pattern.md)
22. [Pattern Rewriter](pattern-rewriter.md)
23. [Dialect Conversion](dialect-conversion.md)
24. [Type Conversion](type-conversion.md)
25. [Legality](legality.md)
26. [Lowering](lowering.md)
27. [Bufferization](bufferization.md)
28. [Shape Inference](shape-inference.md)
29. [Side Effects](side-effects.md)
30. [Memory Effects](memory-effects.md)
31. [Symbol Table](symbol-table.md)
32. [Pass Pipeline](pass-pipeline.md)
33. [Tooling](tooling.md)
34. [Source Map](source-map.md)

## The Big Picture

MLIR is built from a small number of flexible concepts. A dialect defines a
vocabulary. Operations are words in that vocabulary. Types and attributes
describe the data. Regions and blocks give operations nested structure. Traits
and interfaces let generic compiler code understand operations without knowing
every dialect by name. Passes, analyses, rewrite patterns, and conversions are
how the compiler changes IR over time.

That is why the same manual can cover upstream MLIR, StableHLO, IREE, CIRCT,
torch-mlir, ONNX-MLIR, IMEX, and DaCe. The dialects differ, but they are built
on the same conceptual machinery.
