# Analysis

An analysis computes facts about IR without directly changing it. Passes use
analyses to make decisions.

The intuitive model is: **an analysis is cached compiler knowledge**.

## Supporting Concepts

```text
Analysis
├── Input Operation
├── Cached Result
├── Invalidations
├── Preserved Analyses
├── Dominance
├── Call Graph
├── Dataflow Facts
├── Alias Or Side-Effect Facts
└── Use By Passes
```

## Input Operation

An analysis is usually computed for an operation. A dominance analysis might be
computed for a region or operation with regions. A call graph analysis might be
computed for a module.

The analysis scope follows the pass manager's structure.

## Cached Result

Analyses can be cached so multiple passes do not recompute the same facts. This
is important for expensive analyses such as dominance, dataflow, or call graph
information.

## Invalidations

If a pass changes IR, old analysis results may no longer be valid. The pass
manager tracks invalidation. A pass can preserve analyses if it knows its
changes did not affect them.

## Dominance

Dominance analysis answers whether a value definition is guaranteed to be
available at a use. This is essential for SSA correctness and many rewrites.

## Call Graph

A call graph records which callable operations may call which other callable
operations. It is useful for inlining, dead function elimination, and
interprocedural transformations.

## Dataflow Facts

Dataflow analyses propagate information through values and control flow. They
can track constants, liveness, shape facts, type refinements, or other
properties.

## Alias And Side-Effect Facts

Alias analysis and side-effect analysis help passes understand memory behavior.
They answer questions like: could these two references point to the same
storage? Can this operation be moved past that operation?

## Use By Passes

Passes use analyses to avoid guessing. A transformation that moves operations
needs dominance and side-effect information. A conversion may need symbol or
call graph information.

## Example

Suppose a pass wants to move a computation outside a loop. It needs to know that
the computation does not depend on loop-carried values and has no side effects
that would change ordering. Analyses provide those facts.

## Common Mistakes

Do not expect analyses to show up in textual IR. They are compiler-side data.
Do not preserve an analysis after mutating IR unless the analysis result truly
remains valid.

## Related Concepts

Analyses connect to [Pass](pass.md), [Pass Pipeline](pass-pipeline.md),
[Value](value.md), [Side Effects](side-effects.md), [Memory Effects](memory-effects.md),
and [Transformation](transformation.md).
