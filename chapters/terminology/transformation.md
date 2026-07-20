# Transformation

A transformation changes IR. It may simplify IR, restructure it, prepare it for
conversion, optimize it, or make implicit structure explicit.

The intuitive model is: **a transformation changes how the program is written
without necessarily changing what the program means**.

## Supporting Concepts

```text
Transformation
├── Input IR
├── Output IR
├── Rewrite Rules
├── Preconditions
├── Postconditions
├── Canonicalization
├── Simplification
├── Tiling
├── Fusion
├── Normalization
├── Decomposition
└── Tests And Fixed-Point Behavior
```

## Input And Output IR

Every transformation has an input shape and an output shape. Sometimes the
dialects stay the same. Sometimes a transformation introduces helper dialects
or prepares for lowering.

For example, tiling a `linalg` operation may still leave `linalg` operations in
the IR, but with loops and smaller computation tiles around them.

## Rewrite Rules

Transformations may be implemented with rewrite patterns, direct C++ mutation,
interfaces, or larger algorithms. Pattern-based transformations are common
because many local rewrites compose well.

## Preconditions And Postconditions

A transformation may require certain IR conditions. It might expect ranked
tensors, normalized loops, legal types, or known shape information.

Postconditions describe what the transformation guarantees. A pass may promise
that certain operations are gone, loops are normalized, or values have legal
types.

## Canonicalization And Simplification

Canonicalization is a common transformation that rewrites IR into a preferred
form. Simplification removes unnecessary operations or collapses known cases.

```text
x + 0 -> x
reshape(reshape(x)) -> reshape(x)
```

## Tiling, Fusion, Normalization, And Decomposition

Tiling breaks work into smaller pieces. Fusion combines operations to reduce
intermediate data or improve locality. Normalization rewrites structure into a
standard form. Decomposition lowers one complex operation into simpler
operations at roughly the same abstraction level.

## Tests And Fixed-Point Behavior

Transformations need tests because small changes can alter IR structure in
subtle ways. Greedy transformations may run to a fixed point, meaning they keep
applying until no more patterns match.

## Example

Before:

```mlir
%0 = arith.addi %x, %c0 : i32
```

After simplification:

```mlir
// %0 is replaced by %x
```

The operation disappears because adding zero changes nothing.

## Transformation Versus Lowering

Lowering usually moves to a lower-level representation. A transformation may
stay at the same level. Tiling, fusion, and canonicalization are often
transformations rather than full lowerings.

## Common Mistakes

Do not assume every pass is a lowering pass. Do not assume a transformation is
safe just because it produces valid IR; it must preserve semantics under its
preconditions.

## Related Concepts

Transformations connect to [Pass](pass.md), [Rewrite Pattern](rewrite-pattern.md),
[Pattern Rewriter](pattern-rewriter.md), [Canonicalization](canonicalization.md),
[Folding](folding.md), and [Lowering](lowering.md).
