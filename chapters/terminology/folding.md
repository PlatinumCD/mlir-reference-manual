# Folding

Folding is local operation simplification. It often replaces operations with
constant attributes or existing values.

The intuitive model is: **folding answers "can this operation be simplified
right here?"**

## Supporting Concepts

```text
Folding
├── Fold Hook
├── FoldAdaptor
├── Attribute Operands
├── Constant Results
├── Identity Results
├── Constant-Like Operations
├── Materialization
└── Interaction With Canonicalization
```

## Fold Hook

Operations can define fold hooks. A fold hook inspects operands and attributes
and returns a simpler result when possible.

For example, an add operation might fold if both operands are constants.

## FoldAdaptor

A fold adaptor provides folded operand information. Instead of only seeing SSA
operands, the folder can see whether operands are known constant attributes.

This lets the folder compute results without rewriting large regions.

## Attribute Operands

When an operand is produced by a constant-like operation, folding may expose its
attribute value. The folder can use that attribute to compute a new constant
attribute.

## Constant Results

If all inputs are known constants, an operation may fold to a constant result:

```text
2 + 3 -> 5
```

The result is often represented as an attribute that can later be materialized
as a constant operation.

## Identity Results

Some folds return an existing value instead of a new constant:

```text
x + 0 -> x
reshape(x) where shape is unchanged -> x
```

This is useful because no new operation is needed.

## Constant-Like Operations

Constant-like operations bridge attributes and SSA values. A folded attribute
may need to become an SSA value again, so the dialect must know how to create
the right constant operation.

## Materialization

Materialization creates an operation for a folded attribute result. For
example, an integer attribute may be materialized as `arith.constant`.

## Interaction With Canonicalization

Folding is often run by canonicalization and other rewrite drivers. Folding is
usually simpler and more local than general rewrite patterns, but the two
mechanisms work together.

## Example

Input:

```mlir
%a = arith.constant 2 : i32
%b = arith.constant 3 : i32
%c = arith.addi %a, %b : i32
```

After folding, `%c` can become a constant `5`.

## Common Mistakes

Do not put broad pattern rewrites into a fold hook. Folding should be local.
Do not forget materialization: a folded attribute is not automatically an SSA
value unless the dialect can create a constant-like operation.

## Related Concepts

Folding connects to [Attribute](attribute.md), [Operation](operation.md),
[Canonicalization](canonicalization.md), [Rewrite Pattern](rewrite-pattern.md),
and [Pattern Rewriter](pattern-rewriter.md).
