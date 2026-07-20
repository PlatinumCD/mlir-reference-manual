# Canonicalization

Canonicalization rewrites equivalent IR into a preferred, simpler, or more
standard form. It is one of the most common cleanup mechanisms in MLIR.

The intuitive model is: **canonicalization makes the IR say the same thing in a
more regular way**.

## Supporting Concepts

```text
Canonicalization
├── Operation Patterns
├── Folding
├── Greedy Rewrite Driver
├── Benefit
├── Fixed Point
├── Local Simplifications
├── Dead Operation Cleanup
├── Pattern Registration
└── Correctness Rule
```

## Operation Patterns

Operations can register canonicalization patterns. These patterns match common
redundant or non-canonical forms and rewrite them.

Examples:

```text
x + 0 -> x
cast(cast(x)) -> cast(x)
transpose(transpose(x)) -> x
```

The exact patterns depend on the dialect and operation.

## Folding

Folding is closely related. It handles very local simplifications, especially
constant cases. Canonicalization can use folding results and pattern rewrites
together.

## Greedy Rewrite Driver

The canonicalizer applies patterns greedily. It repeatedly applies beneficial
patterns until no more patterns match or a configured limit is reached.

This fixed-point behavior is powerful, but patterns must be written carefully
to avoid cycles.

## Benefit

Patterns have benefits that help the rewrite driver choose among matches.
Benefit is not a semantic property; it is a rewrite scheduling hint.

## Local Simplifications

Canonicalization should be local and broadly useful. It should not encode a
large target-specific lowering policy. Good canonicalization makes later passes
easier without surprising them.

## Dead Operation Cleanup

Canonicalization often exposes dead operations. If an operation's result is no
longer used and it has no side effects, it can be erased.

## Pattern Registration

Patterns must be registered with the operation or pass infrastructure. If a
dialect is not loaded or patterns are not registered, the canonicalizer cannot
apply them.

## Correctness Rule

Canonicalization should preserve semantics. It should not be required for basic
correctness. A pipeline should not depend on canonicalization to repair
invalid IR unless that repair is explicitly part of the pipeline design.

## Example

```mlir
%c0 = arith.constant 0 : i32
%sum = arith.addi %x, %c0 : i32
```

A canonicalization pattern can replace `%sum` with `%x` if the operation's
semantics allow it.

## Common Mistakes

Do not put expensive global optimization into canonicalization. Do not write
patterns that alternate between two forms. Do not rely on printed IR being
stable before canonicalization if the dialect intentionally has canonical
forms.

## Related Concepts

Canonicalization connects to [Folding](folding.md), [Rewrite Pattern](rewrite-pattern.md),
[Pattern Rewriter](pattern-rewriter.md), [Pass](pass.md), and
[Transformation](transformation.md).
