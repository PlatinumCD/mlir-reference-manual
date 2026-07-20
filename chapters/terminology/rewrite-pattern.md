# Rewrite Pattern

A rewrite pattern matches a piece of IR and replaces it with another piece of
IR. Patterns are the building blocks of many MLIR transformations.

The intuitive model is: **a rewrite pattern is a local compiler rule:
"when you see this, rewrite it like that."**

## Supporting Concepts

```text
Rewrite Pattern
├── Root Operation
├── Match Logic
├── Rewrite Logic
├── Benefit
├── Bounded Recursion
├── Pattern Set
├── Greedy Application
├── Conversion Application
└── Failure Diagnostics
```

## Root Operation

Most patterns are rooted on an operation type. The pattern driver tries the
pattern when it sees that operation.

For example, a pattern rooted on `arith.addi` may simplify additions with zero.

## Match Logic

Match logic checks whether the pattern applies. It may inspect operands,
attributes, result types, users, surrounding operations, or interfaces.

A good matcher is precise. It should reject cases where the rewrite would not
be semantics-preserving.

## Rewrite Logic

Rewrite logic uses a pattern rewriter to modify IR. It may replace the root
operation, create new operations, erase operations, split blocks, or update
regions.

## Benefit

Benefit tells the driver which pattern is preferred when multiple patterns
match. Higher benefit patterns may run first.

Benefit is a scheduling tool, not a correctness proof.

## Bounded Recursion

Some patterns can apply recursively in a controlled way. Others may accidentally
rewrite an operation into a form that matches the same pattern forever. Pattern
authors must avoid unbounded rewrite cycles.

## Pattern Set

Patterns are collected into sets. Passes populate pattern sets, then hand them
to a rewrite driver.

Many dialects expose helper functions like "populate canonicalization patterns"
or "populate conversion patterns."

## Greedy Application

Greedy rewrite drivers apply patterns until no more matches exist or a limit is
reached. This is common for canonicalization and cleanup.

## Conversion Application

Dialect conversion uses patterns too, but under a legality target. A conversion
pattern is successful only if it helps make the IR legal under the conversion
rules.

## Failure Diagnostics

Patterns can fail to match. In conversion, failure diagnostics are important
because they explain why an illegal operation could not be converted.

## Example

```text
match:  arith.addi %x, %zero
rewrite: replace with %x
```

The root operation is `arith.addi`. The match checks whether one operand is a
zero constant. The rewrite replaces the add result with the other operand.

## Common Mistakes

Do not mutate IR directly inside a pattern without the rewriter. Do not write
patterns that erase operations still needed by users. Do not rely on pattern
application order for correctness unless the driver and benefits guarantee it.

## Related Concepts

Rewrite patterns connect to [Pattern Rewriter](pattern-rewriter.md),
[Canonicalization](canonicalization.md), [Dialect Conversion](dialect-conversion.md),
[Transformation](transformation.md), and [Pass](pass.md).
