# Trait

A trait is a reusable static property attached to an operation. Traits express
common constraints or behavior without requiring every operation to implement
the same logic from scratch.

The intuitive model is: **a trait is a label with compiler meaning**.

## Supporting Concepts

```text
Trait
├── Structural Constraint
├── Semantic Marker
├── Verification Hook
├── Parser Or Printer Implication
├── Examples
│   ├── NoSideEffect
│   ├── SameOperandsAndResultType
│   ├── IsTerminator
│   └── IsolatedFromAbove
└── Generic Pass Visibility
```

## Structural Constraint

Some traits describe operation shape. An operation may have one region, zero
results, a required terminator role, or matching operand and result types.

Traits can generate verification code. For example, a trait may require that
all operands and results have the same type.

## Semantic Marker

Some traits mark semantic behavior. A side-effect-free operation can be moved
or deleted more freely than an operation with unknown side effects. A terminator
operation must appear at the end of a block.

Traits do not always tell the whole story, but they give generic
infrastructure useful facts.

## Verification Hook

Traits can participate in verification. If an operation declares a trait and
does not satisfy it, the verifier can reject the operation.

This means traits are not only documentation. They are part of the operation's
validity contract.

## Parser Or Printer Implication

Some traits imply structural facts that affect parsing or printing. For
example, an operation with a known number of regions or operands can use a more
compact declarative assembly format.

## Common Examples

`IsTerminator` means an operation terminates a block. `IsolatedFromAbove` means
nested operations cannot freely capture values from outside. Type-matching
traits express repeated type constraints. Side-effect traits help
canonicalization and dead code elimination.

## Generic Pass Visibility

Generic passes use traits to avoid operation-specific special cases. Dead code
elimination, inlining, canonicalization, and region simplification all benefit
from traits.

## Example

```mlir
func.func @f() {
  return
}
```

`func.return` is a terminator. Its terminator-like behavior is understood by
region and block verification.

## Trait Versus Interface

A trait is mostly static: it says the operation has a property. An interface is
an API: it lets the compiler call methods on the operation. If the compiler
needs detailed dynamic answers, use an interface. If it needs a simple
structural marker, a trait may be enough.

## Common Mistakes

Do not treat traits as comments. They affect verification and transformations.
Do not assume a trait can express every behavior. Complex behavior usually
belongs in an interface or custom verifier.

## Related Concepts

Traits connect to [Operation](operation.md), [Interface](interface.md),
[Verification](verification.md), [Canonicalization](canonicalization.md), and
[Side Effects](side-effects.md).
