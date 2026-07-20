# Verification

Verification checks that MLIR is structurally and semantically valid. It is the
compiler's first line of defense against malformed IR.

The intuitive model is: **verification is the type checker plus structural
rule checker for MLIR**.

## Supporting Concepts

```text
Verification
├── Operation Verifier
├── Trait Verification
├── Region Verification
├── Type Verification
├── Attribute Verification
├── Symbol Verification
├── Dominance Verification
├── Terminator Verification
├── Diagnostic Emission
├── `verify-diagnostics` Tests
└── Pass Pipeline Safety
```

## Operation Verifier

An operation verifier checks operation-specific rules. For example, an
operation may require matching operand types, a non-empty region, a valid
symbol reference, or a particular attribute.

```mlir
%0 = arith.addi %a, %b : i32
```

The verifier ensures the operands and result make sense for integer addition.

## Trait Verification

Traits can generate or contribute verification. If an operation declares that
all operands and results must have the same type, trait verification enforces
that.

This keeps common rules reusable.

## Region And Terminator Verification

Regions have structural rules. A function body must end correctly. An `scf.for`
body must yield the right values. A block in a CFG region must have an
appropriate terminator.

Terminator verification is especially important because invalid control flow
can make later passes unsafe.

## Type And Attribute Verification

Custom types and attributes verify their parameters. A type might require a
positive width. An attribute might require a known enum value or consistent
shape metadata.

This means invalid metadata can be rejected before it corrupts later compiler
logic.

## Symbol Verification

Symbol verification checks symbol names, symbol table structure, and symbol
references. If an operation references `@callee`, the referenced symbol must
exist in the correct symbol table and often must have the expected kind.

## Dominance Verification

Dominance verification checks value visibility. A value cannot be used where it
is not defined or does not dominate the use.

```mlir
// Invalid in ordinary SSA: using a value before it is defined.
%1 = arith.addi %0, %0 : i32
%0 = arith.constant 1 : i32
```

MLIR's real dominance rules are more subtle because of regions and control
flow, but the principle is the same.

## Diagnostic Emission

Verifiers emit diagnostics explaining what is wrong. Good diagnostics are
important because MLIR is often developed through small failing test cases.

## `verify-diagnostics` Tests

MLIR tests often intentionally contain invalid IR and use `verify-diagnostics`
to check that the compiler reports the expected error. This tests verifier
behavior directly.

## Pass Pipeline Safety

Passes usually run with verification before or after transformations. A pass
that produces invalid IR can break later passes in confusing ways. Verification
localizes the problem.

## Common Mistakes

Do not treat verification as optional documentation. It defines what IR is
legal. Do not assume a successful parse means valid IR; parsing and
verification are related but separate steps.

## Related Concepts

Verification connects to [Operation](operation.md), [Trait](trait.md),
[Type](type.md), [Attribute](attribute.md), [Region](region.md),
[Symbol](symbol.md), and [Pass Pipeline](pass-pipeline.md).
