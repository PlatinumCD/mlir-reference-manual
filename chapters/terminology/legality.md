# Legality

Legality is the rule system used by dialect conversion to decide whether an
operation is acceptable after a conversion step. It answers a direct question:
"Is this operation allowed to remain in the IR at this point in the pipeline?"

The intuitive model is: **legality is the compiler pipeline's definition of
what finished means for a conversion**.

## Supporting Concepts

```text
Legality
├── Legal Dialect
├── Legal Operation
├── Illegal Dialect
├── Illegal Operation
├── Dynamic Legality
├── Unknown Operations
├── Recursive Legality
├── Type Legality
├── Target Invariants
├── Full Conversion
└── Partial Conversion
```

## Legal Dialects And Operations

A legal dialect is allowed to remain after conversion. If a target marks the
`arith` dialect legal, then operations such as `arith.addi` and
`arith.constant` may stay.

A legal operation is allowed even if the entire dialect is not broadly marked
legal. This is useful when a lowering wants to keep a small number of operations
from a dialect but reject the rest.

For example:

```text
Legal dialects: arith, func, builtin
Legal ops:      tensor.empty
Illegal ops:    linalg.matmul
```

This target permits arithmetic and functions, permits one tensor operation, and
requires `linalg.matmul` to be rewritten.

## Illegal Dialects And Operations

Illegal operations must be converted or removed. Marking a dialect illegal is a
strong way to say that a stage boundary has been crossed.

For example, after lowering a project-specific dialect, you may want no
`toy.*` operations to remain:

```text
Illegal dialect: toy
```

If any `toy` operation is still present after conversion, the conversion fails.
That failure is useful. It prevents the compiler from silently producing IR that
later stages do not understand.

## Dynamic Legality

Dynamic legality checks the actual operation instance. The operation name alone
is not always enough.

A `func.func` operation might be legal only if:

```text
Function Legality
├── Argument types are converted
├── Result types are converted
├── Region body contains legal operations
└── Visibility or ABI constraints are valid
```

A `vector.transfer_read` might be legal only for vectors of a certain rank. A
GPU operation might be legal only when its address spaces are supported. Dynamic
legality lets a conversion target express these facts.

## Unknown Operations

An unknown operation is one that the conversion target has not explicitly
classified. Conversion targets can treat unknown operations as legal or illegal
depending on the intended strictness.

Strict targets are safer for hard lowering boundaries because they reject
anything unexpected. More permissive targets can be useful for partial
conversion, experimentation, or pipelines that intentionally preserve unknown
extension dialects.

The risk of a permissive target is accidentally declaring success while
unsupported IR remains.

## Recursive Legality

Recursive legality marks an operation and its nested contents as legal together.
This is useful for containers that should not be inspected during a particular
conversion.

For example, a pass might convert only top-level declarations and leave function
bodies untouched. In that case, recursively legal function operations can
prevent the converter from descending into their regions.

Recursive legality should be used deliberately. It can hide illegal nested IR if
the target is supposed to validate the whole module.

## Type Legality

Legality often depends on types. An operation may be legal only after all of its
operands and results use target types.

For example:

```mlir
%0 = arith.addi %a, %b : index
```

This might be legal early in an MLIR pipeline. If the target requires machine
integer widths, the same operation may be dynamically illegal until its type is
converted:

```mlir
%0 = arith.addi %a, %b : i64
```

The operation name did not change. The legality did.

## Target Invariants

Legality captures target invariants. These invariants may include operation
sets, type sets, memory spaces, ABI rules, region structure, symbol visibility,
or backend-specific constraints.

A good legality definition is precise enough to catch unsupported IR and broad
enough to avoid forcing irrelevant rewrites.

## Full And Partial Conversion

Full conversion requires the entire converted scope to be legal. This is useful
when the output is handed to a backend or to a later pipeline that assumes a
specific IR shape.

Partial conversion requires only illegal operations to be rewritten. Legal
operations may remain, and the target may intentionally allow mixed-dialect IR.

Most MLIR lowering pipelines use a sequence of partial conversions followed by
stricter stages.

## Example

Consider this IR:

```mlir
%0 = toy.square %x : i32
%1 = arith.addi %0, %x : i32
```

If the target marks `arith` legal and `toy` illegal, the first operation must be
rewritten. If a pattern rewrites `toy.square` into `arith.muli`, the final IR is
legal:

```mlir
%0 = arith.muli %x, %x : i32
%1 = arith.addi %0, %x : i32
```

Legality is what lets the conversion driver know that it is done.

## Common Mistakes

Do not make everything legal just to get a conversion to pass. That removes the
main safety check.

Do not make legality depend only on dialect names when types, attributes, or
regions also matter.

Do not use recursive legality unless preserving nested IR is intentional.

## Related Concepts

Legality connects to [Dialect Conversion](dialect-conversion.md),
[Type Conversion](type-conversion.md), [Lowering](lowering.md),
[Verification](verification.md), and [Pass Pipeline](pass-pipeline.md).
