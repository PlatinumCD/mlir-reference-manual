# Dialect Conversion

Dialect conversion is MLIR's framework for changing IR from one set of dialects
to another while checking that the result satisfies a target legality policy.
It is used for lowering, but it is more precise than the casual phrase "lower
this dialect." A conversion does not simply run rewrites. It runs rewrites under
rules that say which operations and types are allowed to remain.

The intuitive model is: **dialect conversion is a supervised migration from one
IR vocabulary to another vocabulary**.

## Supporting Concepts

```text
Dialect Conversion
├── Source IR
├── Conversion Target
├── Legal Operations
├── Illegal Operations
├── Dynamic Legality
├── Conversion Patterns
├── Type Converter
├── Materializations
├── Signature Conversion
├── Full Conversion
├── Partial Conversion
├── Analysis Conversion
├── Recursive Legality
└── Diagnostics
```

## Source IR

The source IR is the IR before conversion. It may contain high-level operations
from dialects such as `linalg`, `tensor`, `scf`, `gpu`, or a project-specific
dialect. The source IR usually expresses the program in a form that is
convenient for analysis or transformation, but not yet suitable for the next
compiler stage.

For example, a tensor program may begin with `linalg.matmul` because that
operation says "matrix multiplication" directly. Later stages may need loops,
vector operations, GPU operations, or LLVM operations instead.

## Conversion Target

The conversion target defines the destination rules. It says which dialects,
operations, and sometimes operation instances are legal.

An operation can be:

```text
Operation Legality
├── Always legal
├── Always illegal
├── Dynamically legal
└── Unknown
```

Always-legal operations may remain unchanged. Always-illegal operations must be
rewritten. Dynamically legal operations may remain only if a predicate says the
particular instance is acceptable.

This distinction is important because a conversion is not merely about operation
names. An operation may be legal only after its operands, results, attributes, or
regions satisfy the target representation.

## Legal And Illegal Operations

If the target marks `arith`, `cf`, and `func` as legal, then those dialects can
remain after conversion. If it marks a custom dialect as illegal, every operation
from that dialect must be converted or erased.

For example:

```text
Source:  toy.print, toy.add, arith.constant
Target:  arith and func are legal; toy is illegal
Result:  toy.print and toy.add must disappear
```

The conversion succeeds only if every illegal operation is replaced with legal
IR or removed in a semantics-preserving way.

## Dynamic Legality

Dynamic legality handles cases where the operation name is not enough. A
`func.func` operation may be legal only when its argument and result types have
already been converted. A `memref.load` may be legal only for a supported memory
space. A `vector.transfer_read` may be legal only when the vector rank matches a
backend constraint.

Dynamic legality is how the conversion target says: "this operation is allowed,
but only in this shape."

## Conversion Patterns

Conversion patterns are rewrite patterns that participate in dialect
conversion. They match illegal or dynamically illegal operations and replace
them with operations that move the IR closer to legality.

A simple pattern might rewrite:

```text
toy.neg %x
```

into:

```text
%zero = arith.constant 0 : i32
%neg = arith.subi %zero, %x : i32
```

If `toy.neg` is illegal and `arith.subi` is legal, the pattern helps the
conversion succeed.

## Type Converter

Many conversions also change types. A tensor-level stage may use
`tensor<4x4xf32>`, while a bufferized stage may use `memref<4x4xf32>`. A target
ABI may require converting `index` to `i64`. A custom dialect may lower a domain
type into several primitive values.

The type converter records these type mappings and lets conversion patterns ask
for converted operand and result types. It also participates in function
signature conversion and region argument conversion.

## Materializations

Materializations are bridging operations inserted when values need to cross
between old and new type worlds. Source materializations, target
materializations, and argument materializations cover different points in the
conversion process.

For a beginner, the key idea is: if a rewrite expects a converted value but only
an old-typed value exists, MLIR may need a temporary cast-like operation to keep
the IR connected during conversion.

Materializations should not be treated as magic. A bad materialization can hide
an incomplete conversion or leave awkward casts that must be cleaned later.

## Signature Conversion

Function-like operations and region-owning operations often have block
arguments. If types change, their signatures must change too. Signature
conversion updates function inputs, function outputs, region arguments, and
sometimes terminators that yield values from regions.

This is why type conversion is more than replacing result types on individual
operations. The type of a value can be part of a larger control-flow or symbol
boundary.

## Full, Partial, And Analysis Conversion

Full conversion requires all operations in the converted IR to be legal. This is
appropriate when crossing a hard stage boundary, such as "after this pass, no
operations from the source dialect may remain."

Partial conversion allows some operations to remain if they are legal according
to the target. This is useful for progressive lowering, where one pass removes
some high-level constructs but intentionally leaves others for later passes.

Analysis conversion checks whether conversion would be possible without
mutating the IR. It is useful for planning, diagnostics, or conditional
pipelines.

## Recursive Legality

Recursive legality lets an operation be considered legal together with its
nested contents. This matters for container operations. If a module-like or
function-like operation is marked recursively legal, the conversion driver does
not need to inspect and legalize every nested operation under it.

Use this carefully. Recursive legality is a strong statement: it says the entire
nested region is acceptable as-is for the target.

## Example

Imagine a custom `toy.square` operation:

```mlir
%y = toy.square %x : i32
```

A conversion to arithmetic IR could define:

```text
Target:
  legal dialects: arith, func, builtin
  illegal dialects: toy

Pattern:
  toy.square %x  ->  arith.muli %x, %x
```

The converted IR becomes:

```mlir
%y = arith.muli %x, %x : i32
```

The rewrite alone is simple. The dialect conversion framework is valuable
because it verifies the larger promise: after conversion, no illegal `toy`
operation remains.

## Common Mistakes

Do not confuse a conversion pattern with an ordinary canonicalization pattern.
Conversion patterns operate under legality rules and often need converted
operands or converted types.

Do not mark operations legal too broadly. If an operation is only valid after
its types or attributes meet target constraints, use dynamic legality.

Do not ignore region arguments and function signatures. Type conversion often
fails at boundaries, not inside the obvious arithmetic operations.

## Related Concepts

Dialect conversion connects to [Rewrite Pattern](rewrite-pattern.md),
[Pattern Rewriter](pattern-rewriter.md), [Type Conversion](type-conversion.md),
[Legality](legality.md), [Lowering](lowering.md), and [Pass Pipeline](pass-pipeline.md).
