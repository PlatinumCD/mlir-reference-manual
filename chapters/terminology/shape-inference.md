# Shape Inference

Shape inference is the process of determining the shapes of shaped values such
as tensors and memrefs. It can prove dimensions statically, propagate dynamic
dimension relationships, or compute result types from operand types and
attributes.

The intuitive model is: **shape inference teaches the compiler what size values
have without running the program**.

## Supporting Concepts

```text
Shape Inference
├── Static Shape
├── Dynamic Shape
├── Ranked Type
├── Unranked Type
├── Element Type
├── Dimension Values
├── InferTypeOpInterface
├── Reified Shapes
├── Shape Constraints
├── Verification
├── Canonicalization
└── Runtime Checks
```

## Static Shape

A static shape has dimensions known at compile time.

```mlir
tensor<4x8xf32>
```

The compiler knows this tensor has 4 rows and 8 columns. Static shapes are
valuable because they enable specialization, unrolling, layout decisions, and
early error checking.

## Dynamic Shape

A dynamic shape has one or more dimensions not known statically.

```mlir
tensor<?x8xf32>
```

The compiler knows the second dimension is 8, but the first dimension is a
runtime value. Dynamic shapes make IR more general, but many optimizations need
additional reasoning before they can fire.

The `?` does not mean unknown forever. It means "not encoded as a static
dimension in this type."

## Ranked And Unranked Types

A ranked tensor has a known number of dimensions:

```mlir
tensor<?x8xf32>
```

The rank is 2, even though one dimension is dynamic.

An unranked tensor does not encode the number of dimensions:

```mlir
tensor<*xf32>
```

Unranked types are harder to optimize because the compiler cannot even assume
how many dimensions exist.

## Element Type

Shape inference usually preserves or computes the element type too. A shape is
not the whole type. These two tensors have the same shape but different element
types:

```mlir
tensor<4x8xf32>
tensor<4x8xi32>
```

Operations often infer result shape and result element type from different
pieces of information.

## Dimension Values

Dynamic dimensions are often represented by SSA values. An operation may produce
or consume dimension values that describe runtime sizes.

For example, extracting a dynamic dimension can produce an `index` value:

```mlir
%d0 = tensor.dim %arg, %c0 : tensor<?x8xf32>
```

Shape inference can use relationships between these dimension values even when
the dimension is not statically known.

## InferTypeOpInterface

`InferTypeOpInterface` lets an operation define how its result types can be
inferred from its operands, attributes, regions, and context. Generic tools can
then ask the operation to infer types without knowing the operation's exact
semantics.

This is especially useful for builders, parsers, canonicalization, and passes
that need to update result types after rewriting operations.

## Reified Shapes

Reification turns shape knowledge into explicit IR values. An operation may be
able to say: "the shape of my result is represented by these SSA values."

This matters when dynamic shapes must be passed to runtime code, used for
allocations, or checked before lowering.

Shape inference answers what the compiler can know. Shape reification provides
values that the IR can compute or carry.

## Shape Constraints

Some operations require shape relationships:

```text
Shape Constraints
├── Equal ranks
├── Equal dimensions
├── Broadcast-compatible dimensions
├── Static dimension divisibility
├── Reshape element-count preservation
└── Layout compatibility
```

For example, a reshape must preserve the total number of elements unless the
operation explicitly allows otherwise. A matrix multiplication requires inner
dimensions to match.

## Verification

Verifiers enforce shape constraints that must always hold. If an operation says
two dimensions must be equal, the verifier should reject IR that violates that
rule when the violation is statically visible.

Verification is not the same as inference. Inference computes or propagates
types. Verification checks whether the operation is valid.

## Canonicalization

Shape inference feeds canonicalization. If a dynamic dimension becomes known to
be constant, operations depending on that dimension may simplify. If a reshape
is known to be an identity reshape, it may be removed.

Shape reasoning often turns "unknown-looking" IR into simpler IR.

## Runtime Checks

Not all shape facts are statically provable. A compiler may need runtime checks
for dimensions that must match but are only known at execution time.

Whether MLIR inserts those checks depends on the dialect, lowering path, and
runtime model. Some pipelines assume inputs satisfy shape contracts. Others
generate explicit checks.

## Example

Given:

```mlir
%0 = tensor.cast %arg : tensor<4x?xf32> to tensor<?x?xf32>
```

The result type loses static information. A later canonicalization or inference
step may be able to recover that the first dimension is 4 if it can trace the
source type safely.

For a reshape:

```text
tensor<2x3xf32> -> tensor<6xf32>
```

shape inference can verify that both types contain six elements.

## Common Mistakes

Do not confuse dynamic with unknowable. Dynamic dimensions may still be related
to SSA values and constraints.

Do not ignore rank. Knowing the rank is often enough for many transformations
even when some dimensions are dynamic.

Do not treat shape inference as optional metadata. In tensor programs, shape
knowledge often determines whether lowering is possible.

## Related Concepts

Shape inference connects to [Type](type.md), [Value](value.md),
[Verification](verification.md), [Canonicalization](canonicalization.md),
[Bufferization](bufferization.md), and [Lowering](lowering.md).
