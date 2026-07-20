# Type Conversion

Type conversion is the process of changing the types used by IR while
preserving the meaning of the program. It often appears inside dialect
conversion, but it is important enough to understand separately. Many compiler
transitions are really type transitions: tensors become buffers, abstract
indices become machine integers, domain-specific handles become structs or
pointers, and high-level shaped values become lower-level memory references.

The intuitive model is: **type conversion changes the representation of values,
while dialect conversion changes the vocabulary of operations**.

## Supporting Concepts

```text
Type Conversion
├── Source Type
├── Target Type
├── Type Converter
├── One-To-One Conversion
├── One-To-Many Conversion
├── Dropped Types
├── Converted Operands
├── Materializations
├── Signature Conversion
├── Region Argument Conversion
├── Function Type Conversion
└── Cleanup
```

## Source And Target Types

The source type is the type used before conversion. The target type is the type
used after conversion.

Examples:

```text
tensor<4x4xf32>       -> memref<4x4xf32>
index                 -> i64
!toy.string           -> !llvm.ptr
tuple<i32, f32>       -> i32, f32
```

Some conversions preserve a one-value shape. Others split one high-level value
into multiple low-level values. A tuple-like value might become several SSA
values. A descriptor type might become a pointer plus sizes and strides.

## Type Converter

A type converter is the object that records how types are rewritten. Conversion
patterns use it to ask: "if I see this original type, what target type or types
should I produce?"

The type converter is also responsible for more subtle boundaries, such as block
argument types and function signatures. This makes it a central piece of
non-trivial lowerings.

## One-To-One Conversion

One-to-one conversion maps one source type to one target type.

```text
index -> i64
```

This is the easiest case to reason about. Every value still has a single
replacement value. Most operation rewrites can ask for converted operands and
build a replacement operation with converted result types.

One-to-one conversion can still affect semantics. For example, `index` has MLIR
semantics suitable for platform-dependent indexing, while `i64` is a concrete
integer width. Choosing the wrong target type can make the lowering unsuitable
for a target.

## One-To-Many Conversion

One-to-many conversion maps one source type to several target types.

```text
!my.range -> index, index, index
```

This might represent a range as lower bound, upper bound, and step. It is more
powerful, but it makes rewrites and signatures more complicated. An operation
that used to consume one operand may need to consume several operands after
conversion. A function argument may expand into multiple arguments.

The beginner trap is assuming types are always exchanged one for one. MLIR's
conversion infrastructure is designed to support richer representation changes.

## Dropped Types

Some conversions remove values. This is common for marker tokens, unit-like
types, or compile-time-only constructs that should not exist in the target IR.

Dropped values must be used carefully. If a value represented real runtime
behavior, dropping it is a bug. If it represented only a static marker that has
already been consumed by the lowering, dropping it may be correct.

## Converted Operands

Conversion patterns often receive operands that have already been converted
according to the type converter. This is important because the operation being
rewritten may still have old result types in the IR, but the replacement
operation must be built using target-compatible values.

For example, when rewriting:

```mlir
%r = toy.use %arg : !toy.handle
```

the pattern may receive `%arg` as an `!llvm.ptr` if `!toy.handle` converts to
`!llvm.ptr`.

## Materializations

Materializations are temporary bridge operations used when the conversion needs
to connect old-typed and new-typed values. They are often cast-like operations,
but they are not merely cosmetic. They represent how values cross a type
boundary during conversion.

There are different materialization roles:

```text
Materialization
├── Source materialization
├── Target materialization
└── Argument materialization
```

A robust lowering should minimize unnecessary materializations and remove
leftover casts when they are no longer needed.

## Signature Conversion

Function signatures are a major part of type conversion. If a function argument
type changes, every call site and the function definition must agree.

Before:

```mlir
func.func @scale(%arg0: tensor<4xf32>) -> tensor<4xf32>
```

After buffer-oriented conversion, the interface may become:

```mlir
func.func @scale(%arg0: memref<4xf32>, %out: memref<4xf32>)
```

This is not just a type edit. It changes how results are returned, how buffers
are passed, and how call operations are rewritten.

## Region Argument Conversion

Many operations own regions with block arguments. Loops, conditionals, and
custom control-flow operations may carry values through block arguments.

If a region argument type changes, the terminators and users inside that region
must also make sense after conversion. This is why type conversion frequently
touches control-flow structure.

## Cleanup

Type conversion may leave behind casts, unrealized conversion casts, or
temporary bridge operations. Later canonicalization and reconciliation passes
usually clean them up.

If cleanup fails, it often indicates that the conversion was incomplete or that
some operation still expects the old type world.

## Example

Suppose a dialect has:

```mlir
%0 = toy.length %buffer : !toy.buffer -> index
```

A target ABI may represent `!toy.buffer` as `!llvm.ptr` and `index` as `i64`.
The conversion must update both the operand and result:

```text
!toy.buffer -> !llvm.ptr
index       -> i64
toy.length  -> llvm-compatible implementation
```

The operation rewrite and the type conversion must agree. If only the operation
changes but the types do not, the result is not valid target IR.

## Common Mistakes

Do not treat type conversion as a search-and-replace over type strings. Types
appear in operands, results, block arguments, function signatures, attributes,
regions, and sometimes symbol references.

Do not forget one-to-many conversions. They are common in ABI lowering.

Do not leave materializations unexamined. They are useful during conversion, but
leftover conversion casts can signal an unfinished transition.

## Related Concepts

Type conversion connects to [Dialect Conversion](dialect-conversion.md),
[Legality](legality.md), [Lowering](lowering.md), [Function](function.md),
[Region](region.md), and [Pass Pipeline](pass-pipeline.md).
