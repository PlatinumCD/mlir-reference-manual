# Type

A type describes what kind of value an operation consumes or produces. Types
are one of the main ways MLIR keeps IR precise.

The intuitive model is: **a type is the static shape of a value's meaning**.
It tells the compiler whether a value is an `i32`, a tensor, a memref, a vector,
a token, a function type, a target-specific object, or a custom dialect type.

## Supporting Concepts

```text
Type
├── Syntax
├── Storage And Uniquing
├── Parameters
├── Parser
├── Printer
├── Verifier
├── Builtin Types
├── Dialect Types
├── Shaped Types
├── Function-Like Types
├── Element Types
├── Type Interfaces
├── Type Conversion
└── C++ TypeDef
```

## Syntax

Types appear after colons in textual MLIR:

```mlir
%0 = arith.constant 42 : i32
%1 = tensor.empty() : tensor<4x8xf32>
%2 = memref.alloc() : memref<?xf32>
```

The syntax can be builtin, such as `i32`, or dialect-qualified, such as a
custom type owned by a dialect.

## Storage, Uniquing, And Parameters

MLIR types are uniqued inside an MLIR context. If two types have the same
structure and parameters, they generally refer to the same type object.

Parameters are the data that define a type. For `tensor<4x8xf32>`, the
parameters include rank, dimensions, and element type. For a custom dialect
type, parameters might include a symbol name, layout, encoding, or memory
space.

## Parser, Printer, And Verifier

Custom types can define parser and printer hooks. The parser turns textual type
syntax into a type object. The printer turns the type object back into text.
The verifier checks that the parameters are valid.

For example, a tensor dimension cannot be arbitrary text. A custom hardware
type might require a positive bit width. A dialect-specific layout type might
require consistent dimension metadata.

## Builtin And Dialect Types

Builtin types are shared across MLIR: integers, floats, `index`, tensors,
memrefs, vectors, tuples, function types, and several implementation-facing
types.

Dialect types are owned by a dialect. They exist when a domain needs semantics
that builtin types cannot express. Examples include runtime handles, hardware
types, token-like objects, or layout-rich tensor encodings.

## Shaped Types And Element Types

Tensors, memrefs, and vectors are shaped types. They combine shape information
with an element type.

```mlir
tensor<4x?xf32>
memref<16xi8>
vector<8xf16>
```

The element type is `f32`, `i8`, or `f16`. The shape tells the compiler the
rank and dimensions. A `?` means the dimension is dynamic.

## Function-Like Types

Function types describe inputs and results:

```mlir
(i32, i32) -> i32
```

Function-like operations often use these types but may store argument/result
attributes separately.

## Type Interfaces

Type interfaces expose behavior. A type might implement an interface that says
it is shaped, has an element type, carries layout information, or participates
in a particular conversion.

## Type Conversion

Types often change during lowering. For example:

```text
tensor<4xf32> -> memref<4xf32>
index -> i64
func type -> LLVM function type
```

Type conversion must be coordinated with operation conversion. If an operation
still expects the old type, the compiler may need materialization operations or
signature conversion.

## Common Mistakes

Do not treat types as comments. Operation verifiers, conversions, and passes
depend on them. Do not assume two shaped types are equivalent because they have
the same element type. `tensor<4xf32>` and `memref<4xf32>` describe different
semantics.

## Related Concepts

Types connect to [Value](value.md), [Operation](operation.md),
[Attribute](attribute.md), [Type Conversion](type-conversion.md),
[Bufferization](bufferization.md), and [Shape Inference](shape-inference.md).
