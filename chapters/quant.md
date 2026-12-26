# `quant` Dialect

A model stores the byte 5 in a tensor. The corresponding activation
is exactly zero. Is the model corrupt? Not if the tensor uses 5 as
its **zero point**. Copy the same bytes into a tensor with a
different zero point and you change what the model computes without
changing a single bit of storage.

The `quant` dialect keeps this numerical interpretation in the type.
It lets a compiler distinguish moving integer codes, converting
floating-point values to codes, and reconstructing the numbers
those codes stand for. Losing that distinction can shift every value
in a model, including the padding around an image.

## Decode four values

In [codes.mlir](../examples/codes.mlir), each signed eight-bit code
represents a multiple of 0.25. Code 5 is the origin. The type alias
`!q` keeps the function readable.

```mlir
!q = !quant.uniform<i8:f32, 0.25:5>

func.func @restore(%codes: tensor<4xi8>) -> tensor<4xf32> {
  %with_scale = quant.scast %codes : tensor<4xi8> to tensor<4x!q>
  %values = quant.dcast %with_scale : tensor<4x!q> to tensor<4xf32>
  return %values : tensor<4xf32>
}
```

`quant.scast` crosses from the raw storage type into the quantized
type without changing the codes. `quant.dcast` does arithmetic. It
subtracts the zero point and multiplies by the scale, producing
ordinary floating-point values.

| Stored code | After subtracting 5 | Expressed value |
|---|---|---|
| -3 | -8 | -2.0 |
| 0 | -5 | -1.25 |
| 5 | 0 | 0.0 |
| 9 | 4 | 1.0 |

Suppose a convolution expects padding with real zeros. Initializing
the border bytes to zero would supply -1.25 around every edge.
Filling them with code 5 supplies the requested zeros. This is a
good test case because an image can look almost right away from the
border while the padding bug persists.

## Inspect the arithmetic that replaces the casts

```bash
mlir-opt examples/codes.mlir --lower-quant-ops
mlir-opt examples/codes.mlir --lower-quant-ops --canonicalize
```

The first output still has storage casts. One attaches the
interpretation and another exposes the raw representation for the
expanded computation. In the second output those inverse casts
cancel. Look for three operations in order.

1. `arith.sitofp` interprets each stored byte as a signed integer
   and converts it to `f32`.
2. `arith.subf` subtracts a tensor filled with 5.0.
3. `arith.mulf` multiplies by a tensor filled with 0.25.

The order avoids a narrow subtraction. For code -128, subtracting
5 in an eight-bit signed container could not represent -133.
Performing the subtraction in `f32` keeps that intermediate intact.
An integer-only rewrite would have to account for this range as
well.

## Reverse the mapping carefully

To encode 1.0, divide by 0.25 and add 5. This gives code 9.
To encode 1.125 the same calculation gives 9.5. No byte stores half
a code. A pipeline must decide how to round. Depending on the
chosen rule, reconstructing the result might give 1.0 or 1.25.
The [cast definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/IR/QuantOps.td)
leave rounding choices to the lowering. Do not silently assume a
tie-breaking rule when comparing two runtimes.

The full signed byte range here represents values from -33.25 to
30.5. An input of 40 is outside that range. Distinguish the
error from rounding between two representable neighbors from the
error of saturating at a storage bound. A smaller scale improves
resolution but covers a smaller interval for the same codes.

## When a single scale is a poor fit

Imagine two output channels whose typical magnitudes are 0.02 and
20. A shared spacing of 0.25 leaves little detail in the first
channel. A per-axis type can supply a separate scale and zero point
for each channel. The gain in precision comes with a new indexing
obligation. If a transformation transposes the channel axis, it must
carry the parameters to the right axis too.

Choose `quant` when that relationship needs to survive optimization.
At a raw integer interface, use the exact storage type and document
how the other side recovers its parameters. A byte buffer alone
cannot tell the receiving program which of the numbers in the table
is zero.

## Core concepts

### Expressed Type and Storage Type

A quantized type always relates two views of a value.

The expressed type is the type the original computation thinks in. In ML
models, this is commonly `f32`, `f16`, `bf16`, or another floating-point type.

The storage type is the type used to store the quantized value. Common examples
are `i8`, `u8`, `i16`, `u16`, `i32`, and compact floating-point or quantile
storage types.

For example:

```mlir
!quant.uniform<i8:f32, 0.5>
```

This says that values are stored using `i8`, but they express `f32` values.

### Scale and Zero Point

Uniform affine quantization uses this relationship:

```text
expressed_value = (stored_value - zero_point) * scale
```

The scale controls the spacing between representable expressed values. The zero
point tells which storage value represents expressed zero.

For this type:

```mlir
!quant.uniform<i8:f32, 2.0:10>
```

the storage value `10` represents expressed `0.0`, storage value `11`
represents `2.0`, and storage value `9` represents `-2.0`.

If the zero point is omitted, it defaults to zero.

### Storage Bounds

Quantized types can include explicit storage bounds:

```mlir
!quant.uniform<i8<-5:10>:f32, 2.0>
```

The storage type is still `i8`, but the valid quantized range is restricted to
`-5` through `10`. When `lower-quant-ops` lowers a `quant.qcast`, it emits
clamping logic when these bounds are narrower than the default storage range.

### Per-Tensor Quantization

Per-tensor, also called per-layer, quantization uses one scale and zero point
for the whole value:

```mlir
!quant.uniform<i8:f32, 0.25:3>
```

Every element uses the same parameters.

This is the easiest form to understand and the easiest form to lower. For a
ranked tensor, the lowering can splat the scalar scale and zero point across
the tensor shape.

### Per-Axis Quantization

Per-axis, also called per-channel, quantization uses a different scale and zero
point for each slice along one tensor dimension:

```mlir
tensor<2x3x!quant.uniform<i8:f32:1, {0.5:0, 0.25:0, 0.125:0}>>
```

The `:1` says that dimension 1 is the quantized axis. Since dimension 1 has
size 3, the type provides three scale and zero-point entries.

This form is common for neural network weights, where each output channel may
have a different numerical range.

### Sub-Channel Quantization

Sub-channel quantization, also called blockwise quantization, generalizes
per-tensor and per-axis quantization. Instead of assigning parameters to a
whole tensor or a whole channel, it assigns parameters to blocks.

Example:

```mlir
tensor<2x4x!quant.uniform<u8:f32:{0:1, 1:2},
    {{2.0:120, 3.0:127}, {4.0, 5.0}}>>
```

The `{0:1, 1:2}` part says that axis 0 has block size 1 and axis 1 has block
size 2. The nested scale and zero-point list then gives parameters for the
resulting block grid.

This matters for more aggressive compression schemes, especially for weights.

### Calibrated Quantized Types

A calibrated type records an observed expressed range:

```mlir
!quant.calibrated<f32<-1.0:1.0>>
```

This type does not say exactly how to store the value. Instead, it records that
the value is an `f32` whose expected range is `[-1.0, 1.0]`.

Calibration is useful before the compiler has committed to a concrete storage
type, scale, and zero point.

### Any Quantized Types

`!quant.any` is a generic quantized type:

```mlir
!quant.any<i8:f32>
!quant.any<i8>
!quant.any<i8<-8:7>:f32>
```

It can describe storage and optional expressed type information without
committing to a uniform scale or zero point. It is useful as a flexible
stand-in in generic quantization workflows, but most lowering paths require
more specific types such as `!quant.uniform`.

### Quantile Types

`!quant.quantile` represents a lookup-table based quantized storage format:

```mlir
!quant.quantile<ui4:f16, {-1.0, -0.5, 0.0, 0.5, 1.0}, <0:4>>
```

Instead of describing values with a linear scale and zero point, a quantile type
uses a table of floating-point values. The stored value indexes the table.

This is useful for formats such as NF4-style weight compression.

### Casts are Semantic Boundaries

The three operations in this dialect mark view changes:

```text
f32 value           -- quant.qcast -->  !quant.uniform value
!quant.uniform      -- quant.dcast -->  f32 value
!quant.uniform      -- quant.scast -->  raw storage integer
raw storage integer -- quant.scast -->  !quant.uniform value
```

`quant.scast` is intentionally a storage reinterpretation. It does not apply
the scale or zero point. `quant.qcast` and `quant.dcast` are the operations that
perform numerical conversion.

## Operations

::: {.op-index dialect="quant"}
:::

The `quant` dialect defines three operations.

### Cast Operations

| Operation | Meaning |
| --- | --- |
| `quant.qcast` | Quantize cast. Converts a floating-point scalar or tensor to a scalar or tensor with `!quant.uniform` element type. |
| `quant.dcast` | Dequantize cast. Converts a scalar or tensor with `!quant.uniform` element type back to a floating-point scalar or tensor. |
| `quant.scast` | Storage cast. Reinterprets a quantized value as its signless integer storage type, or reinterprets storage values as the corresponding quantized type. |

### `quant.qcast`

`quant.qcast` converts expressed values to quantized values.

Conceptually, it does this:

```text
scaled = expressed_value / scale
stored_float = scaled + zero_point
stored_integer = convert_float_to_integer(stored_float)
stored_integer = clamp(stored_integer, storage_min, storage_max)
quantized_value = reinterpret_as_quantized_type(stored_integer)
```

The operation syntax is:

```mlir
%q = quant.qcast %x : f32 to !quant.uniform<i8:f32, 2.0:10>
```

The input must be floating-point. The result must be a quantized scalar or a
tensor with a quantized element type. For tensors, the input and result must
have the same shape.

### `quant.dcast`

`quant.dcast` converts quantized values back to expressed floating-point values.

Conceptually, it does this:

```text
stored_integer = reinterpret_as_storage_type(quantized_value)
stored_float = convert_integer_to_float(stored_integer)
expressed_value = (stored_float - zero_point) * scale
```

The operation syntax is:

```mlir
%y = quant.dcast %q : !quant.uniform<i8:f32, 2.0:10> to f32
```

The input must be quantized. The result must match the expressed type encoded
in the quantized type.

### `quant.scast`

`quant.scast` moves between the quantized type and the raw storage type.

Example:

```mlir
%q = quant.scast %storage : i8 to !quant.uniform<i8:f32, 2.0>
%i = quant.scast %q : !quant.uniform<i8:f32, 2.0> to i8
```

This is not quantization or dequantization. It is a bit-level or storage-level
view change. The width of the integer storage type must match the storage width
encoded in the quantized type.

`quant.scast` is often left behind by `lower-quant-ops` as the boundary between
quantized semantic values and plain storage values.

## Attributes and Types

`quant` is mostly about types. The operation inventory is small because the
type inventory carries most of the information.

### Type Families

| Type form | Meaning |
| --- | --- |
| `!quant.any<...>` | Generic quantized type with storage type, optional expressed type, and optional storage bounds. |
| `!quant.uniform<storage:expressed, scale[:zeroPoint]>` | Per-tensor uniform affine quantization. |
| `!quant.uniform<storage:expressed:axis, {scale[:zeroPoint], ...}>` | Per-axis uniform affine quantization. |
| `!quant.uniform<storage:expressed:{axis:block, ...}, {{...}}>` | Sub-channel or blockwise uniform affine quantization. |
| `!quant.calibrated<expressed<min:max>>` | Expressed type with observed calibration range. |
| `!quant.quantile<storage:float, {lut}, <min:max>>` | Lookup-table quantized storage format. |

### Storage Type Spelling

Quant storage can use integer storage spelling such as:

```text
i8, u8, i16, u16, i32, u32, si8, ui8
```

It can also use supported low-precision floating-point storage types and
quantile storage types when those implement MLIR's quant storage type
interface.

Storage bounds can narrow the valid storage range:

```mlir
!quant.uniform<i8<-8:7>:f32, 0.25>
```

### Uniform Type Variants

Per-tensor:

```mlir
!quant.uniform<i8:f32, 0.25:3>
```

Per-axis:

```mlir
tensor<2x3x!quant.uniform<i8:f32:1, {0.5:0, 0.25:0, 0.125:0}>>
```

Sub-channel:

```mlir
tensor<2x4x!quant.uniform<u8:f32:{0:1, 1:2},
    {{2.0:120, 3.0:127}, {4.0, 5.0}}>>
```

All three are printed as `!quant.uniform`, but they map to different internal
C++ type classes.

## Transformations

### `lower-quant-ops`

`lower-quant-ops` lowers `quant.qcast` and `quant.dcast` inside `func.func`.

It expands the numerical conversion into core dialect operations:

- `arith` for constants, integer/float casts, add, subtract, multiply, divide,
  min, and max
- `tensor` for shape-aware tensor construction and reshaping
- `shape` for unranked tensor shape handling
- `linalg` for per-axis and sub-channel elementwise lowering

The pass keeps `quant.scast` legal. That means it removes the high-level
numerical casts but still uses storage casts as explicit boundaries between
quantized values and their raw storage types.

For per-tensor quantization, the lowering can use scalar constants or tensor
splats.

For per-axis quantization, the pass materializes scale and zero-point tensors
and emits a `linalg.generic` that indexes the scale and zero point by the
channel dimension.

For sub-channel quantization, the pass materializes multi-dimensional parameter
tensors and emits a `linalg.generic` using affine maps that divide element
indices by block sizes.

### `normalize-quant-types`

`normalize-quant-types` rewrites sub-channel quantized tensor types to simpler
uniform variants when possible.

It performs two important simplifications:

- a sub-channel type with a single scale and zero point becomes a per-tensor
  uniform type
- a sub-channel type whose scale tensor has only one non-one dimension becomes
  a per-axis uniform type

This is useful because per-tensor and per-axis forms are easier and cheaper to
lower than general blockwise forms.

The pass uses dialect conversion. It rewrites function signatures and generic
operations so operands and results use the normalized types.

### `strip-func-quant-types`

`strip-func-quant-types` removes quantized types from function boundaries.

It rewrites function arguments, results, calls, and returns so function
signatures use storage types instead of quantized types. It inserts
`quant.scast` where needed inside the function body to preserve the original
semantic view.

Example intent:

```text
func @f(tensor<4x!quant.uniform<i8:f32, 0.5>>) -> tensor<4x!quant.uniform<i8:f32, 0.5>>
```

becomes a function boundary using:

```text
tensor<4xi8>
```

with `quant.scast` operations at the places where the function body still needs
the quantized type.

This is useful near ABI boundaries, where callers and callees must exchange
ordinary storage values rather than MLIR quantized element types.

## Conversions and lowering

### Quantized Types to Storage Types

`QuantizedType` provides helpers that convert between:

- expressed types and quantized types
- quantized types and storage types
- expressed types and storage types through a quantized type

For example, a type like:

```mlir
tensor<4x!quant.uniform<i8:f32, 1.0>>
```

can be viewed as:

```mlir
tensor<4xf32>
```

or as:

```mlir
tensor<4xi8>
```

depending on whether the compiler is reasoning about expressed values or raw
storage.

### Lowering `quant.qcast`

The lowering of `quant.qcast` depends on the type:

- per-tensor quantization lowers to scalar or tensor arithmetic
- per-axis quantization lowers through `linalg.generic` indexed by channel
- sub-channel quantization lowers through `linalg.generic` indexed by block

For signed storage, the pass uses signed float/integer conversions and signed
clamping. For unsigned storage, it uses unsigned conversions and unsigned
clamping.

### Lowering `quant.dcast`

`quant.dcast` begins by inserting a `quant.scast` from the quantized type to the
storage type. It then expands the dequantization arithmetic:

```text
stored_float = integer_to_float(storage)
adjusted = stored_float - zero_point
result = adjusted * scale
```

For a zero zero-point, the lowering skips the subtraction.

### Lowering Function Boundaries

`strip-func-quant-types` is the dedicated function-boundary lowering path.

It changes function signatures, calls, and returns to storage types while
inserting `quant.scast` materializations as needed. This pass does not lower
all quant operations to arithmetic. Its job is ABI cleanup.

### Relationship to Other Dialects

`quant` frequently appears next to ML dialects such as `tosa`, but it is not
limited to one source dialect. Its lowering passes depend on core MLIR dialects
because the final arithmetic is expressed with normal compiler IR:

```text
quant.qcast / quant.dcast
  -> arith + tensor + shape + linalg + quant.scast
  -> later tensor/linalg/arith lowerings
  -> target-specific IR
```

## More examples

### Scalar Quantize and Dequantize

```mlir
!qalias = !quant.uniform<i8:f32, 2.0:10>

func.func @round_trip(%x : f32) -> f32 {
  %q = quant.qcast %x : f32 to !qalias
  %y = quant.dcast %q : !qalias to f32
  return %y : f32
}
```

`quant.qcast` converts `%x` from the expressed `f32` view to the quantized
storage-backed view. `quant.dcast` converts it back to `f32`.

### Per-Axis Tensor Quantization

```mlir
!qaxis = !quant.uniform<i8:f32:1, {0.5:0, 0.25:0, 0.125:0}>

func.func @per_axis(%x : tensor<2x3xf32>) -> tensor<2x3x!qaxis> {
  %q = quant.qcast %x : tensor<2x3xf32> to tensor<2x3x!qaxis>
  return %q : tensor<2x3x!qaxis>
}
```

The `:1` selects dimension 1 as the channel dimension. Since the tensor shape
is `2x3`, the channel dimension has size 3, so the type provides three scales.

### Storage Cast at a Boundary

```mlir
!qalias = !quant.uniform<i8:f32, 0.25>

func.func @storage_boundary(%storage : tensor<4xi8>) -> tensor<4x!qalias> {
  %q = quant.scast %storage : tensor<4xi8> to tensor<4x!qalias>
  return %q : tensor<4x!qalias>
}
```

This does not perform numerical dequantization. It says that the incoming
`tensor<4xi8>` should now be viewed as a quantized tensor with the metadata in
`!qalias`.

### Calibrated Type

```mlir
!cal = !quant.calibrated<f32<-1.0:1.0>>

func.func @calibrated_value(%x : !cal) {
  return
}
```

This records a floating-point range without yet choosing storage type, scale,
or zero point.

### Sub-Channel Tensor Quantization

```mlir
!qblock = !quant.uniform<u8:f32:{0:1, 1:2},
    {{2.0:120, 3.0:127}, {4.0, 5.0}}>

func.func @sub_channel(%x : tensor<2x4xf32>) -> tensor<2x4x!qblock> {
  %q = quant.qcast %x : tensor<2x4xf32> to tensor<2x4x!qblock>
  return %q : tensor<2x4x!qblock>
}
```

This assigns quantization parameters by block. Axis 0 uses block size 1 and
axis 1 uses block size 2.

## A test for a misplaced channel axis

Take two channels with scales 0.5 and 0.25 and zero points zero.
Give both channels the identical stored code 8. Their answers
should be 4 and 2. A test that uses all-zero codes would hide a
parameter swap. So would using identical scales. After a transpose,
locate the two elements by their original channel identities and
check those same expected values.

This is the quantized analogue of tracking coordinates through a
[change of tensor shape](tensor.md). The values and the mapping
from a coordinate to its parameters must move together.

## Common mistakes

- `quant.scast` is not `quant.dcast`. Storage casting does not multiply by
  scale or subtract zero point.
- `quant.qcast` and `quant.dcast` only operate on `!quant.uniform` types, not
  every quantized type family.
- Per-axis quantization must be wrapped in a tensor type. A scalar cannot have
  a channel axis.
- The number of per-axis scales must match the size of the selected channel
  dimension when that dimension is statically known.
- Sub-channel quantization can be normalized to simpler forms. Do not assume a
  blockwise type will remain blockwise for the whole pipeline.
- `lower-quant-ops` may leave storage casts. Inverse pairs can fold
  during cleanup, as they do in `@restore`.
- Rounding behavior is not fully specified by `quant.qcast` itself. The final
  behavior depends on the lower-level operations or target chosen by the
  pipeline.
- Storage bounds are part of the type. Narrow bounds can add clamp operations
  during lowering.
- Quantized types are usually not a final ABI. Use `strip-func-quant-types`
  when function boundaries need plain storage types.
- `!quant.calibrated` records ranges. It is not the same as a final uniform
  quantization decision.

## Source references

- [`mlir/include/mlir/Dialect/Quant/IR/QuantBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/IR/QuantBase.td)
- [`mlir/include/mlir/Dialect/Quant/IR/QuantOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/IR/QuantOps.td)
- [`mlir/include/mlir/Dialect/Quant/IR/QuantTypes.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/IR/QuantTypes.h)
- [`mlir/include/mlir/Dialect/Quant/IR/QuantDialectBytecode.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/IR/QuantDialectBytecode.td)
- [`mlir/lib/Dialect/Quant/IR/QuantOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/IR/QuantOps.cpp)
- [`mlir/lib/Dialect/Quant/IR/QuantTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/IR/QuantTypes.cpp)
- [`mlir/lib/Dialect/Quant/IR/TypeParser.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/IR/TypeParser.cpp)
- [`mlir/lib/Dialect/Quant/IR/QuantDialectBytecode.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/IR/QuantDialectBytecode.cpp)

Transform source files:

- [`mlir/include/mlir/Dialect/Quant/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/Transforms/Passes.td)
- [`mlir/lib/Dialect/Quant/Transforms/LowerQuantOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/Transforms/LowerQuantOps.cpp)
- [`mlir/lib/Dialect/Quant/Transforms/NormalizeQuantTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/Transforms/NormalizeQuantTypes.cpp)
- [`mlir/lib/Dialect/Quant/Transforms/StripFuncQuantTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/Transforms/StripFuncQuantTypes.cpp)

Utility source files:

- [`mlir/include/mlir/Dialect/Quant/Utils/UniformSupport.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/Utils/UniformSupport.h)
- [`mlir/include/mlir/Dialect/Quant/Utils/FakeQuantSupport.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Quant/Utils/FakeQuantSupport.h)
- [`mlir/lib/Dialect/Quant/Utils/UniformSupport.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/Utils/UniformSupport.cpp)
- [`mlir/lib/Dialect/Quant/Utils/FakeQuantSupport.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Quant/Utils/FakeQuantSupport.cpp)

Useful tests:

- [`mlir/test/Dialect/Quant/ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/ops.mlir)
- [`mlir/test/Dialect/Quant/lower-quant-ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/lower-quant-ops.mlir)
- [`mlir/test/Dialect/Quant/normalize-quant-types.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/normalize-quant-types.mlir)
- [`mlir/test/Dialect/Quant/strip-func-quant-types.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/strip-func-quant-types.mlir)
- [`mlir/test/Dialect/Quant/parse-any.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/parse-any.mlir)
- [`mlir/test/Dialect/Quant/parse-uniform.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/parse-uniform.mlir)
- [`mlir/test/Dialect/Quant/parse-calibrated.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/parse-calibrated.mlir)
- [`mlir/test/Dialect/Quant/quantile-types.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Quant/quantile-types.mlir)
