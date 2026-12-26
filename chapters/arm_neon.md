# `arm_neon` Dialect

Four small filters each use four signed byte coefficients. You
want four scores, each with its own starting bias. You could
write sixteen multiplies and a tree of additions. On a suitable
Arm target the more useful observation is that the reductions
occur in **four independent groups of four**. That grouping is
exactly what a signed dot-product instruction can consume.

The `arm_neon` dialect models fixed-width Arm SIMD operations.
SIMD means one instruction processes multiple pieces of data.
The choice of instruction fixes how the lanes interact. The
dialect is useful when you are implementing or inspecting that
choice, not simply because an application happens to run on an
Arm processor.

## Compute four answers on paper

The [dot.mlir](../examples/dot.mlir) test uses this function.
Each row is an independent pair of inputs. The accumulator
contains the four initial scores.

```mlir
func.func @dot2d(%acc: vector<4xi32>,
                 %lhs: vector<4x4xi8>,
                 %rhs: vector<4x4xi8>) -> vector<4xi32> {
  %0 = arm_neon.2d.sdot %acc, %lhs, %rhs
    : vector<4x4xi8>, vector<4x4xi8> to vector<4xi32>
  return %0 : vector<4xi32>
}
```

For row `r`, start at `acc[r]` and add the four products
`lhs[r, j] * rhs[r, j]`. The elements are **signed** bytes;
the accumulation is in 32-bit lanes. The second row deliberately
contains a negative value.

| Row | Left | Right | Initial | Sum of products | Answer |
|---:|---|---|---:|---:|---:|
| 0 | 1, 2, 3, 4 | 1, 2, 3, 4 | 10 | 30 | 40 |
| 1 | -1, 2, 1, 4 | 4, 3, 2, 1 | 20 | 8 | 28 |
| 2 | 2, 2, 2, 2 | 1, 1, 1, 1 | 30 | 8 | 38 |
| 3 | 0, 1, 0, 1 | 5, 1, 5, 2 | 40 | 3 | 43 |

In row 1, `-4 + 6 + 2 + 4 = 8`. Reinterpreting the first byte
as 255 instead of -1 would increase the answer by `256 * 4`.
Zeroing the accumulator would give 8 instead of 28. Both mistakes
survive a test with zero bias and nonnegative bytes. A single
row with the right input values separates the cases.

The notation `i8` by itself doesn't tell you to use signed
multiplication. That interpretation comes from `sdot`. And
despite the two-dimensional inputs this is not general matrix
multiplication: row 1 of the left never multiplies row 3 of
the right. To choose this operation for a larger contraction,
first arrange the pairs that belong to each reduction next to
each other.

## Preserve the groups while flattening

```bash
mlir-opt examples/dot.mlir --arm-neon-2d-to-intr
```

Inside `@dot2d`, look for two `vector.shape_cast` operations
and one `arm_neon.intr.sdot`. Each group of four consecutive
bytes in the flat argument is one former row. A shape cast
preserves linear order. It will not transpose an input whose
four matching values originally came from a column. Check that
layout before interpreting a short sequence as an efficient one:
packing distant elements can cost more than the arithmetic.

The instructions below show both the structured form and the
form that translates to the LLVM intrinsic. Separating them lets
a pass reason in terms of rows for longer, while still matching
the fixed register shape required by the target.

## Core concepts

### NEON is Fixed-Width SIMD

The operations in this dialect use fixed vector types such as:

```mlir
vector<8xi8>
vector<16xi8>
vector<4xi32>
vector<8xbf16>
vector<4xf32>
```

They are not scalable vector operations. If the target path needs scalable
vectors, look at `arm_sve` instead.

### Intrinsic-Like Operations

Most `arm_neon` ops are named `arm_neon.intr.*`. These are close to LLVM
AArch64 NEON intrinsics. They are not abstract math operations; they already
encode target instruction choices.

### Matrix Multiply-Accumulate

Several ops model small matrix multiply-accumulate instructions. The result is
usually a 2x2 logical tile packed into a one-dimensional vector:

```mlir
vector<4xi32>
vector<4xf32>
```

This is why some operations take flattened vector operands even though the
mental model is matrix multiplication.

### Feature-Specific Lowering

Some ops require specific Arm architectural features:

- I8 matrix multiply patterns correspond to FEAT_I8MM.
- BF16 matrix multiply patterns correspond to FEAT_BF16.

The MLIR op can exist in IR, but generating correct runnable code requires a
target that actually supports the corresponding feature.

## Operations

::: {.op-index dialect="arm_neon"}
:::

The `arm_neon` dialect defines seven payload operations.

| Operation | Purpose |
|---|---|
| `arm_neon.intr.smull` | Signed multiply long. Multiplies smaller signed integer vector lanes and produces wider integer lanes. |
| `arm_neon.intr.sdot` | Signed dot product. Computes grouped 8-bit dot products and accumulates into 32-bit lanes. |
| `arm_neon.intr.smmla` | Signed 8-bit matrix multiply-accumulate into 32-bit lanes. |
| `arm_neon.intr.ummla` | Unsigned 8-bit matrix multiply-accumulate into 32-bit lanes. |
| `arm_neon.intr.usmmla` | Mixed unsigned-by-signed 8-bit matrix multiply-accumulate into 32-bit lanes. |
| `arm_neon.intr.bfmmla` | BF16 matrix multiply-accumulate into 32-bit float lanes. |
| `arm_neon.2d.sdot` | Structured 2D signed dot-product form that lowers to flattened `arm_neon.intr.sdot`. |

### `arm_neon.intr.smull`

Signed multiply long. The operands have the same vector type, and the result
has the same number of lanes with twice the element bitwidth.

Supported forms:

```mlir
%0 = arm_neon.intr.smull %a, %b : vector<8xi8> to vector<8xi16>
%1 = arm_neon.intr.smull %c, %d : vector<4xi16> to vector<4xi32>
%2 = arm_neon.intr.smull %e, %f : vector<2xi32> to vector<2xi64>
```

### `arm_neon.intr.sdot`

Signed dot product over groups of four `i8` elements, accumulating into `i32`
lanes.

Supported forms:

```mlir
%0 = arm_neon.intr.sdot %acc, %lhs, %rhs
  : vector<8xi8>, vector<8xi8> to vector<2xi32>

%1 = arm_neon.intr.sdot %acc4, %lhs16, %rhs16
  : vector<16xi8>, vector<16xi8> to vector<4xi32>
```

### `arm_neon.intr.smmla`

Signed 8-bit matrix multiply-accumulate.

```mlir
%0 = arm_neon.intr.smmla %acc, %lhs, %rhs
  : vector<16xi8> to vector<4xi32>
```

The accumulator and result are `vector<4xi32>`. The inputs are
`vector<16xi8>`.

### `arm_neon.intr.ummla`

Unsigned 8-bit matrix multiply-accumulate.

```mlir
%0 = arm_neon.intr.ummla %acc, %lhs, %rhs
  : vector<16xi8> to vector<4xi32>
```

This has the same shape as `smmla`, but the input interpretation is unsigned.

### `arm_neon.intr.usmmla`

Mixed unsigned-by-signed 8-bit matrix multiply-accumulate.

```mlir
%0 = arm_neon.intr.usmmla %acc, %lhs, %rhs
  : vector<16xi8> to vector<4xi32>
```

Lowering patterns may swap operands to express the signed-by-unsigned case
using this instruction form.

### `arm_neon.intr.bfmmla`

BF16 matrix multiply-accumulate into `f32`.

```mlir
%0 = arm_neon.intr.bfmmla %acc, %lhs, %rhs
  : vector<8xbf16> to vector<4xf32>
```

The accumulator and result are `vector<4xf32>`. The inputs are
`vector<8xbf16>`.

### `arm_neon.2d.sdot`

A structured 2D dot-product form. It uses 2D input vectors and lowers to
`arm_neon.intr.sdot` by flattening the input vectors.

```mlir
%0 = arm_neon.2d.sdot %acc, %lhs, %rhs
  : vector<4x4xi8>, vector<4x4xi8> to vector<4xi32>
```

Supported shapes include:

```mlir
vector<2xi32>, vector<2x4xi8>, vector<2x4xi8> -> vector<2xi32>
vector<4xi32>, vector<4x4xi8>, vector<4x4xi8> -> vector<4xi32>
```

## Transformations

### Vector Contract to I8MM Patterns

The Arm NEON transform extension provides:

```mlir
transform.apply_patterns.arm_neon.vector_contract_to_i8mm
```

This indicates that matching `vector.contract` operations should be lowered to
`arm_neon` operations that map to FEAT_I8MM instructions.

The implementation can produce:

- `arm_neon.intr.smmla` for signed-by-signed inputs;
- `arm_neon.intr.ummla` for unsigned-by-unsigned inputs;
- `arm_neon.intr.usmmla` for mixed signedness.

The patterns handle compatible matrix-multiply-style contractions, including
some larger shapes by tiling/unrolling into sub-tiles that match NEON
instruction shapes.

### Vector Contract to BFMMLA Patterns

The transform extension also provides:

```mlir
transform.apply_patterns.arm_neon.vector_contract_to_bfmmla
```

This lowers compatible BF16 `vector.contract` operations to
`arm_neon.intr.bfmmla`, corresponding to FEAT_BF16.

### `arm-neon-2d-to-intr`

The pass:

```text
arm-neon-2d-to-intr
```

lowers `arm_neon.2d.sdot` to `arm_neon.intr.sdot`. It inserts
`vector.shape_cast` operations to flatten the 2D `i8` vectors into the 1D
vectors required by the intrinsic form.

### `convert-vector-to-llvm` Options

The `convert-vector-to-llvm` pass can use Arm-specific dialects when options
are enabled:

```text
convert-vector-to-llvm='enable-arm-neon enable-arm-i8mm'
convert-vector-to-llvm='enable-arm-neon enable-arm-bf16'
```

These options allow vector lowering to use `arm_neon` as an intermediate
target-specific dialect before final LLVM IR translation.

## Conversions and lowering

Common lowering paths:

```text
vector.contract
  -> arm_neon.intr.smmla / ummla / usmmla / bfmmla
  -> LLVM AArch64 NEON intrinsic calls
```

```text
arm_neon.2d.sdot
  -> vector.shape_cast + arm_neon.intr.sdot
  -> LLVM AArch64 NEON intrinsic call
```

```text
generic vector IR
  -> convert-vector-to-llvm with enable-arm-neon
  -> arm_neon plus llvm dialect
  -> LLVM IR
```

The final MLIR-to-LLVM translation registers an Arm NEON dialect translation
interface. That interface emits LLVM AArch64 NEON intrinsics such as
`llvm.aarch64.neon.sdot`, `llvm.aarch64.neon.smmla`, and related intrinsic
forms.

## More examples

### Direct Intrinsic Form

```mlir
func.func @dot(%acc: vector<4xi32>,
               %lhs: vector<16xi8>,
               %rhs: vector<16xi8>) -> vector<4xi32> {
  %0 = arm_neon.intr.sdot %acc, %lhs, %rhs
    : vector<16xi8>, vector<16xi8> to vector<4xi32>
  return %0 : vector<4xi32>
}
```

### 2D Form Lowering to Intrinsic Form

The body of `@dot2d` at the start of this chapter becomes:

```mlir
%lhs1d = vector.shape_cast %lhs : vector<4x4xi8> to vector<16xi8>
%rhs1d = vector.shape_cast %rhs : vector<4x4xi8> to vector<16xi8>
%0 = arm_neon.intr.sdot %acc, %lhs1d, %rhs1d
  : vector<16xi8>, vector<16xi8> to vector<4xi32>
```

### Matrix Multiply-Accumulate

```mlir
func.func @i8mm(%acc: vector<4xi32>,
                %lhs: vector<16xi8>,
                %rhs: vector<16xi8>) -> vector<4xi32> {
  %0 = arm_neon.intr.smmla %acc, %lhs, %rhs
    : vector<16xi8> to vector<4xi32>
  return %0 : vector<4xi32>
}
```

## Check the selected instruction and the result

The source has a `main` that extracts element 1. Follow the
lowering without running any target code:

```bash
mlir-opt examples/dot.mlir --arm-neon-2d-to-intr --convert-vector-to-llvm \
  --convert-to-llvm --reconcile-unrealized-casts -o dot-llvm.mlir
mlir-translate --mlir-to-llvmir dot-llvm.mlir
```

Look for `llvm.aarch64.neon.sdot.v4i32.v16i8`. The name captures
both widths. A use of `ub.poison` in a shuffle sequence does not
mean a required input is arbitrary. Check which lanes are actually
selected after the rows have been assembled.

On an **AArch64 host with the dot-product extension** and a native
runner, execute the lowered module:

```bash
mlir-runner dot-llvm.mlir --mattr=+dotprod --entry-point-result=i32
```

Expect 28. Change the constant index in `vector.extract` to 0, 2
and 3 in turn and regenerate `dot-llvm.mlir`. The other answers
are 40, 38 and 43. The runner flag tells the code generator which
instructions it may emit; it doesn't emulate missing hardware.
Keep the translation-only check on other hosts. For a variable
number of lanes, compare [Arm SVE](arm_sve.md).

## Common mistakes

- The dialect is target-specific. IR containing `arm_neon` is no longer
  portable vector IR.
- The ops require exact fixed vector shapes and element types.
- The matrix multiply ops produce packed logical 2x2 tiles in one-dimensional
  vectors.
- `arm_neon` is not `arm_sve` or `arm_sme`. SVE is scalable-vector oriented;
  SME is matrix/tile oriented.
- The lowering patterns reject scalable vectors.
- I8MM and BF16 paths require target feature support.
- `arm_neon.2d.sdot` is not the final intrinsic form; it must lower to
  `arm_neon.intr.sdot`.
- `convert-vector-to-llvm` will not use Arm NEON unless the relevant options
  are enabled.

## Source references

Primary dialect files:

- [`mlir/include/mlir/Dialect/ArmNeon/ArmNeon.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmNeon/ArmNeon.td)
- [`mlir/include/mlir/Dialect/ArmNeon/ArmNeonDialect.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmNeon/ArmNeonDialect.h)
- [`mlir/lib/Dialect/ArmNeon/IR/ArmNeonDialect.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmNeon/IR/ArmNeonDialect.cpp)

Transforms:

- [`mlir/include/mlir/Dialect/ArmNeon/Transforms.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmNeon/Transforms.h)
- [`mlir/lib/Dialect/ArmNeon/Transforms/LowerContractToNeonPatterns.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmNeon/Transforms/LowerContractToNeonPatterns.cpp)
- [`mlir/include/mlir/Dialect/ArmNeon/TransformOps/ArmNeonVectorTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmNeon/TransformOps/ArmNeonVectorTransformOps.td)
- [`mlir/lib/Dialect/ArmNeon/TransformOps/ArmNeonVectorTransformOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmNeon/TransformOps/ArmNeonVectorTransformOps.cpp)

Conversions and translation:

- [`mlir/lib/Conversion/ArmNeon2dToIntr/ArmNeon2dToIntr.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ArmNeon2dToIntr/ArmNeon2dToIntr.cpp)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.cpp)
- [`mlir/include/mlir/Target/LLVMIR/Dialect/ArmNeon/ArmNeonToLLVMIRTranslation.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVMIR/Dialect/ArmNeon/ArmNeonToLLVMIRTranslation.h)
- [`mlir/lib/Target/LLVMIR/Dialect/ArmNeon/ArmNeonToLLVMIRTranslation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/Dialect/ArmNeon/ArmNeonToLLVMIRTranslation.cpp)

Tests:

- [`mlir/test/Dialect/ArmNeon/roundtrip.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/ArmNeon/roundtrip.mlir)
- [`mlir/test/Dialect/ArmNeon/invalid.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/ArmNeon/invalid.mlir)
- [`mlir/test/Dialect/ArmNeon/lower-to-arm-neon.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/ArmNeon/lower-to-arm-neon.mlir)
- [`mlir/test/Dialect/ArmNeon/vector-bfmmla.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/ArmNeon/vector-bfmmla.mlir)
- [`mlir/test/Target/LLVMIR/arm-neon.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/LLVMIR/arm-neon.mlir)
- [`mlir/test/Target/LLVMIR/arm-neon-2d.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Target/LLVMIR/arm-neon-2d.mlir)
- [`mlir/test/Integration/Dialect/Vector/CPU/ArmNeon/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Integration/Dialect/Vector/CPU/ArmNeon)
