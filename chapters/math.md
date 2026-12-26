# `math` Dialect

Consider a calibration function that computes `a * x + b`. Is that
one calculation or two? In real arithmetic the distinction is easy
to ignore. In floating-point arithmetic, rounding the product before
the addition can change the last bit. It can even change whether
the answer is zero.

The `math` dialect lets the compiler express a mathematical operation
before choosing a particular implementation. That matters for a
fused multiply-add, a square root, a pair of trigonometric functions
or a logarithm near zero. Once we replace an operation with a sequence
of primitive instructions, we inherit all the numerical choices
made by that sequence.

## Find a rounding difference you can run

Choose `a = 1 + 2^-13`, `x = 1 - 2^-13` and `b = -1`. These inputs
are exactly representable as 32-bit binary floating-point numbers.
Multiplying out the two factors gives `1 - 2^-26`. The addition
would leave just `-2^-26` in exact arithmetic.

What changes in `f32` with round-to-nearest?

- The closest representable value below 1 is `1 - 2^-24`.
  Our exact product lies closer to 1. A separate multiplication
  rounds to 1, and subtracting 1 leaves zero.
- A fused multiply-add evaluates the product and the addition
  before rounding the final result. The small negative value
  `-2^-26` is itself exactly representable.

The [rounding test](../examples/rounding.mlir) compares the two
answers directly.

```mlir
func.func @main() -> i32 {
  %a = arith.constant 1.0001220703125 : f32
  %x = arith.constant 0.9998779296875 : f32
  %b = arith.constant -1.0 : f32
  %p = arith.mulf %a, %x : f32
  %s = arith.addf %p, %b : f32
  %f = math.fma %a, %x, %b : f32
  %negative = arith.cmpf olt, %f, %s : f32
  %out = arith.extui %negative : i1 to i32
  return %out : i32
}
```

```bash
mlir-opt examples/rounding.mlir --convert-to-llvm |
  mlir-runner -e main -entry-point-result=i32
```

The output is 1. The ordered less-than comparison is true: the
fused result is smaller than the separately rounded one. Extending
the comparison bit gives an integer the runner can report. Use
`--canonicalize` on the input to see the separate operations
simplify to zero on this build.

## What permission does a pass need?

If a language requires one rounding, express `math.fma` directly.
If it requires a separately rounded product, preserve that operation
boundary. A third contract allows either form, which gives the
compiler room to choose. The following [calibration function](../examples/linear.mlir)
uses that third contract.

```mlir
func.func @linear(%a: f32, %x: f32, %b: f32) -> f32 {
  %product = arith.mulf %a, %x fastmath<contract> : f32
  %sum = arith.addf %product, %b fastmath<contract> : f32
  return %sum : f32
}
```

```bash
mlir-opt examples/linear.mlir --math-uplift-to-fma
mlir-opt examples/linear.mlir --math-uplift-to-fma --convert-math-to-llvm
```

The first command produces `math.fma` with operands `%a, %x, %b`.
The second produces `llvm.intr.fma`. Delete `fastmath<contract>`
from either instruction and try again. The
[rewrite pattern](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/Transforms/UpliftToFMA.cpp)
requires permission on both operations. It intersects their flags
so the replacement does not inherit a freedom granted to only one.

An LLVM intrinsic describes the requested computation. It does not
prove a particular machine has a single instruction for it. The
backend still needs an implementation that satisfies the semantics.

## Keep a useful function name long enough

The same issue arises in a different form for small arguments.
For `x = 2^-26` in `f32`, rounding `1 + x` to nearest gives 1.
Computing `log(1 + x)` by literally rounding that sum first then
produces zero. The mathematical answer is close to `x`. Keeping
`math.log1p` tells the backend which function we want, so it can
choose an implementation that preserves the small difference.

That is a reason to delay expansion until you know the target's
intrinsics, libraries and accuracy requirements. When evaluating a
replacement, include inputs near a cancellation point as well as
ordinary inputs. A benchmark on large positive values will not
expose the loss demonstrated here.

## Core concepts

### Elementwise Semantics

Math operations can apply to:

- Scalar values such as `f32`, `f64`, or `i32`.
- Vector values such as `vector<4xf32>`.
- Tensor values such as `tensor<?xf32>`.

For vectors and tensors, operations are elementwise unless explicitly stated
otherwise.

```mlir
%s = math.sin %x : f32
%v = math.sin %vec : vector<4xf32>
%t = math.sin %tensor : tensor<?xf32>
```

The operation is the same mathematical function. The container type controls
how many elements are mapped.

### Math versus Arith

The `arith` dialect owns primitive arithmetic. The `math` dialect owns
elementary math functions and related operations.

Examples:

- Use `arith.addf` for `x + y`.
- Use `arith.mulf` for `x * y`.
- Use `math.fma` when the operation must be fused as `x * y + z`.
- Use `math.exp` for the exponential function.
- Use `math.sqrt` for square root.
- Use `math.ctlz` for count-leading-zeros.

This split helps the compiler keep simple arithmetic simple while still
tracking operations that may require target intrinsics or runtime calls.

### Fast-Math Flags

Many floating-point Math operations implement MLIR's fast-math interface.

Fast-math flags communicate which IEEE-style constraints a compiler may relax.
For example, an operation may carry `fastmath<contract>` or
`fastmath<afn>`.

These flags matter for transformations and target lowering:

- `math-uplift-to-fma` requires fast-math flags that allow contraction.
- `convert-math-to-xevm` lowers selected operations to native OpenCL math
  intrinsics only when `afn` is present, unless configured otherwise.
- LLVM lowering carries fast-math information into LLVM operations and
  intrinsics.

Fast-math flags are not decoration. They are part of the optimization contract.

### Rounding Mode

Most Math operations do not carry an explicit rounding mode.

The dialect documentation says the default rounding mode used internally for
constant folding and canonicalization is round-to-nearest, ties-to-even. Runtime
behavior without an explicit rounding mode is deferred to the backend.

`math.fma` is special: it can carry an optional explicit IEEE-754 rounding mode.
When no rounding mode is present, LLVM lowering uses the ordinary LLVM FMA
intrinsic. When a rounding mode is present, LLVM lowering uses the constrained
FMA intrinsic.

### Low-Precision Floating Point

Targets often lack direct support for math library functions on types smaller
than `f32`, such as `f16`, `bf16`, or 8-bit float types.

The `math-extend-to-supported-types` pass handles this by extending unsupported
inputs to a supported type, applying the math operation there, and truncating
the result back to the original type. By default, `f32` and `f64` are treated
as supported.

`math.fma` is intentionally excluded from this pass because low-precision FMA
is often directly supported by hardware.

### Approximation and Target Choice

Some lowering paths preserve precise library semantics. Others intentionally
choose approximate or native target functions.

The `math` dialect itself records the mathematical operation. Later passes
decide whether to lower to a precise function, an approximate implementation,
or a target-native instruction. Fast-math flags and pass options are often what
make that decision legal.

## Operations

::: {.op-index dialect="math"}
:::

### Floating-Point Unary Functions

These operations take one floating-point-like operand and return the same type:

- `math.absf`: floating-point absolute value.
- `math.acos`: inverse cosine.
- `math.acosh`: inverse hyperbolic cosine.
- `math.asin`: inverse sine.
- `math.asinh`: inverse hyperbolic sine.
- `math.atan`: inverse tangent.
- `math.atanh`: inverse hyperbolic tangent.
- `math.cbrt`: cube root.
- `math.ceil`: ceiling.
- `math.cos`: cosine.
- `math.cosh`: hyperbolic cosine.
- `math.erf`: error function.
- `math.erfc`: complementary error function.
- `math.exp`: base-e exponential.
- `math.exp2`: base-2 exponential.
- `math.expm1`: `exp(x) - 1`, represented directly for accuracy.
- `math.floor`: floor.
- `math.log`: natural logarithm.
- `math.log10`: base-10 logarithm.
- `math.log1p`: `log(1 + x)`, represented directly for accuracy.
- `math.log2`: base-2 logarithm.
- `math.round`: round halfway cases away from zero.
- `math.roundeven`: round halfway cases to even.
- `math.rsqrt`: reciprocal square root.
- `math.sin`: sine.
- `math.sinh`: hyperbolic sine.
- `math.sqrt`: square root.
- `math.tan`: tangent.
- `math.tanh`: hyperbolic tangent.
- `math.trunc`: round toward zero in floating-point format.

Most of these operations can fold constants and carry fast-math flags.

### Floating-Point Binary and Ternary Functions

`math.atan2` computes the two-argument arctangent.

`math.copysign` returns the magnitude of the first operand with the sign of the
second operand.

`math.powf` raises a floating-point base to a floating-point exponent.

`math.fpowi` raises a floating-point base to a signed integer exponent. The
base and result have floating-point type; the exponent has integer or index-like
type with the same scalar/vector/tensor shape.

`math.fma` computes fused multiply-add. It takes three floating-point operands
and returns one floating-point result of the same type. It may carry an
explicit rounding mode.

`math.clampf` clamps a value to a floating-point range:

```text
clampf(value, min, max) = maxf(minf(value, max), min)
```

If `min > max`, the result is poison.

### Combined Sine and Cosine

`math.sincos` computes sine and cosine together and returns two results.

```mlir
%sin, %cos = math.sincos %x : f32
```

This can be more efficient than computing `math.sin` and `math.cos`
separately when both values are needed. The `math-sincos-fusion` pass can fuse
matching `math.sin` and `math.cos` operations into this operation.

### Integer Math

`math.absi` computes integer absolute value.

`math.ipowi` raises a signed integer base to an integer power.

`math.ctlz` counts leading zero bits.

`math.cttz` counts trailing zero bits.

`math.ctpop` counts set bits.

These operations work on integer scalars, vectors, or tensors.

### Floating-Point Classification

These operations take a floating-point-like operand and return an `i1`-like
result with the same shape:

- `math.isfinite`: true for normal, subnormal, or zero values; false for
  infinities and NaNs.
- `math.isinf`: true for positive or negative infinity.
- `math.isnan`: true for NaN.
- `math.isnormal`: true for normal finite values, excluding zero and subnormal
  values.

For example, a `vector<4xf32>` input produces a `vector<4xi1>` result.

## Transformations

### Canonicalization and Folding

Many Math operations fold constants and simplify obvious identities.

Canonicalization can simplify operations such as:

- Constant `math.powf`, `math.exp2`, `math.expm1`, and `math.rsqrt`.
- `math.sincos` of constants.
- Floating-point classification on constant values.
- Integer bit-counting on constant values.

The dialect also provides algebraic simplification patterns in the source tree.
These can rewrite selected math expressions when the required fast-math
conditions are met. For example, powers with special exponents can simplify to
more direct operations.

### `math-uplift-to-fma`

`math-uplift-to-fma` rewrites a multiply-add pattern into `math.fma` when
fast-math flags allow contraction.

This matters because a fused multiply-add has different semantics from a
separate multiply followed by add. The pass is conservative and uses fast-math
information to decide when that change is legal.

### `math-extend-to-supported-types`

`math-extend-to-supported-types` legalizes math operations on low-precision
floating-point types.

It inserts `arith.extf` before the math operation and `arith.truncf` after it.
The pass has options for:

- `target-type`, defaulting to `f32`.
- `extra-types`, for target-supported types beyond the implicit `f32` and
  `f64`.

This pass does not rewrite `math.fma`.

### `math-expand-ops`

`math-expand-ops` expands selected Math operations into more fundamental
operations.

The pass registers expansions for:

- `math.ctlz`
- `math.sinh`
- `math.cosh`
- `math.tan`
- `math.tanh`
- `math.asinh`
- `math.acosh`
- `math.atanh`
- `math.fma`
- `math.ceil`
- `math.exp2`
- `math.powf`
- `math.fpowi`
- `math.round`
- `math.roundeven`
- `math.rsqrt`
- `math.clampf`

The pass accepts an `ops` option so a pipeline can request only selected
expansions, such as `ops=tanh,tan`.

### `math-sincos-fusion`

`math-sincos-fusion` fuses matching `math.sin` and `math.cos` operations into
`math.sincos`.

This is useful when the target has a combined sin/cos instruction or library
call, or when computing both together is cheaper than two separate calls.

### Polynomial Approximation Patterns

The Math transform library also contains polynomial approximation patterns used
by tests and target-specific pipelines.

These approximate selected `f32` math functions using combinations of
arithmetic and `math.fma`. They are useful when a compiler wants an inline
approximation instead of a library call, but they are a deliberate numerical
choice and should not be treated as the default lowering for every target.

## Conversions and lowering

### `convert-math-to-llvm`

`convert-math-to-llvm` lowers supported Math operations to LLVM dialect
operations and intrinsics.

The local conversion includes direct LLVM lowering for operations such as
`math.absf`, `math.absi`, `math.ceil`, `math.copysign`, `math.cos`,
`math.exp`, `math.exp2`, `math.floor`, `math.fma`, `math.fpowi`,
`math.log`, `math.log2`, `math.log10`, `math.powf`, `math.round`,
`math.roundeven`, `math.sin`, `math.sqrt`, `math.tan`, `math.tanh`,
`math.trunc`, `math.ctlz`, `math.cttz`, `math.ctpop`, and selected
classification operations.

Some operations lower by expansion during LLVM conversion. For example:

- `math.expm1` lowers as `exp(x) - 1`.
- `math.log1p` may lower as `log(1 + x)` when `approximate-log1p` is enabled.
- `math.rsqrt` lowers as `1 / sqrt(x)`.
- `math.sincos` lowers to an LLVM sincos intrinsic followed by value
  extraction.

### `convert-math-to-libm`

`convert-math-to-libm` lowers supported floating-point Math operations to
`libm` function calls.

Examples include:

- `math.sin` to `sinf` or `sin`.
- `math.exp` to `expf` or `exp`.
- `math.log` to `logf` or `log`.
- `math.powf` to `powf` or `pow`.
- `math.sqrt` to `sqrtf` or `sqrt`.
- `math.fma` to `fmaf` or `fma`.

This path is appropriate for CPU-style lowering when the final program can
link against the math library.

### `convert-math-to-apfloat`

`convert-math-to-apfloat` lowers supported Math operations to APFloat-based
runtime library calls.

APFloat is a software floating-point implementation. This path is useful when
the target needs software emulation instead of native hardware or ordinary
`libm` behavior.

### `convert-math-to-funcs`

`convert-math-to-funcs` lowers supported Math operations to calls to
compiler-generated helper functions.

In this revision, the pass is especially relevant for `math.fpowi` and
optionally `math.ctlz`. It has options controlling:

- The minimum exponent integer width for converting `math.fpowi`.
- Whether to convert `math.ctlz` to a software implementation.

The generated functions use ordinary MLIR control flow and arithmetic, with
LLVM linkage attributes used for generated helper linkage.

### GPU and Accelerator Lowerings

`convert-math-to-nvvm` lowers supported Math operations to CUDA libdevice
calls, and in some cases NVVM-specific behavior. It handles scalarization of
vector math where needed.

`convert-math-to-rocdl` lowers supported Math operations to AMDGPU/ROCDL
library calls, including OCML-style function names. It has a `chipset` option
for AMDGPU architecture-specific patterns.

`convert-math-to-spirv` lowers supported Math operations to SPIR-V operations
or extended instructions.

`convert-math-to-xevm` lowers supported operations to native XeVM/SPIR-V or
OpenCL-style math intrinsics. Its default behavior is precision-aware: native
OpenCL `native_` intrinsics are selected for supported Math ops marked with the
`afn` fast-math flag, unless the pass is configured to convert all supported
ops to OpenCL intrinsics.

### `convert-math-to-emitc`

`convert-math-to-emitc` lowers supported Math operations to EmitC
`call_opaque` operations targeting libc or libm functions.

This is different from `convert-math-to-funcs`: EmitC lowering preserves calls
that the C or C++ output can print as external library calls, with an option to
select the language target.

### Choosing a Lowering

There is no single correct Math lowering path.

Use:

- `convert-math-to-llvm` when LLVM intrinsics are the desired representation.
- `convert-math-to-libm` when linking against libm is appropriate.
- `convert-math-to-apfloat` when software floating-point emulation is needed.
- `convert-math-to-funcs` when compiler-generated helper implementations are
  preferred.
- `convert-math-to-nvvm` for CUDA/NVVM pipelines.
- `convert-math-to-rocdl` for AMDGPU/ROCDL pipelines.
- `convert-math-to-spirv` for SPIR-V pipelines.
- `convert-math-to-xevm` for XeVM/OpenCL-style native math lowering.
- `convert-math-to-emitc` for C/C++ emission through EmitC.

## More examples

### Elementwise Scalar, Vector, and Tensor Math

```mlir
func.func @elementwise(%x: f32, %v: vector<4xf32>, %t: tensor<?xf32>)
    -> (f32, vector<4xf32>, tensor<?xf32>) {
  %s = math.exp %x : f32
  %vv = math.sin %v : vector<4xf32>
  %tt = math.sqrt %t : tensor<?xf32>
  return %s, %vv, %tt : f32, vector<4xf32>, tensor<?xf32>
}
```

The same dialect operation family works on scalar, vector, and tensor shapes.
The vector and tensor cases are elementwise.

### FMA, Sincos, Fast-Math, and Rounding

```mlir
func.func @fused(%a: f32, %b: f32, %c: f32) -> (f32, f32, f32) {
  %fma = math.fma %a, %b, %c to_nearest_even fastmath<contract> : f32
  %sin, %cos = math.sincos %a fastmath<contract> : f32
  return %fma, %sin, %cos : f32, f32, f32
}
```

This example shows two important target-lowering signals: a fused operation and
fast-math flags.

### Classification and Integer Bit Counting

```mlir
func.func @classify_and_count(%x: f32, %bits: i32) -> (i1, i1, i32) {
  %nan = math.isnan %x : f32
  %finite = math.isfinite %x : f32
  %leading = math.ctlz %bits : i32
  return %nan, %finite, %leading : i1, i1, i32
}
```

The `math` dialect is not only transcendental floating-point functions. It also
contains classification predicates and integer bit-counting operations.

### Low-Precision Math Before Legalization

```mlir
func.func @low_precision(%x: f16) -> f16 {
  %y = math.exp %x : f16
  return %y : f16
}
```

If the target does not support `exp` directly on `f16`, the
`math-extend-to-supported-types` pass can rewrite this through a wider
supported type, commonly `f32`.

## Test an implementation choice

Suppose an approximation is advertised as accurate to a small
relative error. At an expected result of zero, dividing by the
expected value is not a useful metric. Compare the absolute error
near zero, then consider a relative or representable-step tolerance
away from it. Specify whether infinities, NaNs and the sign of zero
are observable before deciding that two implementations agree.

If a transformation combines `math.sin` and `math.cos`, check that
both results use the same input and that consumers still receive
the correct component. At input zero, sine should be zero and
cosine one. That small case catches a swapped pair that a check
of the types would miss.

## Common mistakes

Vector and tensor Math operations are elementwise. They do not imply a
reduction, map loop, or library call by themselves.

Do not assume every target supports every operation natively. Many Math ops
need lowering to runtime calls, expansions, or approximations.

Do not treat `math.fma` as syntactic sugar for `arith.mulf` plus `arith.addf`.
FMA is fused and has different numerical behavior.

Fast-math flags affect legality. A pass that is valid under
`fastmath<contract>` or `fastmath<afn>` may be invalid without those flags.

`math.expm1` and `math.log1p` exist for numerical accuracy. Expanding them to
`exp(x) - 1` or `log(1 + x)` can lose accuracy near zero unless the pipeline
has explicitly chosen that tradeoff.

`math-extend-to-supported-types` is a legalization pass, not a precision
improvement pass. It allows lowering through a supported type and then truncates
back to the original type.

## Source references

Important local source files:

- [`mlir/include/mlir/Dialect/Math/IR/MathBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Math/IR/MathBase.td) defines the dialect,
  elementwise intent, default rounding note, and `arith` dependency.
- [`mlir/include/mlir/Dialect/Math/IR/MathOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Math/IR/MathOps.td) defines the Math operations.
- [`mlir/lib/Dialect/Math/IR/MathOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/IR/MathOps.cpp) implements parsing, folding,
  canonicalization, and related operation behavior.
- [`mlir/include/mlir/Dialect/Math/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Math/Transforms/Passes.td) declares
  `math-uplift-to-fma`, `math-extend-to-supported-types`, `math-expand-ops`,
  and `math-sincos-fusion`.
- [`mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/Transforms/ExpandOps.cpp) implements Math expansion
  patterns.
- [`mlir/lib/Dialect/Math/Transforms/ExtendToSupportedTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/Transforms/ExtendToSupportedTypes.cpp) implements
  low-precision extension/truncation legalization.
- [`mlir/lib/Dialect/Math/Transforms/UpliftToFMA.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/Transforms/UpliftToFMA.cpp) implements FMA uplift.
- [`mlir/lib/Dialect/Math/Transforms/SincosFusion.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/Transforms/SincosFusion.cpp) implements sin/cos
  fusion.
- [`mlir/lib/Dialect/Math/Transforms/PolynomialApproximation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Math/Transforms/PolynomialApproximation.cpp) implements
  polynomial approximation pattern utilities.
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td) declares the Math conversion passes.
- [`mlir/lib/Conversion/MathToLLVM/MathToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToLLVM/MathToLLVM.cpp) implements Math-to-LLVM
  lowering.
- [`mlir/lib/Conversion/MathToLibm/MathToLibm.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToLibm/MathToLibm.cpp) implements Math-to-libm
  lowering.
- [`mlir/lib/Conversion/ArithAndMathToAPFloat/MathToAPFloat.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ArithAndMathToAPFloat/MathToAPFloat.cpp) implements
  Math-to-APFloat runtime lowering.
- [`mlir/lib/Conversion/MathToFuncs/MathToFuncs.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToFuncs/MathToFuncs.cpp) implements lowering to
  generated helper functions.
- [`mlir/lib/Conversion/MathToNVVM/MathToNVVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToNVVM/MathToNVVM.cpp) implements Math-to-CUDA
  libdevice/NVVM lowering.
- [`mlir/lib/Conversion/MathToROCDL/MathToROCDL.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToROCDL/MathToROCDL.cpp) implements Math-to-ROCDL
  lowering.
- [`mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToSPIRV/MathToSPIRV.cpp) implements Math-to-SPIR-V
  lowering.
- [`mlir/lib/Conversion/MathToXeVM/MathToXeVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToXeVM/MathToXeVM.cpp) implements Math-to-XeVM and
  OpenCL-style lowering.
- [`mlir/lib/Conversion/MathToEmitC/MathToEmitC.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MathToEmitC/MathToEmitC.cpp) implements Math-to-EmitC
  pattern lowering.
- [`mlir/test/Dialect/Math/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Math) contains parser, canonicalization, transform, and
  approximation tests.
- `mlir/test/Conversion/MathTo*/` contains conversion tests for the target
  lowering families.

The 46 operations are grouped below.

<details>
<summary>Names in this group (46)</summary>

```text
math.absf
math.absi
math.acos
math.acosh
math.asin
math.asinh
math.atan
math.atan2
math.atanh
math.cbrt
math.ceil
math.clampf
math.copysign
math.cos
math.cosh
math.ctlz
math.ctpop
math.cttz
math.erf
math.erfc
math.exp
math.exp2
math.expm1
math.floor
math.fma
math.fpowi
math.ipowi
math.isfinite
math.isinf
math.isnan
math.isnormal
math.log
math.log10
math.log1p
math.log2
math.powf
math.round
math.roundeven
math.rsqrt
math.sin
math.sincos
math.sinh
math.sqrt
math.tan
math.tanh
math.trunc
```

</details>
