# ONNX-MLIR `zhigh` Dialect

An accelerator can execute a rectified linear unit, or ReLU,
much faster than a CPU in some workloads. Why would a compiler
ever choose to **leave** a ReLU on the CPU?

First count the conversions. The input may have to move from a
normal tensor representation into the one the accelerator
understands. The output may have to come straight back. For
a small enough operation the arithmetic can be the cheapest
part of the entire decision.

ZHigh is ONNX-MLIR's tensor-level representation for IBM Z's
Neural Network Processing Assist (NNPA). It lets a compiler make
the cost of entering and leaving that representation explicit
while it can still move boundaries, combine neighboring operations
or choose a CPU path. [ZLow](onnx-mlir-zlow.md) will address a
different question: what buffers and arguments does the device
runtime need?

## Follow one activation across the boundary

For ordinary finite values, ReLU changes a negative element to
zero and keeps a positive one. Start with
[relu.mlir](../examples/ecosystem/relu.mlir):

```mlir
func.func @positive(%x: tensor<10x10xf32>) -> tensor<*xf32> {
  %r = "onnx.Relu"(%x) : (tensor<10x10xf32>) -> tensor<*xf32>
  return %r : tensor<*xf32>
}
```

Use an ONNX-MLIR build with NNPA enabled. This is a conversion
experiment targeting z16, not a request to run on an accelerator.

```bash
onnx-mlir-opt examples/ecosystem/relu.mlir --march=z16 --maccel=NNPA \
  --shape-inference --convert-onnx-to-zhigh
```

Follow the three operations expected by the project's
[ReLU conversion test](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/test/mlir/accelerators/nnpa/conversion/onnx-to-zhigh/relu.mlir).
Here the type names are shortened to separate logical shape
from storage.

| Step | Logical shape | Representation | What it contributes |
|---|---|---|---|
| Input | 10 by 10 | ordinary `f32` | Contract with the caller |
| `zhigh.Stick` | 10 by 10 | encoded zTensor | Pack and convert for NNPA |
| `zhigh.Relu` | 10 by 10 | encoded zTensor | Apply the activation |
| `zhigh.Unstick` | 10 by 10 | ordinary `f32` | Return a conventional tensor |

The inner tensor type includes
`#zhigh.layout<{dataLayout = "2D"}>`. None of these steps adds a
logical dimension. Conversely, preserving the shape does **not**
make the representation changes free. The `f16` spelling here
is a container for the DLFLOAT16 path, not permission to apply
arbitrary IEEE half arithmetic to the stored bits. Test both
the numerical error and the layout. An unstick cannot restore
precision lost in an earlier conversion.

## Eligibility and profitability are different questions

Take the [broadcast add](../examples/ecosystem/onnx-bias.mlir)
from the previous example and substitute its path in the command.
The bias has rank one and the input has rank two. ONNX defines
that addition. The direct binary ZHigh rule at this revision
requires evidence that the two inputs have the **same shape**.

That explains a remaining `onnx.Add` without invoking performance
at all. A conversion that requires equal shapes cannot simply
send a broadcast to a non-broadcasting instruction. A rewrite
might expose a different supported form, such as a bias fused
into a matrix operation, but it must preserve the original
semantics. If two dimensions are unknown, failure to prove they
agree is different from a proof that they disagree.

For an eligible operation, the next question is whether the
surrounding graph makes it worth moving. An activation between
two compatible accelerated operations can often stay encoded.
An isolated activation between CPU-only operations must pay for
a boundary in each direction.

## Core Attribute and Tensor Model

The central attribute is:

```text
#zhigh.layout<{dataLayout = "...", quantizedType = "..."}>
```

The attribute is implemented as `ZTensorEncodingAttr`. Its `dataLayout`
describes the logical layout of the pre-stickified tensor. The supported layout
enumerators include:

```text
UNDEFINED, 1D, 2D, 2DS, 3D, 3DS, 4D, 4DS,
NCHW, NHWC, HWCK, FICO, ZRH, BFICO, BZRH
```

Its optional `quantizedType` can describe quantized tensor roles such as
DLFLOAT16, INT8, or WEIGHTS.

A tensor with this encoding is a ztensor. The tensor element type is commonly
`f16`, representing the accelerator-oriented DLFLOAT16 storage path. The type's
shape remains the logical tensor shape that the compiler reasons about, while
the encoding tells later lowering how to allocate and call the lower-level NNPA
operations.

## Operation reference

::: {.op-index dialect="zhigh"}
:::

Read the layout conversions first. They delimit the region in which
accelerator operations can share a representation.

## Operation Groups

`zhigh.Stick` converts a CPU-format tensor into an NNPA ztensor layout.
`zhigh.Unstick` converts a ztensor back to ordinary tensor layout. These
operations are the main boundary markers between normal ONNX-style tensor data
and NNPA-formatted data.

`zhigh.F32ToDLF16` and `zhigh.DLF16ToF32` represent data conversion between
ordinary `f32` tensors and the DLFLOAT16-oriented path. `zhigh.QuantizedStick`
does the analogous job for quantized inputs.

Elementwise binary operations include `zhigh.Add`, `zhigh.Sub`, `zhigh.Mul`,
`zhigh.Div`, `zhigh.Min`, and `zhigh.Max`. These generally require matching
layouts on operands and results.

Unary math and activation operations include `zhigh.Log`, `zhigh.Exp`,
`zhigh.InvSqrt`, `zhigh.Relu`, `zhigh.Gelu`, `zhigh.Sqrt`, `zhigh.Tanh`, and
`zhigh.Sigmoid`. `zhigh.LeakyRelu` carries its alpha behavior through a
dedicated operation.

Neural-network layer operations include `zhigh.MatMul`,
`zhigh.QuantizedMatMul`, `zhigh.Conv2D`, `zhigh.BatchNorm`, `zhigh.MaxPool2D`,
`zhigh.AvgPool2D`, `zhigh.Softmax`, `zhigh.ReduceMax`, `zhigh.ReduceMin`, and
`zhigh.MeanReduce2d`.

Sequence-model operations include `zhigh.LSTM`, `zhigh.GRU`,
`zhigh.StickForLSTM`, `zhigh.StickForGRU`, `zhigh.FixGRUY`, and
`zhigh.FixGRUYh`. The stick-for-RNN operations prepare packed gate layouts such
as FICO and ZRH that the NNPA path expects.

Constant and layout helper operations include `zhigh.StickifiedConstant`,
`zhigh.StickifiedConstantOfShape` and `zhigh.Reshape`.

For attention, `zhigh.SDPA3D` combines the score product, an
additive mask, softmax and the product with the values. Take
two groups of three queries, each with four components, and
five keys per group. With `transposeKT = 0`, the query shape
`[2,3,4]` multiplies already transposed keys `[2,4,5]`.
Scores have shape `[2,3,5]`. Multiplying the normalized scores
by values `[2,5,6]` gives `[2,3,6]`. Follow those five sizes
into [ZLow](onnx-mlir-zlow.md) to see why the shape buffer
needs more information than the output dimensions alone.

## Transformations and conversions

The main ZHigh-related passes and lowering hooks are:

```text
device-placement
nnpa-quant-ops-selection
generate-config-file
rewrite-onnx-for-zhigh
convert-onnx-to-zhigh
zhigh-layout-prop
zhigh-decompose-stick-unstick
zhigh-recompose-to-stick-unstick
convert-zhigh-to-onnx
constprop-zhigh
zhigh-scrub-disposable
fusion-op-stick-unstick
convert-onnx-to-krnl
```

`device-placement` decides which ONNX operations should try the NNPA path.
`nnpa-quant-ops-selection` configures quantized operation selection. If
requested, `generate-config-file` writes the selected NNPA configuration.

`rewrite-onnx-for-zhigh` prepares ONNX graphs for NNPA lowering. The compiler
runs it repeatedly because it can create shape-related ONNX operations, and
those may become constants after shape simplification.

`convert-onnx-to-zhigh` is the main conversion from ONNX to ZHigh. It uses
combined patterns first, such as replacing ONNX `MatMul` plus `Add` with a
single ZHigh operation when legal, then applies single-op patterns. Dynamic
legality checks decide whether each ONNX op is actually suitable for the NNPA
path.

`zhigh-layout-prop` moves layout conversions across operations where possible,
so unnecessary `Unstick` plus `Stick` pairs can disappear or move away from
critical NNPA subgraphs.

`zhigh-decompose-stick-unstick` breaks stick/unstick operations into layout
transform and data conversion pieces. After canonicalization,
`zhigh-recompose-to-stick-unstick` combines remaining pieces back into the
compact ZHigh operations. This two-phase strategy exposes optimization
opportunities without losing the final high-level form.

`convert-zhigh-to-onnx` reconstructs ONNX operations from some ZHigh patterns.
This is intentionally a fallback optimization: if a lightweight operation would
require costly `Stick` and `Unstick` traffic, CPU execution can be better than
NNPA execution.

`constprop-zhigh` performs ZHigh constant propagation, including constant
stickification on big-endian hosts. `zhigh-scrub-disposable` replaces
disposable element attributes with dense attributes. `fusion-op-stick-unstick`
fuses suitable ONNX operations with surrounding stick/unstick structure.

There is no separate command-line pass named `convert-zhigh-to-zlow` in the
same style as `convert-onnx-to-zhigh`. Instead, the NNPA accelerator registers
ZHigh-to-ZLow rewrite patterns through its ONNX-to-Krnl conversion hook.
During `convert-onnx-to-krnl`, ZHigh operations are lowered to `zlow`
operations using `populateZHighToZLowConversionPattern`.

## Count the conversions you can actually remove

Consider two operations A and B. In a first draft the compiler
might produce this conceptual plan:

```text
CPU -> Stick -> A -> Unstick -> Stick -> B -> Unstick -> CPU
```

The two middle operations look redundant. Before removing them,
check that the layout, numerical encoding and quantization
parameters agree, and that no other consumer needs the ordinary
tensor. A CPU branch reading A's result may make the first
unstick necessary even when B can consume A directly. Draw
that branch before editing the chain.

For an illustrative cost calculation, suppose each boundary
costs 6 units, A and B take 2 each on the device, and each takes
9 on the CPU. Two isolated offloads cost 28. Keeping them together
costs 16. CPU-only costs 18. These are **made-up costs** for
reasoning, not NNPA timings. There is no contradiction in a
compiler rejecting the first schedule and accepting the second.
A real decision needs measurements for the actual tensor sizes,
formats, fan-out and device.

When a rewrite removes a pair, compare the results at the CPU
consumer as well as at the end of B. With mixed precision,
eliminating a conversion can change where rounding takes place.

## Sources and tests

- [Dialect definitions](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Dialect/ZHigh/ZHigh.td)
- [Eligibility for a standalone add](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Conversion/ONNXToZHigh/ONNXLegalityCheck.cpp#L381)
- [Equal shapes, broadcasting and size limits](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/test/mlir/accelerators/nnpa/conversion/onnx-to-zhigh/add.mlir)
- [Placement heuristics](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Conversion/ONNXToZHigh/DevicePlacementHeuristic.cpp)
- [Layout propagation and ZHigh transforms](https://github.com/onnx/onnx-mlir/tree/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Transform/ZHigh)
