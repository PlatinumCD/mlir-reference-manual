# ONNX-MLIR `onnx` Dialect

A model adds a three-element bias to a two-by-three input.
There is no loop and no operation that copies the bias. Yet
each of its three numbers is used twice. If the compiled model
gets the second row wrong, where should you start looking?

Start **before** the loops exist. ONNX is a model interchange
format. The `onnx` dialect is ONNX-MLIR's way to represent the
imported operations and their rules inside MLIR. At this point
you can still ask whether the importer chose the correct operator
version, preserved an omitted input or inferred the right output
shape. Once an addition has become loads and stores it is much
harder to recover which broadcasting rule the model was using.

## Find the missing axis

[onnx-bias.mlir](../examples/ecosystem/onnx-bias.mlir) is a
small input for `onnx-mlir-opt`. It is MLIR, not an ONNX protocol
buffer. The result starts with an unknown **rank**, written
`*`. The operand types already tell us enough to do better.

```mlir
func.func @bias(%x: tensor<2x3xf32>, %b: tensor<3xf32>) -> tensor<*xf32> {
  %sum = "onnx.Add"(%x, %b) :
      (tensor<2x3xf32>, tensor<3xf32>) -> tensor<*xf32>
  return %sum : tensor<*xf32>
}
```

For this version of `Add`, align the input dimensions from the
right. Where an operand has fewer axes, imagine leading ones.
Along each axis equal sizes agree and a size of one can expand
to match the other size.

```text
x       2   3        [ 1  2  3 ]      [ 11  22  33 ]
                     [ 4  5  6 ]  ->  [ 14  25  36 ]
b      (1)  3        [10 20 30 ]
result  2   3
```

Take entry `[1, 2]`. Its inputs are `x[1, 2] = 6` and
`b[2] = 30`. There is no second row in `b`. The logical rule
says to use the same bias element for both rows. It says
nothing about replicating the bias in memory.

A length-two bias is **not** a row bias here. Its trailing
dimension would meet 3 and fail. A per-row bias needs shape
`2 x 1` so the *column* dimension can expand. For values
`[[10], [20]]` the answer would be `[[11, 12, 13], [24, 25, 26]]`.
These two examples distinguish a wrong axis from a wrong
addition. A square input with a constant bias cannot do that.

## Ask for just the information you need

```bash
onnx-mlir-opt examples/ecosystem/onnx-bias.mlir --shape-inference
```

Inspect the result type of `onnx.Add` and the function's return
together. Expect `tensor<2x3xf32>`. No element values were
needed. The shape pass can establish the loop bounds without
knowing a single model weight. That is different from constant
propagation, which needs actual values to evaluate an addition.

Change the first dimension of `%x` to `?` in both places that
mention its type. The output can still have rank two and a known
last extent of three. A dynamic dimension is a runtime quantity,
not a compiler failure. Compare [shape inference](terminology/shape-inference.md)
with [shape computation](shape.md) when deciding what to do
with it.

### Two legitimate next steps

The [Krnl route](onnx-mlir-krnl.md) can implement the reuse by
indexing the bias with only the inner loop's induction variable.
A tensor-oriented target can instead make the axis correspondence
explicit, as in the [StableHLO version](stablehlo-stablehlo.md).
The representations look different. The check at output `[1, 2]`
ought to give 36 on either path. The ONNX reference evaluator
for `Add` at opset 14 gives the two rows shown above.

## Core concepts

### ONNX Semantics in MLIR

Most generated operations are direct MLIR representations of ONNX operators.
The operation name keeps the ONNX spelling, such as `onnx.Add`,
`onnx.ReduceMean`, or `onnx.SequenceInsert`.

Attributes, operands, and results follow the imported ONNX operator schema.
Many ops implement shape inference interfaces so ONNX-MLIR can refine unranked
or dynamic tensor types into ranked tensor types when enough information is
available.

### Optional Inputs

ONNX operators often have optional inputs or outputs. ONNX-MLIR represents a
missing optional value with `onnx.NoValue`, whose result has MLIR `NoneType`.

This is more explicit than simply deleting the operand. It lets patterns match
the same operand positions that the ONNX schema uses, even when one of those
positions is absent.

### Shape Inference

Shape inference is central to ONNX-MLIR. Many lowerings require ranked tensors,
and many optimizations become possible only when dimensions are known.

The `shape-inference` pass asks ONNX ops and their shape helpers to refine
result types. Other passes such as `simplify-shape-related-ops-onnx`,
`onnx-dim-analysis`, and `remove-same-onnx-dim` make dynamic shape information
more usable.

### ONNX-to-ONNX Rewriting

The ONNX dialect is not just imported and immediately lowered. It is also
rewritten while remaining ONNX.

`decompose-onnx` turns complex or inconvenient ops into simpler ONNX patterns.
`recompose-onnx` recognizes patterns that should become a larger op again.
`constprop-onnx` folds constant ONNX computations. `onnx-op-transform` and
`onnx-hybrid-transform` run repeated combinations of these steps until a
threshold or fixed point is reached.

### Versioned Ops

Some operations have versioned spellings such as `onnx.ClipV6`,
`onnx.ResizeV11`, `onnx.PadV18`, or `onnx.ReduceMeanV13`. These exist because
ONNX operator semantics have changed across opsets.

Versioned operations let the compiler preserve the behavior of an older ONNX
model without pretending it means exactly the same thing as the newest schema.

## Types and attributes

The ONNX dialect primarily uses MLIR tensor types. It also defines ONNX-specific
types and attributes:

| Type or attribute | Meaning |
| --- | --- |
| `!onnx.String` | ONNX string scalar element type. |
| `!onnx.Seq<...>` | ONNX sequence type; usually a sequence of tensors. |
| `!onnx.Opt<...>` | ONNX optional type around a tensor or sequence. |
| `NoneType` via `onnx.NoValue` | Sentinel for missing optional ONNX values. |
| `#onnx.encoding<...>` | Tensor layout encoding, such as standard layout, `NCHWxC`, or `KCNMxCyK`. |

The tensor encoding attribute is used when ONNX-MLIR represents custom data
layouts, especially for convolution-oriented transformations. `onnx.LayoutTransform`
can move tensors between layouts.

## Operation reference

::: {.op-index dialect="onnx"}
:::

This revision defines 261 `onnx.*` operations: 244 generated from ONNX operator
definitions and 17 ONNX-MLIR helper operations.

The generated operations in [`src/Dialect/ONNX/ONNXOps.td.inc`](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Dialect/ONNX/ONNXOps.td.inc) follow
model schemas. Use the operation lookup for the exact versioned name
and its input fields.

### ONNX-MLIR Helper Ops

These are defined in [`src/Dialect/ONNX/AdditionalONNXOps.td`](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Dialect/ONNX/AdditionalONNXOps.td). Some assist
lowering, some represent missing optional values, and some encode compiler
patterns that are not direct ONNX model nodes.

```text
onnx.BatchNormalizationInferenceMode
onnx.ConcatShapeTranspose
onnx.Custom
onnx.Dim
onnx.DimGroup
onnx.EntryPoint
onnx.Fused
onnx.Im2Col
onnx.LayoutTransform
onnx.MaxPoolSingleOut
onnx.NoValue
onnx.PrintSignature
onnx.RMSLayerNormalization
onnx.Return
onnx.ShapeTransform
onnx.UpsampleAndPad
onnx.Yield
```

For example, `onnx.TensorScatter` describes a tensor update
from the model, such as writing new entries into an attention
cache. Its result is a value. Whether the compiler can reuse
the old cache's allocation is a separate decision. In contrast,
`onnx.Fused` groups operations for joint code generation. Its
`kind` tells the lowering which fusion it is seeing. The
absence of a node called `Fused` in the original model is
therefore unsurprising.

## Operation Families

The full list is large, but most operations fall into a few learnable groups.

| Family | Examples | What to learn first |
| --- | --- | --- |
| Elementwise math | `onnx.Add`, `onnx.Mul`, `onnx.Exp`, `onnx.Tanh`, `onnx.Relu` | Broadcasting, element types, constant folding. |
| Tensor shape and movement | `onnx.Reshape`, `onnx.Transpose`, `onnx.Gather`, `onnx.Slice`, `onnx.Concat` | Shape inference and dynamic dimensions. |
| Reductions | `onnx.ReduceMean`, `onnx.ReduceSum`, `onnx.ArgMax`, `onnx.TopK` | Axis handling, keepdims, opset differences. |
| Neural-network layers | `onnx.Conv`, `onnx.AveragePool`, `onnx.BatchNormalization`, `onnx.LayerNormalization` | Layouts, padding, kernels, and lowering strategy. |
| Matrix and attention | `onnx.MatMul`, `onnx.Gemm`, `onnx.Einsum`, `onnx.Attention`, `onnx.Softmax` | Dense linear algebra and transformer-style graphs. |
| Recurrent and control flow | `onnx.RNN`, `onnx.GRU`, `onnx.LSTM`, `onnx.If`, `onnx.Loop`, `onnx.Scan` | Regions/subgraphs and sequence dimensions. |
| Quantization | `onnx.QuantizeLinear`, `onnx.DequantizeLinear`, `onnx.QLinearConv`, `onnx.QLinearMatMul` | Scale, zero point, integer tensor semantics. |
| Sequences and optionals | `onnx.SequenceInsert`, `onnx.SequenceAt`, `onnx.Optional`, `onnx.NoValue` | Non-tensor values in an ONNX graph. |
| Classical ML | `onnx.TreeEnsembleClassifier`, `onnx.SVMRegressor`, `onnx.LabelEncoder`, `onnx.Normalizer` | ONNX is broader than neural networks. |
| Compiler helpers | `onnx.EntryPoint`, `onnx.Return`, `onnx.Dim`, `onnx.LayoutTransform` | ONNX-MLIR infrastructure around the model. |

## Transformations and conversions

ONNX-MLIR has a rich set of ONNX-level transformations before final lowering.

### ONNX-to-ONNX Transform Passes

| Pass | What it does |
| --- | --- |
| `shape-inference` | Refines ONNX result types using ONNX shape helpers. |
| `constprop-onnx` | Folds constant ONNX computations. |
| `decompose-onnx` | Rewrites complex ONNX ops into simpler ONNX subgraphs. |
| `recompose-onnx` | Recognizes useful ONNX subgraphs and replaces them with larger ONNX ops. |
| `conv-opt-onnx` | Performs convolution-oriented ONNX optimizations, including optional SIMD data layout handling. |
| `onnx-op-transform` | Iteratively runs ONNX decomposition, recomposition, shape inference, convolution optimization, and constant propagation. |
| `onnx-hybrid-transform` | Configurable transform that can combine shape inference, canonicalization, constant propagation, decomposition, convolution-to-matmul, and recomposition. |
| `simplify-shape-related-ops-onnx` | Simplifies ONNX shape-related operations and propagates useful shape information. |
| `remove-same-onnx-dim` | Removes duplicated `onnx.Dim` operations that refer to the same dimension. |
| `onnx-dim-analysis` | Analyzes dynamic dimensions and relationships among ONNX tensor dimensions. |
| `replace-op-with-its-operand` | Replaces selected one-result ONNX ops with one of their operands, controlled by node-name regex options. |
| `set-onnx-node-name` | Adds `onnx_node_name` attributes when missing. |
| `onnx-cse-with-node-name` | Runs CSE while preserving ONNX node-name attributes. |
| `append-decoding-strategy` | Appends decoding logic such as greedy, top-k, or top-p for decoder models. |
| `standard-func-return` | Replaces `onnx.Return` with standard `func.return` before lowerings that expect Func dialect returns. |
| `scrub-disposable` | Cleans disposable ONNX constant data structures. |
| `instrument-onnx-runtime-signature` | Instruments ONNX runtime signature information. |
| `onnx-pre-krnl-verify` | Verifies ONNX IR before lowering to Krnl. |
| `test-onnx-reify-result-shapes` | Test-only pass for `reifyResultShapes` support. |

### Conversion Passes

| Pass | Target | What it does |
| --- | --- | --- |
| `convert-onnx-to-krnl` | `krnl` | Main CPU-oriented lowering path from ONNX frontend ops to ONNX-MLIR's loop-building Krnl dialect. |
| `convert-onnx-to-linalg` | `linalg` | Lowers selected ONNX ops to Linalg; has options for choosing which ops use this path. |
| `convert-onnx-to-stablehlo` | `stablehlo` | Lowers supported ONNX math, NN, RNN, and tensor ops to StableHLO. |
| `convert-onnx-to-tosa` | `tosa` | Lowers a supported subset of ONNX ops to TOSA. |
| `rewrite-onnx-for-zhigh` | ONNX/NNPA preparation | Rewrites ONNX patterns into forms suitable for IBM z/Architecture NNPA ZHigh lowering. |
| `convert-onnx-to-zhigh` | `zhigh` | Converts supported ONNX ops to NNPA ZHigh ops. |
| `convert-zhigh-to-onnx` | `onnx` | Rewrites some ZHigh stick/unstick patterns back to ONNX operations. |

Related NNPA passes such as `device-placement`, `nnpa-quant-ops-selection`, and
`generate-config-file` are not ONNX dialect passes in the narrow sense, but they
shape which ONNX subgraphs are placed on the accelerator path.

## How to Read ONNX IR

An imported model often looks like a `func.func` containing `onnx.*` operations:

```mlir
func.func @main_graph(%arg0: tensor<1x3x224x224xf32>,
                      %arg1: tensor<64x3x7x7xf32>) -> tensor<1x64x112x112xf32> {
  %none = "onnx.NoValue"() {value} : () -> none
  %0 = "onnx.Conv"(%arg0, %arg1, %none) {
    auto_pad = "NOTSET",
    dilations = [1, 1],
    group = 1 : si64,
    kernel_shape = [7, 7],
    pads = [3, 3, 3, 3],
    strides = [2, 2]
  } : (tensor<1x3x224x224xf32>, tensor<64x3x7x7xf32>, none)
    -> tensor<1x64x112x112xf32>
  onnx.Return %0 : tensor<1x64x112x112xf32>
}
```

The third operand represents the missing bias. `onnx.Return` marks the
model return here; `standard-func-return` can turn it into `func.return`
for a lowering that expects standard function terminators.

## A second shape puzzle: why 112?

In the convolution just above, read the input as batch, channels,
height and width. Each of the 64 filters consumes three channels.
There are seven kernel positions along each spatial axis, unit
dilation, three padding positions on either side, and a stride of
two. The last valid starting point determines the output count:

```text
effective kernel = (7 - 1) * 1 + 1 = 7
output height    = floor((224 + 3 + 3 - 7) / 2) + 1 = 112
```

Width follows the same calculation. Batch stays at one and
the filter count sets the output channels. That accounts for
all four dimensions of `1x64x112x112`. The optional bias is
absent; it wasn't replaced by an allocated tensor of zeros.

If the model produces 111 positions instead, check padding,
dilation and stride **before** looking at a vectorized loop.
If it has the right shape but wrong values near the edges,
compare how the lowering handles padding. If only older models
fail, check the imported opset and defaults. These investigations
start at different facts in the same operation.

## Sources and tests

- [Dialect definitions](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Dialect/ONNX/ONNX.td)
- [Shape inference driver](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Dialect/ONNX/Transforms/ShapeInference.cpp) shows how more precise types propagate.
- [Shape inference tests](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/test/mlir/onnx/onnx_shape_inference.mlir) include convolution, padding and partial shapes.
- [Elementwise lowering](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Conversion/ONNXToKrnl/Math/Elementwise.cpp) turns broadcasting into accesses.
- [Pass declarations and options](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Transform/Passes.td)
