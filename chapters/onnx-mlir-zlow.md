# ONNX-MLIR `zlow` Dialect

Follow the result of one ReLU through [ZHigh](onnx-mlir-zhigh.md).
A tensor goes in and a tensor comes out. After conversion the
operation has **no result at all**, but the function still returns
an array of answers. Did the compiler lose the computation?

ZLow is the layer of ONNX-MLIR that makes storage and the IBM Z
Neural Network Processing Assist (NNPA) library interface explicit.
The compiler allocates space for the answer and passes that space
to the operation. The result of the computation is now a change
to memory. This distinction determines how you trace an incorrect
value and which instructions an optimizer may safely remove.

## Three buffers for one input

Start with an already transformed, three-dimensional tensor. This
isolates the kernel from the cost of moving into and out of device
layout. In an ONNX-MLIR build with NNPA enabled, lower
[relu3.mlir](../examples/ecosystem/relu3.mlir):

```bash
onnx-mlir-opt examples/ecosystem/relu3.mlir \
  --march=z16 --maccel=NNPA --shape-inference \
  --convert-onnx-to-krnl --canonicalize
```

Why a pass with `krnl` in its name? The accelerator registers
extra conversion patterns with the same pass that lowers the
rest of the model to [Krnl](onnx-mlir-krnl.md). A mixed result
is expected. Here is the interesting part, with temporary names
chosen for their roles and the initialization code abbreviated:

```text
%out = memref.alloc() ... : memref<3x4x5xf16, #map>
%shape = memref.alloc() ... : memref<3xi64>
... store 3, 4, 5 into %shape ...
"zlow.relu"(%x, %shape, %out) <{layout = "3D"}> :
    (memref<3x4x5xf16, #map>, memref<3xi64>,
     memref<3x4x5xf16, #map>) -> ()
return %out : memref<3x4x5xf16, #map>
```

- `%x` supplies 60 logical values. For ordinary finite inputs,
  each negative entry should become zero and each positive entry
  should survive.
- `%shape` supplies **three integers**, not 60 values. It describes
  the logical dimensions to code that builds the runtime descriptors.
- `%out` is the allocation the kernel fills. The `return` uses
  the reference produced by `memref.alloc`, not an SSA value
  produced by `zlow.relu`.

Draw just the SSA arrow from the allocation to the return and you
will miss the kernel. Instead list every operation that can write
to the allocation, including through aliases. Erasing the ReLU
merely because it has no SSA users would let the caller read
uninitialized storage.

## Read the map before counting bytes

The test uses this [affine map](affine.md) for layout `3D`:

```text
(d0, d1, d2) -> (0, d2 floordiv 64, d0,
                 d1 floordiv 32, d1 mod 32, d2 mod 64)
```

Take the last valid logical position, `[2, 3, 4]`. Dividing 4
by 64 and 3 by 32 gives two zero quotients, so the transformed
coordinates are `[0, 0, 2, 0, 3, 4]`. In a wider input, changing
the last position from 63 to 64 increments the second coordinate
and resets the final coordinate to zero. Those quotient and
remainder pairs separate whole tiles from positions inside a tile.

The map describes where to find an element. It does **not** tell
the runtime that the model has six logical dimensions, nor does
60 times the element size tell you the size of a padded, aligned
allocation. There is a second trap here: the transformed storage
uses `f16` as a container for DLFloat16. Reading the bits as an
ordinary IEEE half is not a reliable way to check the values.
Inspect them after a matching conversion back to the host format.

## Operation reference

::: {.op-index dialect="zlow"}
:::

## Data model

The central data object is a zTensor memref. The source defines a `ZMemRef` constraint for memrefs whose element type is the dialect's DLFloat16 container, represented with MLIR `f16`. Quantized paths use `ZQMemRef`, which can hold either that DLF16 container or `i8`. Scalar floating control values use rank zero memrefs, such as `memref<f32>`, for values like reciprocal scale and offset operands.

Shape operands are explicit. For example, matrix multiply uses a shape buffer describing the matrix dimensions and stacked form; recurrent operations use a shape buffer for sequence, batch, direction, and hidden dimensions; convolution and pooling use shape buffers with kernel, stride, padding, and image dimensions. Do not reuse the length-three shape buffer from ReLU for one of these operations just because the input rank happens to match.

## Elementwise and Activation Ops

`zlow.add`, `zlow.sub`, `zlow.mul`, `zlow.div`, `zlow.min`, and `zlow.max` are binary zTensor operations. They consume two zTensor inputs, a shape buffer, an output zTensor, and a layout attribute. They map directly to zDNN elementwise APIs such as add, subtract, multiply, divide, minimum, and maximum.

`zlow.log`, `zlow.exp`, `zlow.invsqrt`, `zlow.relu`, `zlow.gelu`, `zlow.tanh`, `zlow.sigmoid`, and `zlow.sqrt` are unary zTensor operations. They carry one zTensor input, shape information, an output zTensor, and a layout. `zlow.leakyrelu` is in the same family but also carries an `alpha` attribute, with the dialect definition giving it a default of `0.01`.

The lesson from these operations is that even simple math is no longer represented as abstract scalar formulas. Each op says, "call this NNPA/zDNN operation over this zTensor layout and write this output buffer."

## Softmax and Reductions

`zlow.softmax` lowers a softmax over a zTensor input. It takes an explicit work area, a shape buffer, an output buffer, and an activation function attribute. The supported activation choices in this layer include the normal softmax behavior and a log-softmax form.

`zlow.reducemax` and `zlow.reducemin` represent zDNN reduction operations. They also use a work area, shape information, output memory, and layout metadata. Their presence shows why `zlow` is more ABI-like than algebra-like: temporary scratch space becomes part of the IR because the runtime call requires it.

## Matrix and Recurrent Ops

`zlow.matmul` represents NNPA matrix multiplication. It has zTensor inputs for left and right operands, a bias input, a shape buffer, and an output. Its attributes describe broadcasting and layout variants, including `is_bcast1`, `is_bcast23`, `is_stacked`, `transposeA`, and `transposeB`. These attributes preserve lowering decisions that are relevant to the zDNN call rather than to generic linear algebra.

`zlow.quantizedMatmul` is the quantized matrix multiply form. It has quantized zTensor inputs and explicit scale and offset operands for input, weights, bias, and output. Its attributes include quantized type strings for the operands, whether the operation is stacked or broadcast, whether the bias was precomputed, whether clipping is disabled, and whether the output should be dequantized. This operation matters when learning how quantization crosses the boundary from high level graph meaning into runtime-level metadata.

`zlow.lstm` and `zlow.gru` are recurrent neural network operations. They take input state, initial state, weights, biases, work areas, shape buffers, and output buffers. `zlow.lstm` writes both hidden and cell outputs, while `zlow.gru` writes the hidden output. Their attributes include direction, whether all time steps should be returned, and whether the operation is a previous layer form. These ops are good examples of how one MLIR operation can represent a large runtime kernel rather than a small primitive instruction.

For `zlow.sdpa3d` the shape buffer has five entries:
`[s, m, n, p, q]`. In the [ZHigh attention example](onnx-mlir-zhigh.md)
these are `[2, 3, 4, 5, 6]`. The destination has logical shape
`[2, 3, 6]`, but the implementation still needs the inner
dimension 4 and key count 5 to form the intermediate scores.
Check `transposeKT` before interpreting the key buffer:
zero expects transposed keys, one requests a transpose in
hardware. An additive mask can have fewer groups if its
leading dimension divides `s`.

## Layout Movement Ops

`zlow.stick` converts ordinary CPU-side tensor memory into zTensor layout. `zlow.unstick` converts zTensor layout back into ordinary CPU memory. These are central to NNPA lowering because the accelerator consumes and produces data in specific zDNN layouts, while the surrounding compiler and runtime may use ordinary dense memory.

`zlow.stickForLSTM` and `zlow.stickForGRU` are specialized stick operations for recurrent gate data. LSTM uses the four gate order F, I, C, O, while GRU uses the three gate order Z, R, H. These operations show that layout conversion can be semantic: it is not always a plain reshape or transpose, because the target runtime expects gates to be packed in a specific way.

`zlow.quantizedStick` sticks either `i8` or `f32` input data into a quantized zTensor representation. It takes reciprocal scale and offset operands and a `q_type` attribute. The verifier accepts quantized type names for DLF16, int8, and weights, and checks that the output element type and scale or offset element types are consistent with the declared quantized form.

`zlow.reshape` is a zTensor reshape. It carries input and output layouts, and the rewrite pass can lower it to `memref.reinterpret_cast` when it is only changing the view of the underlying zTensor memory. The important beginner point is that `zlow.reshape` is not a generic tensor reshape. It is a zTensor memory reinterpretation when layouts and shapes make that legal.

## Neural Network Kernel Ops

`zlow.conv2d` represents a 2D convolution. It consumes input, kernel, and bias zTensors plus a shape buffer and output zTensor. It also records kernel shape, strides, padding type, and activation function. That compact operation stands for a concrete zDNN convolution call.

`zlow.avgpool2d` and `zlow.maxpool2d` represent 2D pooling. Both carry input, shape, output, kernel shape, strides, and padding type. `zlow.meanreduce2d` represents a 2D mean reduction over a zTensor input with shape and output operands. `zlow.batchnorm` models zDNN batch normalization with input, scale-like and bias-like operands, shape information, and output.

These operations are important because they show where ONNX graph concepts become accelerator library entry points. The compiler is no longer trying to preserve the full ONNX operator surface; it is selecting the subset and form that NNPA can execute.

## Helper and Conversion Ops

`zlow.dummy` is an identity-like helper operation. It exists to make intermediate IR valid or to work around cases where another transformation cannot handle multiple dereferences from the same producer. The dialect includes a declarative rewrite rule, `RemoveDummyOpPattern`, that replaces `zlow.dummy(X)` with `X`, so this operation should disappear after canonicalization.

`zlow.dlf16_to_f32` and `zlow.f32_to_dlf16` convert scalar values between the DLF16 container representation and `f32`. `zlow.vec_dlf16_to_f32` and `zlow.vec_f32_to_dlf16` perform vectorized forms of the same conversions. These are used by data movement and stick expansion code because the surrounding CPU loops may need to load, convert, and store values explicitly. The combine rules also include `DLF16ConversionOpPattern`, which removes an unnecessary `dlf16_to_f32` followed by `f32_to_dlf16` pair.

## Transformations and conversions

The main producer-side conversion is `populateZHighToZLowConversionPattern`. It converts NNPA `zhigh` operations into concrete `zlow` operations. The registered patterns include lowering for stick, unstick, recurrent gate sticking, stickified constants, scalar and vector data conversions, binary and unary elementwise operations, reshape, reduce min and max, softmax, mean reduce, leaky relu, matmul, LSTM, GRU, batch normalization, convolution, pooling, quantized stick, quantized matmul, and extended layout transforms.

`zlow-rewrite` is the main cleanup and simplification pass for ZLow IR. Its patterns include `ReshapeToReinterpretCastPattern`, `StickRemovalPattern`, `UnstickRemovalPattern`, `UnstickStickRemovalPattern`, `StickViewUnstickRemovalPattern`, and `UnstickLoadStoreStickRemovalPattern`. The pass tries to remove layout traffic that does not need to survive. It can replace a zTensor reshape with a memref reinterpret cast, delete unused stick or unstick operations, remove an unstick followed by a stick with compatible layouts, and forward affine load/store traffic directly between stickified memrefs.

`zlow-stick-expansion` is the stick and unstick optimization pass. Depending on compiler options, it expands `zlow.stick` and `zlow.unstick` into explicit loops and conversion operations, or at least adjusts allocation sizes and alignment for runtime requirements. This is where high level layout movement can become ordinary memref, affine, and conversion code.

`zlow-dummyop-for-multideref` inserts `zlow.dummy` in repeated-operand situations so later memory normalization can proceed. Because `zlow.dummy` canonicalizes away, this pass is a temporary structural aid rather than a semantic operation that should remain visible in final code.

The consumer-side conversion is `populateZLowToLLVMConversionPattern`. It lowers `zlow` operations to LLVM dialect constructs and zDNN runtime calls. Elementwise operations are mapped to zDNN APIs such as `ZDNN_ADD`, `ZDNN_SUB`, `ZDNN_MUL`, `ZDNN_DIV`, `ZDNN_MIN`, `ZDNN_MAX`, `ZDNN_LOG`, `ZDNN_EXP`, `ZDNN_INVSQRT`, `ZDNN_RELU`, `ZDNN_GELU`, `ZDNN_TANH`, `ZDNN_SIGMOID`, and `ZDNN_SQRT`. Other lowering classes handle stick, unstick, softmax, leaky relu, reductions, matmul, quantized matmul, LSTM, GRU, convolution, pooling, mean reduction, batch normalization, and DLF16 conversions.

In the ONNX-MLIR NNPA pipeline, the accelerator registers `zlow::ZLowDialect` as legal during ONNX to Krnl lowering, populates ZHigh-to-ZLow patterns there, runs ZLow rewrite and stick optimization passes, and finally lowers remaining Krnl and all ZLow operations to LLVM. Instrumentation can also target the `ZLow` stage and match `zlow.*` operations, which makes this dialect a practical debugging checkpoint.

## Change one dimension

Replace both occurrences of `3x4x5` in the input file with
`3x?x5` and run the command again. Before looking at the output,
decide which buffer needs a dynamic allocation.

Only the size of the **data** allocation changes with the middle
dimension. The shape buffer still holds three integers. In the
lowering test, `memref.dim` reads dimension 1 of the input. One use
of that index sizes the output and another converts it to `i64`
for slot 1 of the shape buffer. With a middle extent of 7, the
descriptor must see `[3, 7, 5]` and the kernel must produce 105
logical elements. If only the dynamic case fails, compare the
two uses of this one value before investigating the arithmetic.

Now follow the [ReLU call construction](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Conversion/ZLowToLLVM/ZLowToLLVM.cpp#L884).
The lowering builds input and output zTensor descriptors. It
passes the input descriptor, a null clipping pointer and the
output descriptor to the zDNN call. The middle argument is
**not** the shape buffer from the middle operand of `zlow.relu`.
The descriptors already encode that information. The null
pointer says the ONNX operation did not request an upper clip.

This is a compiler inspection exercise. Producing this IR checks
how the call is assembled; it does not execute a kernel on IBM Z.

## Sources and tests

- [Dialect definitions](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Dialect/ZLow/ZLow.td)
- [Static and dynamic ReLU regression cases](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/test/mlir/accelerators/nnpa/conversion/zhigh-to-zlow/relu.mlir)
- [Allocation, shape construction and kernel selection](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Conversion/ZHighToZLow/ZHighToZLow.cpp)
- [Layout cleanup and expansion patterns](https://github.com/onnx/onnx-mlir/tree/20907382691e30fd0f672774302952c8234e94e5/src/Accelerators/NNPA/Transform/ZLow)
