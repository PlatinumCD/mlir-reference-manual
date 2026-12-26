# `linalg` Dialect

A matrix product should give 32 in the upper-left corner. Your
program gives 42. The input matrices are correct. Before looking
at the multiplication, inspect the ten that was already in the
output buffer.

In `linalg.matmul` the output is also an **input to the accumulation**.
The operation says which elements to multiply, which contributions
belong together and which destination receives them. The compiler
can use that structure to tile the work, fuse a producer, choose a
library call or produce explicit loops. Starting from three arbitrary
loops would make it recover much of that information first.

## Calculate one output before reading the whole operation

Here is [matmul.mlir](../examples/matmul.mlir). Assume the three
buffers are valid, initialized and do not overlap.

```mlir
func.func @update(%a: memref<2x3xf32>, %b: memref<3x2xf32>,
                  %c: memref<2x2xf32>) {
  linalg.matmul ins(%a, %b : memref<2x3xf32>, memref<3x2xf32>)
               outs(%c : memref<2x2xf32>)
  return
}
```

Use these small matrices; each number is exactly representable in
`f32`.

```text
A = [ 1  2  3 ]    B = [ 4  1 ]    C before = [ 10  0 ]
    [ 0  1  0 ]        [ 5  0 ]               [  0  0 ]
                       [ 6  2 ]
```

For output row 0, column 0, read row 0 of A and column 0 of B.
The reduction starts with 10. The three products are 4, 10 and
18, so the running values are 14, 24 and 42. The complete output
is `[[42, 7], [5, 0]]`. If the intended operation is just `A × B`,
initialize C to zero first. A fresh allocation alone does not
promise zeros.

## Decode the information inside the name

```bash
mlir-opt examples/matmul.mlir --linalg-generalize-named-ops
```

The output now contains `linalg.generic`, three indexing maps,
three iterator kinds and a block of scalar operations. Rename the
iteration coordinates `m`, `n` and `k`. To understand any one
iteration, substitute its coordinates into all three maps.

| Operand | Map | At `(m, n, k) = (0, 0, 2)` |
|---|---|---|
| A | `(m, n, k) -> (m, k)` | A[0, 2] is 3. |
| B | `(m, n, k) -> (k, n)` | B[2, 0] is 6. |
| C | `(m, n, k) -> (m, n)` | C[0, 0] contains 24 at this step. |

The scalar block receives 3, 6 and 24. It multiplies the first
two, adds the third and yields 42. It has no loops of its own.
The enclosing operation supplies the iteration space.

The C map leaves out `k`. Varying `k` returns to the same output
position, so the third iterator is a reduction. Varying `m` or
`n` selects another output position, so those dimensions are
parallel here. That distinction does not launch any hardware threads.
It tells a transformation which parts of the iteration space play
which roles.

## Lower the same program into loops

```bash
mlir-opt examples/matmul.mlir --convert-linalg-to-loops
```

Find the three `scf.for` upper bounds: 2, 2 and 3. The inner body
loads A at `(m, k)`, B at `(k, n)` and C at `(m, n)`, then stores
the updated accumulator back to C. That third load is the evidence
that the initial ten mattered. The loop nest performs twelve scalar
multiply-add steps across four outputs.

Compare this with `--linalg-generalize-named-ops`. Generalization
exposes the recipe while preserving the structured operation.
Loop conversion commits to a particular traversal. A pattern that
recognizes a matrix product directly may prefer the named form.
A fusion pattern written for generic indexing maps may prefer the
second. A backend that needs explicit control flow can use the third.
The next consumer determines which information is worth preserving.

## Why tensor and buffer versions both exist

In this example the output buffer is updated in place. In the
tensor version, a destination supplies initial values and the
operation returns a new tensor. That permits transformations to
reason about versions without first resolving every alias.
[Bufferization](bufferization.md) later decides whether the two
versions can share storage. The choice of destination still affects
the mathematics in both forms.

## Core concepts

### Structured Operations

A Linalg structured operation describes:

- inputs
- output destinations
- an iteration space
- indexing maps
- iterator types
- a scalar body

The scalar body works on individual elements, not whole tensors. Linalg uses the
operation metadata to decide which elements those scalar arguments correspond
to.

### Destination-Passing Style

Linalg uses destination-passing style.

An op does not simply say "produce a result". It also says where the result is
initialized or written.

For tensors:

```mlir
%empty = tensor.empty() : tensor<4x16xf32>
%result = linalg.fill ins(%cst : f32)
                      outs(%empty : tensor<4x16xf32>)
                      -> tensor<4x16xf32>
```

The output tensor operand is the destination. The op returns a new tensor value.

For memrefs:

```mlir
linalg.fill ins(%cst : f32) outs(%buffer : memref<4x16xf32>)
```

The destination is written in place and the operation has no tensor result.

This distinction is important:

- tensor semantics are value semantics
- memref semantics are buffer mutation semantics

### Inputs, Outputs, and Inits

Linalg often calls its destination operands `outs` or `inits`.

An output operand may be used in the scalar body. For example, matrix
multiplication accumulates into the current output element:

```text
C[m, n] = C[m, n] + A[m, k] * B[k, n]
```

That means the output is both the destination and the initial accumulator.

Other ops, such as a pure elementwise map, may ignore the previous output value
and use the destination only for shape and storage.

### Indexing Maps

Indexing maps connect loop dimensions to operand dimensions.

For matrix multiplication, the logical loops are `(m, n, k)`:

```mlir
affine_map<(m, n, k) -> (m, k)>  // A
affine_map<(m, n, k) -> (k, n)>  // B
affine_map<(m, n, k) -> (m, n)>  // C
```

The maps explain:

- how to read `A`
- how to read `B`
- how to read or write `C`

This is the core of `linalg.generic`. The scalar body does the math, while the
indexing maps describe how that math is applied over tensors or buffers.

### Iterator Types

Each loop dimension has an iterator type.

The iterator kinds in this revision are:

- `parallel`: iterations describe independent work along that axis.
- `reduction`: iterations combine contributions to a shared result.

Windowed operations use indexing relationships and reduction axes.
A sliding window is not a third iterator kind in this revision.

For matmul:

```text
m: parallel
n: parallel
k: reduction
```

This tells transformations which loops can be parallelized and which loops must
combine values.

### Regions and `linalg.yield`

`linalg.generic`, `linalg.map`, `linalg.reduce`, and many named structured ops
contain regions.

The region receives scalar block arguments. It must end with `linalg.yield`,
which returns scalar values for the output destinations.

Example:

```mlir
^bb0(%a: f32, %b: f32, %out: f32):
  %sum = arith.addf %a, %b : f32
  linalg.yield %sum : f32
```

`linalg.yield` is not a function return. It returns one scalar iteration result
to the enclosing Linalg op.

### Named, Category, and Generic Forms

Linalg operations come in several levels of specificity.

`linalg.generic` is the most general structured form. It explicitly stores
indexing maps, iterator types, and a scalar region.

Category ops are structured but more constrained. Examples include:

- `linalg.elementwise`
- `linalg.contract`
- `linalg.map`
- `linalg.reduce`
- `linalg.broadcast`
- `linalg.transpose`

Named ops are the most recognizable forms:

- `linalg.matmul`
- `linalg.conv_2d_nhwc_hwcf`
- `linalg.fill`
- `linalg.pooling_nhwc_max`

The dialect has passes that convert between these forms. Generalization goes
from named or category ops toward `linalg.generic`. Specialization tries to
recognize a generic op as a category or named op.

### Tensor and MemRef Semantics

The same Linalg computation can exist over tensors or memrefs.

Tensor form:

```text
ins(tensor values) outs(init tensor) -> result tensor
```

Memref form:

```text
ins(memrefs) outs(output memref)
```

Tensor form is better before bufferization. Memref form is better when lowering
to explicit loops and stores.

### Library Calls

Some Linalg ops can lower to external library calls. The generic path is
`convert-linalg-to-std`, which turns a Linalg op with a library call name into a
`func.call`.

This is not the same as loop lowering. Loop lowering expands the operation into
explicit loads, scalar computation, and stores. Library-call lowering delegates
the computation to an external implementation.

## Operations

::: {.op-index dialect="linalg"}
:::

The 78 operations in this revision include general building blocks and named
computations. Use the names to identify what a pass can match directly.

### Structural and Support Operations

| Operation | Meaning |
| --- | --- |
| `linalg.generic` | Fully explicit structured op with indexing maps, iterator types, inputs, outputs, and scalar region. |
| `linalg.yield` | Terminator for Linalg regions. Yields scalar values to the enclosing structured op. |
| `linalg.index` | Reads the current loop induction value for a dimension inside a Linalg structured op. |

### Category Operations

| Operation | Meaning |
| --- | --- |
| `linalg.map` | Elementwise map with a user-provided scalar mapper region. |
| `linalg.reduce` | Reduction over selected dimensions with a combiner region. |
| `linalg.transpose` | Materializing transpose. Moves data according to a permutation. |
| `linalg.broadcast` | Materializing broadcast into a larger destination shape. |
| `linalg.elementwise` | Category op for unary, binary, or ternary elementwise functions. |
| `linalg.contract` | General contraction op with explicit indexing maps. |

### One elementwise operation, many functions

Older examples may spell a tensor addition `linalg.add`.
This snapshot uses an elementwise **kind** instead. The
operation name determines which structural rules apply; the
kind chooses the scalar calculation. For example:

```mlir
func.func @pairwise(%x: tensor<4xf32>, %y: tensor<4xf32>)
    -> tensor<4xf32> {
  %out = tensor.empty() : tensor<4xf32>
  %z = linalg.elementwise <add>
      ins(%x, %y : tensor<4xf32>, tensor<4xf32>)
      outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %z : tensor<4xf32>
}
```

With `x = [1,2,3,4]` and `y = [5,6,7,8]`, `<add>` yields
`[6,8,10,12]`. With `<mul>` the same indexing and iteration
give `[5,12,21,32]`. A pass matching `linalg.elementwise`
alone will find **both**. Test the kind before applying a
rewrite that is valid only for addition. For a calculation
not covered by a built-in kind, use a suitable region, for
example in `linalg.map` or `linalg.generic`.

### Scaling a contraction

[`linalg.scaled_contract`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td#L1235)
multiplies each input by its corresponding scale before forming
products and adding them into a floating-point accumulator.
The indexing maps decide where each scale is reused. With
a block size of 4, the map `k floordiv 4` sends reduction
positions 0 through 3 to scale 0 and positions 4 and 5 to
scale 1. Six positions therefore need two scales.

Suppose both input vectors contain six ones, the left scales
are `[2,3]`, the right scale is 1, and the initial accumulator
is 5. The answer is `5 + 4 * 2 + 2 * 3 = 19`. A single
scale applied after summation wouldn't represent the two
blocks. Distinguish the scales' indexing maps from the input
maps and the output map before deciding which factors can be
moved outside a reduction.

### Fill, Copy, and Random Fill

| Operation | Meaning |
| --- | --- |
| `linalg.fill` | Fill an output tensor or memref with a scalar value. |
| `linalg.copy` | Copy from one shaped value to another. |
| `linalg.fill_rng_2d` | Fill a 2D output with pseudo-random values in a range. |

### Contractions and Matrix-Like Operations

| Operation | Meaning |
| --- | --- |
| `linalg.matmul` | Matrix multiplication. |
| `linalg.batch_matmul` | Batched matrix multiplication. |
| `linalg.batch_reduce_matmul` | Batched/reduced matrix multiplication form. |
| `linalg.matvec` | Matrix-vector multiplication. |
| `linalg.vecmat` | Vector-matrix multiplication. |
| `linalg.batch_matvec` | Batched matrix-vector multiplication. |
| `linalg.batch_vecmat` | Batched vector-matrix multiplication. |
| `linalg.dot` | Dot product. |
| `linalg.mmt4d` | 4D packed matrix multiplication micro-kernel style operation. |
| `linalg.batch_mmt4d` | Batched `mmt4d`. |
| `linalg.quantized_matmul` | Quantized matrix multiplication with zero-point operands. |
| `linalg.quantized_batch_matmul` | Batched quantized matrix multiplication. |

### Convolution Operations

Generic convolution forms:

| Operation | Meaning |
| --- | --- |
| `linalg.conv_1d` | Generic 1D convolution. |
| `linalg.conv_2d` | Generic 2D convolution. |
| `linalg.conv_3d` | Generic 3D convolution. |

Named convolution layout forms:

| Operation |
| --- |
| `linalg.conv_1d_ncw_fcw` |
| `linalg.conv_1d_nwc_wcf` |
| `linalg.conv_2d_nchw_fchw` |
| `linalg.conv_2d_nchw_fchw_q` |
| `linalg.conv_2d_ngchw_fgchw` |
| `linalg.conv_2d_ngchw_gfchw` |
| `linalg.conv_2d_ngchw_gfchw_q` |
| `linalg.conv_2d_nhwc_fhwc` |
| `linalg.conv_2d_nhwc_fhwc_q` |
| `linalg.conv_2d_nhwc_hwcf` |
| `linalg.conv_2d_nhwc_hwcf_q` |
| `linalg.conv_2d_nhwgc_gfhwc` |
| `linalg.conv_2d_nhwgc_gfhwc_q` |
| `linalg.conv_3d_ncdhw_fcdhw` |
| `linalg.conv_3d_ndhwc_dhwcf` |
| `linalg.conv_3d_ndhwc_dhwcf_q` |

The suffix describes the layout of input and filter tensors. For example,
`nhwc_hwcf` indicates input layout `N,H,W,C` and filter layout `H,W,C,F`.
The `_q` variants represent quantized convolution forms.

### Depthwise Convolution Operations

| Operation |
| --- |
| `linalg.depthwise_conv_1d_ncw_cw` |
| `linalg.depthwise_conv_1d_nwc_wc` |
| `linalg.depthwise_conv_1d_nwc_wcm` |
| `linalg.depthwise_conv_2d_nchw_chw` |
| `linalg.depthwise_conv_2d_nhwc_hwc` |
| `linalg.depthwise_conv_2d_nhwc_hwc_q` |
| `linalg.depthwise_conv_2d_nhwc_hwcm` |
| `linalg.depthwise_conv_2d_nhwc_hwcm_q` |
| `linalg.depthwise_conv_3d_ncdhw_cdhw` |
| `linalg.depthwise_conv_3d_ndhwc_dhwc` |
| `linalg.depthwise_conv_3d_ndhwc_dhwcm` |

Depthwise convolution is separated because its channel semantics differ from
ordinary convolution.

### Pooling Operations

1D pooling:

| Operation |
| --- |
| `linalg.pooling_ncw_max` |
| `linalg.pooling_ncw_sum` |
| `linalg.pooling_nwc_max` |
| `linalg.pooling_nwc_max_unsigned` |
| `linalg.pooling_nwc_min` |
| `linalg.pooling_nwc_min_unsigned` |
| `linalg.pooling_nwc_sum` |

2D pooling:

| Operation |
| --- |
| `linalg.pooling_nchw_max` |
| `linalg.pooling_nchw_sum` |
| `linalg.pooling_nhwc_max` |
| `linalg.pooling_nhwc_max_unsigned` |
| `linalg.pooling_nhwc_min` |
| `linalg.pooling_nhwc_min_unsigned` |
| `linalg.pooling_nhwc_sum` |

3D pooling:

| Operation |
| --- |
| `linalg.pooling_ndhwc_max` |
| `linalg.pooling_ndhwc_min` |
| `linalg.pooling_ndhwc_sum` |

### Relayout Operations

| Operation | Meaning |
| --- | --- |
| `linalg.pack` | Convert a tensor or memref into a tiled packed layout, optionally with padding and outer-dimension permutation. |
| `linalg.unpack` | Convert a packed layout back to an unpacked destination layout. |

### Aggregate and Special Operations

| Operation | Meaning |
| --- | --- |
| `linalg.softmax` | Aggregate softmax op. Decomposes to smaller structured operations. |
| `linalg.winograd_filter_transform` | Filter transform for Winograd Conv2D lowering. |
| `linalg.winograd_input_transform` | Input transform for Winograd Conv2D lowering. |
| `linalg.winograd_output_transform` | Output transform for Winograd Conv2D lowering. |

## Attributes and Interfaces

### Iterator Type Attribute

Linalg iterator types describe loop dimensions:

```mlir
iterator_types = ["parallel", "parallel", "reduction"]
```

They are represented by the dialect's iterator type enum attribute.

### Elementwise and Function Attributes

The dialect defines attributes for generated region builders and category ops:

- `#linalg.elementwise_kind<...>`
- `#linalg.unary_fn<...>`
- `#linalg.binary_fn<...>`
- `#linalg.ternary_fn<...>`
- `#linalg.type_fn<...>`

Beginners usually encounter these indirectly through named ops and category ops.

### `LinalgOp` Interface

Most structured Linalg ops implement the Linalg structured interface. This lets
passes ask common questions:

- how many loops does the op have?
- which loops are parallel?
- which loops are reductions?
- what are the indexing maps?
- which operands are inputs?
- which operands are destinations?
- does the payload use a destination value?

This interface is why generic transformations can work on many different
Linalg ops.

### Contraction and Convolution Interfaces

Contraction ops such as `linalg.matmul`, `linalg.batch_matmul`, and
`linalg.contract` implement contraction-related interfaces. This is important
for vectorization and matmul-specific rewrites.

Convolution ops implement convolution-related interfaces. This lets passes
recognize image/filter/output structure without hard-coding every operation
name.

## Transformations

### Form Conversion

Linalg has several ways to represent the same computation:

```text
named op <-> category op <-> linalg.generic
```

Important passes:

| Pass | Meaning |
| --- | --- |
| `linalg-morph-ops` | Converts Linalg ops between named, category, and generic forms. |
| `linalg-generalize-named-ops` | Deprecated compatibility path from named ops to `linalg.generic`. |
| `linalg-specialize-generic-ops` | Deprecated compatibility path that tries to recognize `linalg.generic` as named ops. |

Generalization is reliable because every named structured op can be described
as a generic structured op. Specialization is best-effort because not every
generic op matches a known named op.

### Loop Lowering

Linalg can lower to loops once it has buffer semantics.

| Pass | Meaning |
| --- | --- |
| `convert-linalg-to-loops` | Lowers Linalg ops to `scf.for` loops. |
| `convert-linalg-to-parallel-loops` | Lowers parallel iterator dimensions to `scf.parallel` where possible. |
| `convert-linalg-to-affine-loops` | Lowers Linalg ops to `affine.for` style loops. |

The important precondition is buffer semantics. Tensor operands and tensor
results usually need bufferization before loop lowering.

### Elementwise Conversion and Fusion

| Pass | Meaning |
| --- | --- |
| `convert-elementwise-to-linalg` | Converts ranked tensor elementwise ops with the `ElementwiseMappable` trait to Linalg. |
| `linalg-fuse-elementwise-ops` | Fuses elementwise Linalg ops on tensors. |
| `linalg-fold-into-elementwise` | Folds `linalg.transpose` and `linalg.broadcast` producers into `linalg.elementwise` indexing maps when legal. |
| `linalg-inline-scalar-operands` | Inlines scalar operands into `linalg.generic` bodies. |

These passes are common in tensor pipelines where many small elementwise
operations should be combined before bufferization or vectorization.

### Shape and Layout Simplification

| Pass | Meaning |
| --- | --- |
| `linalg-fold-unit-extent-dims` | Removes unit-extent dimensions from Linalg ops on tensors. |
| `linalg-block-pack-matmul` | Packs matmul into blocked layouts, uses `linalg.mmt4d`, then unpacks back. |
| `simplify-depthwise-conv` | Simplifies depthwise convolution forms. |

`linalg.pack` and `linalg.unpack` are central to layout changes. They make
tiled layouts explicit so later transformations can reason about them.

### Aggregate and Decomposition Patterns

Some ops are intentionally aggregate forms. For example:

- `linalg.softmax`
- Winograd transform ops
- selected pack/unpack patterns
- selected convolution rewrites

These are usually decomposed by pattern-driven transformations or transform
dialect ops rather than a single public pass with the exact op name.

### Transform Dialect Extension

Linalg also provides many transform dialect operations under names such as:

- `transform.structured.match`
- `transform.structured.tile_using_for`
- `transform.structured.tile_using_forall`
- `transform.structured.fuse`
- `transform.structured.generalize`
- `transform.structured.specialize`
- `transform.structured.vectorize`
- `transform.structured.pack`
- `transform.structured.pad`
- `transform.structured.lower_pack`
- `transform.structured.lower_unpack`
- `transform.structured.split_reduction`
- `transform.structured.convert_conv2d_to_img2col`
- `transform.structured.winograd_conv2d`

These are not `linalg` dialect operations. They are transform dialect ops that
target Linalg payload operations. They matter when a pipeline uses explicit
transform scripts instead of only pass pipelines.

## Conversions and lowering

### Into Linalg

Common paths into Linalg:

| Pass | Direction |
| --- | --- |
| `convert-elementwise-to-linalg` | Ranked tensor elementwise ops to `linalg.generic`. |
| `convert-tensor-to-linalg` | Some Tensor dialect ops, notably tensor padding patterns, to Linalg-oriented IR. |
| `tosa-to-linalg` | TOSA ops to tensor and Linalg operations. |
| `tosa-to-linalg-named` | TOSA ops to Linalg named operations where possible. |

This is why Linalg often appears after model-level dialects.

### Linalg to Loops

After bufferization, Linalg can lower to loops:

```text
linalg.matmul on memrefs
  -> scf.for / scf.parallel / affine.for
  -> scalar arith + memref.load + memref.store
```

The lowering inlines the Linalg region into the innermost loop and replaces
`linalg.index` with the corresponding induction variable.

### Linalg to Library Calls

`convert-linalg-to-std` lowers Linalg ops with library call names to `func.call`.

The conversion canonicalizes memref layouts in function signatures because
library-call ABIs do not use MLIR's full layout information directly.

This path is different from loop lowering:

- loop lowering expands the computation
- library-call lowering delegates the computation

### Linalg to Vector and GPU-Oriented Forms

Vectorization, tiling, distribution, and GPU mapping are mostly implemented as
patterns and transform dialect operations rather than one simple public
conversion pass.

Conceptually:

```text
linalg structured op
  -> tiled linalg/scf form
  -> vector operations
  -> gpu or target-specific dialects
```

The reason this works is that Linalg exposes iterator types, indexing maps, and
contraction/convolution interfaces.

## More examples

### Tensor Matmul

```mlir
func.func @matmul_tensor(%a : tensor<4x8xf32>,
                         %b : tensor<8x16xf32>) -> tensor<4x16xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x16xf32>
  %init = linalg.fill ins(%zero : f32)
                      outs(%empty : tensor<4x16xf32>)
                      -> tensor<4x16xf32>
  %result = linalg.matmul
      ins(%a, %b : tensor<4x8xf32>, tensor<8x16xf32>)
      outs(%init : tensor<4x16xf32>)
      -> tensor<4x16xf32>
  return %result : tensor<4x16xf32>
}
```

This is tensor-value Linalg. The destination tensor initializes the result, and
the op returns a new tensor value.

### Generic Elementwise Add

```mlir
#id2 = affine_map<(d0, d1) -> (d0, d1)>

func.func @generic_add(%lhs : tensor<?x?xf32>,
                       %rhs : tensor<?x?xf32>,
                       %out : tensor<?x?xf32>) -> tensor<?x?xf32> {
  %result = linalg.generic {
      indexing_maps = [#id2, #id2, #id2],
      iterator_types = ["parallel", "parallel"]}
      ins(%lhs, %rhs : tensor<?x?xf32>, tensor<?x?xf32>)
      outs(%out : tensor<?x?xf32>) {
    ^bb0(%a : f32, %b : f32, %old : f32):
      %sum = arith.addf %a, %b : f32
      linalg.yield %sum : f32
  } -> tensor<?x?xf32>
  return %result : tensor<?x?xf32>
}
```

The indexing maps are identity maps, so every result element reads the matching
element from both inputs.

### Buffer Matmul

```mlir
func.func @matmul_buffer(%a : memref<4x8xf32>,
                         %b : memref<8x16xf32>,
                         %c : memref<4x16xf32>) {
  linalg.matmul
      ins(%a, %b : memref<4x8xf32>, memref<8x16xf32>)
      outs(%c : memref<4x16xf32>)
  return
}
```

This is buffer Linalg. It can lower directly to loops because the destination is
a memref that can be loaded and stored.

### Packing a Tensor

```mlir
func.func @pack_tensor(%src : tensor<16x32xf32>,
                       %dst : tensor<2x4x8x8xf32>)
    -> tensor<2x4x8x8xf32> {
  %packed = linalg.pack %src
      inner_dims_pos = [0, 1]
      inner_tiles = [8, 8]
      into %dst : tensor<16x32xf32> -> tensor<2x4x8x8xf32>
  return %packed : tensor<2x4x8x8xf32>
}
```

This makes a blocked layout explicit. The original `16x32` shape becomes
`2x4x8x8`, where the last two dimensions are tile dimensions.

### Softmax

```mlir
func.func @softmax(%input : tensor<2x4xf32>,
                   %out : tensor<2x4xf32>) -> tensor<2x4xf32> {
  %result = linalg.softmax dimension(1)
      ins(%input : tensor<2x4xf32>)
      outs(%out : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %result : tensor<2x4xf32>
}
```

`linalg.softmax` is an aggregate op. It represents a useful high-level pattern,
but it can be decomposed into smaller structured operations.

## Test a matrix kernel with a useful failure case

Keep the nonzero initial accumulator. Give A and B different,
nonsquare shapes. Give the two columns of B different values.
Together these choices expose an ignored destination, a swapped
index and an accidental transpose more effectively than a test
with two identity matrices.

For the product without the initial ten, a buffer-based initialization
can be as small as these two lines before the multiplication:

```mlir
%zero = arith.constant 0.0 : f32
linalg.fill ins(%zero : f32) outs(%c : memref<2x2xf32>)
```

If the reduction extent is zero there are no products at all. The
initial contents are the entire result. That edge case is a direct
test of what `outs` means.

## Common mistakes

- `linalg.transpose` moves data. `memref.transpose` is a metadata view change.
- Tensor Linalg and memref Linalg have different lowering options. Loop lowering
  expects buffer semantics.
- `outs` are not just outputs. They are destination operands and may be read as
  initial accumulator values.
- `linalg.generic` is powerful, but not every generic op can be recognized as a
  named op.
- Indexing maps are part of the computation. Changing a map can change the
  meaning as much as changing the scalar body.
- Iterator types matter. Marking a reduction dimension as parallel is a
  semantic bug.
- `convert-linalg-to-std` is for library-call lowering, not the normal
  structured loop expansion path.
- Named op layout suffixes are meaningful. `nchw_fchw` and `nhwc_hwcf` are
  different data layouts.
- Pack/unpack can imply padding behavior. Missing padding values can be
  undefined behavior when tile sizes do not divide dimensions evenly.
- The transform dialect operations that target Linalg are not themselves
  Linalg dialect ops.

## Source references

- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgBase.td)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgDoc.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgDoc.td)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgOps.td)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgNamedStructuredOps.yaml`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgNamedStructuredOps.yaml)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgRelayoutOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgRelayoutOps.td)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td)
- [`mlir/include/mlir/Dialect/Linalg/IR/LinalgEnums.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/IR/LinalgEnums.td)
- [`mlir/lib/Dialect/Linalg/IR/LinalgDialect.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/IR/LinalgDialect.cpp)
- [`mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp)
- [`mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp)

Transform source files:

- [`mlir/include/mlir/Dialect/Linalg/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/Passes.td)
- [`mlir/lib/Dialect/Linalg/Transforms/Loops.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/Loops.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/Generalization.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/Generalization.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/ElementwiseToLinalg.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/ElementwiseToLinalg.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/FoldIntoElementwise.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/FoldIntoElementwise.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/BlockPackMatmul.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/BlockPackMatmul.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/SimplifyDepthwiseConv.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/SimplifyDepthwiseConv.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/Tiling.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/Tiling.cpp)
- [`mlir/lib/Dialect/Linalg/Transforms/Fusion.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/Transforms/Fusion.cpp)

Conversion source files:

- [`mlir/include/mlir/Conversion/LinalgToStandard/LinalgToStandard.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/LinalgToStandard/LinalgToStandard.h)
- [`mlir/lib/Conversion/LinalgToStandard/LinalgToStandard.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/LinalgToStandard/LinalgToStandard.cpp)
- [`mlir/include/mlir/Conversion/TensorToLinalg/TensorToLinalg.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/TensorToLinalg/TensorToLinalg.h)
- [`mlir/lib/Conversion/TensorToLinalg/TensorToLinalg.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TensorToLinalg/TensorToLinalg.cpp)
- [`mlir/lib/Conversion/TensorToLinalg/TensorToLinalgPass.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TensorToLinalg/TensorToLinalgPass.cpp)
- [`mlir/include/mlir/Conversion/TosaToLinalg/TosaToLinalg.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/TosaToLinalg/TosaToLinalg.h)
- [`mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp)
- [`mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp)
- [`mlir/lib/Conversion/TosaToLinalg/TosaToLinalgPass.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TosaToLinalg/TosaToLinalgPass.cpp)

Transform dialect extension files:

- [`mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td)
- [`mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgMatchOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgMatchOps.td)
- [`mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp)
- [`mlir/lib/Dialect/Linalg/TransformOps/LinalgMatchOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Linalg/TransformOps/LinalgMatchOps.cpp)

Useful tests:

- [`mlir/test/Dialect/Linalg/roundtrip.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/roundtrip.mlir)
- [`mlir/test/Dialect/Linalg/named-ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/named-ops.mlir)
- [`mlir/test/Dialect/Linalg/generalize-named-ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/generalize-named-ops.mlir)
- [`mlir/test/Dialect/Linalg/roundtrip-morphism-linalg-category-ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/roundtrip-morphism-linalg-category-ops.mlir)
- [`mlir/test/Dialect/Linalg/loops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/loops.mlir)
- [`mlir/test/Dialect/Linalg/convert-elementwise-to-linalg.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/convert-elementwise-to-linalg.mlir)
- [`mlir/test/Dialect/Linalg/decompose-ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/decompose-ops.mlir)
- [`mlir/test/Dialect/Linalg/simplify-depthwise-conv.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/simplify-depthwise-conv.mlir)
- [`mlir/test/Dialect/Linalg/block-pack-matmul.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/block-pack-matmul.mlir)
- [`mlir/test/Dialect/Linalg/transform-ops.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Linalg/transform-ops.mlir)
- [`mlir/test/Conversion/TensorToLinalg/tensor-ops-to-linalg.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/TensorToLinalg/tensor-ops-to-linalg.mlir)
- [`mlir/test/Conversion/TosaToLinalg/tosa-to-linalg.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/TosaToLinalg/tosa-to-linalg.mlir)
- [`mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-named.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/TosaToLinalg/tosa-to-linalg-named.mlir)
