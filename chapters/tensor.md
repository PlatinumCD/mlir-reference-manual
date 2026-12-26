# `tensor` Dialect

A sensor produces 16 samples. A preprocessing step keeps every other
sample starting at position 2. A second step takes every other
element of **that** result, starting at its position 1. Do we have
to allocate two temporary arrays?

The `tensor` dialect lets us answer the easier question first:
which original elements are in the answer? It describes the values
a computation needs without committing to the memory traffic used
to obtain them. We can simplify the requests while their relationship
is still obvious.

## Compose two windows

The input in [slices.mlir](../examples/slices.mlir) has one dimension.
An extraction lists three groups in order: offsets, sizes and
strides. The size is a **count**, not the last valid index.

```mlir
func.func @every_other(%samples: tensor<16xf32>) -> tensor<3xf32> {
  %mid = tensor.extract_slice %samples[2][7][2]
      : tensor<16xf32> to tensor<7xf32>
  %part = tensor.extract_slice %mid[1][3][2]
      : tensor<7xf32> to tensor<3xf32>
  return %part : tensor<3xf32>
}
```

Replace the original elements with their positions on paper. The
first window has seven elements. Its position zero refers to input
position 2. Each step advances by two in the input.

| Position in `%mid` | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Original position | 2 | 4 | 6 | 8 | 10 | 12 | 14 |
| Selected by `%part` | | yes | | yes | | yes | |

The second stride is measured in positions of `%mid`. It advances
four positions in the original. The first selected sample is at
`2 + 1 × 2 = 4`, and the next two are at 8 and 12. Simply adding the
two offsets would have given 3. It would have counted the second
offset in the wrong coordinate system.

## Ask the compiler for the same calculation

```bash
mlir-opt examples/slices.mlir --fold-tensor-subset-ops
```

The two extractions become one.

```mlir
%part = tensor.extract_slice %samples[4][3][4]
    : tensor<16xf32> to tensor<3xf32>
```

You can reconstruct the rule for any output position `j`. First map
it into the middle window as `1 + 2j`. Substitute that into the
original map, `2 + 2(1 + 2j)`. Expanding the expression gives
`4 + 4j`. The result type still promises exactly three elements.
For higher-rank windows apply the calculation to each surviving
axis, taking special care with unit dimensions that a rank-reducing
slice may have removed.

This transformation has not changed the contents of `%samples`. If a
second user needed all seven intermediate values, the compiler
could simplify the path to `%part` without deleting the other user's
input. Count the uses before predicting that a producer will vanish.

## Inspect the first memory decision

```bash
mlir-opt examples/slices.mlir --fold-tensor-subset-ops \
  --one-shot-bufferize='bufferize-function-boundaries'
```

For this example the output uses a single `memref.subview` and
returns it. There is no allocation or element copy in the function.
The [memref chapter](memref.md) explains how a view can answer a
logical request for three elements that are not contiguous. A
consumer that requires a contiguous external buffer may still need
a copy at its own boundary.

That last distinction matters for compiler design. Keep tensor
semantics while composing slices, changing shapes or fusing producers.
Move to memory views when aliasing, strides, write permissions or
ownership are the questions you need to answer. A tensor does not
promise a physical copy, and a view does not promise an independent
snapshot.

## Core concepts

### Tensor Values are Immutable

At the tensor IR level, an operation that "updates" a tensor returns a new
value.

For example, `tensor.insert` returns a tensor value with one element replaced.
It does not mean the original SSA value was mutated. This makes tensor IR easier
to reason about and easier to transform.

Bufferization is where the compiler decides whether the new tensor value can be
implemented by reusing an existing buffer.

### Shape and Data are Related But Separate

A tensor type may contain static and dynamic dimensions:

```text
tensor<4x?xf32>
```

The `4` is statically known. The `?` is dynamic and must be carried by SSA
values or derived from another tensor. Operations such as `tensor.dim`,
`tensor.empty`, `tensor.generate`, `tensor.splat`, `tensor.pad`, and
`tensor.expand_shape` are often where dynamic sizes become explicit.

### Destination-Style Programming

Some tensor operations use a destination tensor to express the shape and
potential storage of the result. `tensor.insert_slice` is a simple example: it
takes a source slice and a destination tensor, then returns a new destination
value with that slice inserted.

This style is important because bufferization can often map destination-style
IR to efficient in-place writes.

### Offset, Size, and Stride Triples

Slice operations use the same mental model as a strided view:

- Offsets say where the slice starts.
- Sizes say how much to take or insert.
- Strides say how to step through each dimension.

`tensor.extract_slice`, `tensor.insert_slice`, and
`tensor.parallel_insert_slice` all use this idea.

### Regions That Yield Elements

`tensor.generate` and `tensor.pad` contain regions. The region computes an
element value and terminates with `tensor.yield`.

This lets tensor IR describe element-wise construction or padding without
choosing a loop nest or buffer layout yet.

## Operations

::: {.op-index dialect="tensor"}
:::

### Creation Operations

- `tensor.empty` creates a tensor value of a specified shape with unspecified
  contents. It is commonly used as a destination for destination-style ops.
- `tensor.from_elements` builds a statically shaped tensor from scalar element
  operands.
- `tensor.generate` creates a tensor by running a region for each element.
- `tensor.splat` broadcasts one scalar value to all elements of a tensor.

### Shape and Type Operations

- `tensor.dim` returns the size of one tensor dimension.
- `tensor.rank` returns the rank of a tensor.
- `tensor.cast` changes the amount of static shape information without changing
  element values.
- `tensor.bitcast` changes the element interpretation when element bitwidths
  are compatible.
- `tensor.reshape` reshapes using a runtime shape tensor.
- `tensor.expand_shape` expands rank using reassociation groups.
- `tensor.collapse_shape` collapses rank using reassociation groups.

### Element and Slice Operations

- `tensor.extract` reads one scalar element from a ranked tensor.
- `tensor.insert` returns a new tensor value with one scalar element inserted.
- `tensor.extract_slice` extracts a subtensor using offsets, sizes, and strides.
- `tensor.insert_slice` inserts a subtensor into a destination tensor and
  returns the updated tensor value.
- `tensor.parallel_insert_slice` is used inside a parent parallel combining op
  to describe one thread's slice update.
- `tensor.pad` pads a tensor with a region-computed padding value.
- `tensor.yield` yields a value from `tensor.generate` and `tensor.pad`.

### Combining and Indexed Access Operations

- `tensor.concat` concatenates tensors along a static dimension.
- `tensor.gather` extracts multiple elements or slices from source coordinates.
- `tensor.scatter` inserts multiple elements or slices at destination
  coordinates. It requires the `unique` marker because duplicate coordinates
  would make the result undefined.

These operations are still tensor-level. Lowering and bufferization decide how
to implement them with memory, loops, vector transfers, or target-specific
operations.

## Transformations

Native tensor passes:

- `fold-tensor-subset-ops`: folds tensor subset operations into producer or
  consumer operations. In this tree it handles patterns such as
  `tensor.extract_slice` into `vector.transfer_read` and
  `vector.transfer_write` into `tensor.insert_slice`.
- `scalarize-single-element-tensor-return`: rewrites private functions that
  return a one-element statically shaped ranked tensor so they return the
  element type directly, when all transitive users can be updated safely.

Tensor transform dialect pattern descriptors:

- `transform.apply_patterns.tensor.decompose_concat`: decomposes
  `tensor.concat` into `tensor.insert_slice` chains.
- `transform.apply_patterns.tensor.drop_redundant_insert_slice_rank_expansion`:
  drops redundant rank expansion/reduction patterns around insert and extract
  slices.
- `transform.apply_patterns.tensor.fold_tensor_empty`: folds
  `tensor.extract_slice` and reassociative reshapes into `tensor.empty`.
- `transform.apply_patterns.tensor.fold_tensor_subset_ops`: folds
  `tensor.empty` with `tensor.extract_slice`, `tensor.expand_shape`, and
  `tensor.collapse_shape`.
- `transform.apply_patterns.tensor.fold_tensor_subset_ops_into_vector_transfers`:
  folds tensor subset ops into vector transfer reads and writes.
- `transform.apply_patterns.tensor.merge_consecutive_insert_extract_slice`:
  merges consecutive extract/insert slice chains.
- `transform.apply_patterns.tensor.reassociative_reshape_folding`: folds
  `tensor.collapse_shape` and `tensor.expand_shape` with inverse rank-changing
  slice patterns.
- `transform.apply_patterns.tensor.bubble_up_extract_slice`: swaps
  `tensor.extract_slice` with producers so the producer can operate on a
  smaller slice.
- `transform.apply_patterns.tensor.rewrite_as_constant`: rewrites tensor ops
  such as `tensor.generate` to `arith.constant` when possible.
- `transform.tensor.make_loop_independent`: rewrites targeted `tensor.empty` or
  `tensor.pad` ops so selected dimensions no longer depend on enclosing
  `scf.for` induction variables, often enabling hoisting.
- `transform.type_conversion.tensor.cast_shape_dynamic_dims`: adds type
  converter materializations for shape-compatible `tensor.cast` operations.

## Conversions and lowering

Common paths into `tensor`:

- `tosa-to-tensor`: lowers supported TOSA operations to Tensor dialect
  operations.
- Many frontends and high-level dialect conversions directly create tensor
  values, `tensor.empty`, `tensor.extract_slice`, `tensor.insert_slice`,
  `tensor.pad`, and shape queries.

Common paths out of `tensor`:

- `convert-tensor-to-linalg`: converts some Tensor dialect operations to
  Linalg dialect operations.
- `convert-tensor-to-spirv`: converts supported Tensor dialect operations to
  SPIR-V, with options for emulating narrow scalar and unsupported floating
  types.
- Bufferization, especially one-shot bufferization, lowers tensor values and
  destination-style tensor operations toward `bufferization`, `memref`, and
  eventually lower-level target dialects.

Typical relationships:

```text
tensor.empty + destination-style operation
  -> bufferization.alloc_tensor or reusable buffer
  -> memref allocation/view/update

tensor.extract_slice / tensor.insert_slice
  -> bufferization decisions
  -> memref.subview plus loads/stores or vector transfers

tensor.generate / tensor.pad
  -> loops, linalg, or constants when foldable
  -> bufferized element writes

tensor.reshape / tensor.expand_shape / tensor.collapse_shape
  -> shape-only rewrites when possible
  -> memref reshape/view operations after bufferization
```

The implication is that `tensor` is usually not the final target. It is the
value-semantic layer that lets the compiler delay memory-layout decisions.

## More examples

### Shape Queries and Element Extraction

```mlir
func.func @shape_and_element(%input: tensor<?x4xf32>, %i: index) -> (index, index, f32) {
  %c0 = arith.constant 0 : index
  %dim0 = tensor.dim %input, %c0 : tensor<?x4xf32>
  %rank = tensor.rank %input : tensor<?x4xf32>
  %value = tensor.extract %input[%i, %c0] : tensor<?x4xf32>
  return %dim0, %rank, %value : index, index, f32
}
```

`tensor.dim` asks for a dynamic dimension, `tensor.rank` asks for rank, and
`tensor.extract` reads one element.

### Element Insertion

```mlir
func.func @insert_element(%input: tensor<?x4xf32>, %i: index, %value: f32) -> tensor<?x4xf32> {
  %c0 = arith.constant 0 : index
  %updated = tensor.insert %value into %input[%i, %c0] : tensor<?x4xf32>
  return %updated : tensor<?x4xf32>
}
```

The result is a new tensor value. The original `%input` is not mutated at the
tensor IR level.

### Slice Update

```mlir
func.func @slice_update(%src: tensor<8x16x4xf32>, %dest: tensor<16x32x8xf32>) -> tensor<16x32x8xf32> {
  %slice = tensor.extract_slice %src[0, 2, 0][4, 4, 4][1, 1, 1]
    : tensor<8x16x4xf32> to tensor<4x4x4xf32>
  %updated = tensor.insert_slice %slice into %dest[0, 0, 0][4, 4, 4][1, 1, 1]
    : tensor<4x4x4xf32> into tensor<16x32x8xf32>
  return %updated : tensor<16x32x8xf32>
}
```

The offsets, sizes, and strides describe the subset relationship.

### Generating a Tensor

```mlir
func.func @generate(%m: index) -> tensor<?x4xf32> {
  %result = tensor.generate %m {
  ^bb0(%i: index, %j: index):
    %zero = arith.constant 0.0 : f32
    tensor.yield %zero : f32
  } : tensor<?x4xf32>
  return %result : tensor<?x4xf32>
}
```

The region computes each element and yields it with `tensor.yield`.

### Padding

```mlir
func.func @pad(%input: tensor<2x3xf32>) -> tensor<4x5xf32> {
  %zero = arith.constant 0.0 : f32
  %padded = tensor.pad %input low[1, 1] high[1, 1] {
  ^bb0(%i: index, %j: index):
    tensor.yield %zero : f32
  } : tensor<2x3xf32> to tensor<4x5xf32>
  return %padded : tensor<4x5xf32>
}
```

The low and high lists say how much padding is added before and after each
dimension.

### Expanding Shape

```mlir
func.func @reshape(%input: tensor<?x?xf32>, %d0: index, %d1: index, %d2: index)
    -> tensor<5x?x?x?xf32> {
  %expanded = tensor.expand_shape %input [[0, 1], [2, 3]] output_shape [5, %d0, %d1, %d2]
    : tensor<?x?xf32> into tensor<5x?x?x?xf32>
  return %expanded : tensor<5x?x?x?xf32>
}
```

Reassociation groups explain how lower-rank dimensions correspond to
higher-rank dimensions.

### Constructing Small Tensors

```mlir
func.func @construct(%x: f32, %y: f32) -> (tensor<2xf32>, tensor<2xf32>) {
  %from = tensor.from_elements %x, %y : tensor<2xf32>
  %splat = tensor.splat %x : tensor<2xf32>
  return %from, %splat : tensor<2xf32>, tensor<2xf32>
}
```

`tensor.from_elements` builds from explicit elements. `tensor.splat` broadcasts
one value.

## Reverse the direction

Suppose a later operation replaces the three selected samples with
corrected values. To splice them back into the original, use the
same offset, size and stride on the destination.

```mlir
func.func @repair(%samples: tensor<16xf32>, %fix: tensor<3xf32>)
    -> tensor<16xf32> {
  %out = tensor.insert_slice %fix into %samples[4][3][4]
      : tensor<3xf32> into tensor<16xf32>
  return %out : tensor<16xf32>
}
```

The other thirteen positions must be preserved. Using `tensor.empty`
as the destination would leave those positions unspecified. If a
later user also reads the original sample at position 8, both the
old and corrected values must remain available. That is precisely
the [bufferization conflict](terminology/bufferization.md) that an
in-place implementation must check.

## Common mistakes

- The tensor type is builtin; the `tensor` dialect provides operations on it.
- Tensor values are immutable in the IR. Insertions return new values.
- `tensor.empty` has unspecified contents. It is a shape/destination carrier,
  not a zero-initialized tensor.
- `tensor.extract_slice` and `tensor.insert_slice` may rank-reduce or
  rank-expand unit dimensions. Check which size-one axes disappear before indexing the result.
- For `tensor.empty`, provide one dynamic size operand per `?`, in
  dimension order. Other operations may infer extents from their inputs.
- `tensor.pad` and `tensor.generate` require `tensor.yield` in their regions.
- `tensor.scatter` requires unique coordinates; incorrect uniqueness is
  undefined behavior.
- Many tensor rewrites are sensitive to bufferization. A rewrite that looks
  algebraically harmless may affect whether later bufferization can be in-place.
- Tensor IR is usually an intermediate layer. Expect it to lower into `linalg`,
  `bufferization`, `memref`, `vector`, `spirv`, or target dialects.

## Source references

- [`mlir/include/mlir/Dialect/Tensor/IR/TensorBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Tensor/IR/TensorBase.td)
- [`mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)
- [`mlir/include/mlir/Dialect/Tensor/TransformOps/TensorTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Tensor/TransformOps/TensorTransformOps.td)
- [`mlir/include/mlir/Dialect/Tensor/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Tensor/Transforms/Passes.td)
- [`mlir/lib/Dialect/Tensor/IR/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Tensor/IR)
- [`mlir/lib/Dialect/Tensor/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Tensor/Transforms)
- [`mlir/lib/Dialect/Tensor/TransformOps/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Tensor/TransformOps)
- [`mlir/lib/Conversion/TensorToLinalg/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TensorToLinalg)
- [`mlir/lib/Conversion/TensorToSPIRV/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/TensorToSPIRV)

Useful tests:

- [`mlir/test/Dialect/Tensor/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Tensor)
- [`mlir/test/Conversion/TensorToLinalg/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/TensorToLinalg)
- [`mlir/test/Conversion/TensorToSPIRV/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/TensorToSPIRV)
