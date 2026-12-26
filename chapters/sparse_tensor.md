# `sparse_tensor` Dialect

A matrix has twelve positions but only three stored numbers. Should
a sum visit twelve positions or three? What about adding one to
**every** position? The second operation changes even the places
that were never stored.

The `sparse_tensor` dialect describes how a logical tensor is stored
and how a compiler can iterate that storage. A sparse representation
can avoid a great deal of unnecessary work. It also means that a
compiler must understand what a missing entry contributes before
skipping it.

## Decode the storage yourself

Take this three-by-four matrix. For this example, all omitted
entries mean zero and we store only the three nonzero values.

```text
       col 0  col 1  col 2  col 3
row 0     0      5      0      7
row 1     0      0      0      0
row 2    -2      0      0      0
```

In **compressed sparse row** format (CSR) we keep a boundary for
every row. Within each row we keep just the stored column
coordinates and their values.

| Array | Contents | How to read it |
|---|---|---|
| Positions | `[0, 2, 2, 3]` | Row `r` owns entries from `pos[r]` up to, but not including, `pos[r+1]`. |
| Coordinates | `[1, 3, 0]` | Column of each stored entry. |
| Values | `[5, 7, -2]` | Number at that row and column. |

The repeated 2 in the positions array is important. Row 1 begins
and ends at position 2, so it has no entries. The final 3 lets us
use the same rule for the last row as every other row. If a
coordinate array also contained a stored zero, the number of
*stored* entries would differ from the mathematical nonzero count.

The encoding below says that we visit the row level densely and
store the column level in compressed form. The row and column are
logical **dimensions**. The dense and compressed stages are storage
**levels**. Swapping the order of the levels can make a column
traversal cheaper without transposing the mathematical matrix.

## Follow the bounds into a loop

Open [rows.mlir](../examples/rows.mlir). The function adds each
stored value to an accumulator. The coordinates are present in the
body signature but the calculation never uses them.

```mlir
#CSR = #sparse_tensor.encoding<{
  map = (row, col) -> (row : dense, col : compressed)
}>

func.func @stored_sum(%a: tensor<3x4xf64, #CSR>) -> f64 {
  %zero = arith.constant 0.0 : f64
  %total = sparse_tensor.foreach in %a init(%zero)
      : tensor<3x4xf64, #CSR>, f64 -> f64 do {
  ^bb0(%row: index, %col: index, %v: f64, %acc: f64):
    %next = arith.addf %acc, %v : f64
    sparse_tensor.yield %next : f64
  }
  return %total : f64
}
```

```bash
mlir-opt examples/rows.mlir --lower-sparse-foreach-to-scf --canonicalize
```

Find two loops in the result. The outer `scf.for` runs from 0 to
3. The two position loads inside it establish the inner loop's
bounds. For our input the inner ranges are `[0, 2)`, `[2, 2)` and
`[2, 3)`. Their trip counts are 2, 0 and 1. Follow the accumulator
from zero to 12 after the first row, still 12 after the empty row,
and finally 10.

Look for something *missing* in the lowered IR. It reads
`sparse_tensor.positions` and `sparse_tensor.values`, but no column
coordinates. We don't need a column to add the next stored number.
A matrix-vector product would need the column to select the
corresponding element of the vector. The same storage format can
produce different memory traffic for different computations.

## When is sparse work a good trade?

Count the storage for this toy input. With eight-byte values and
eight-byte positions and coordinates the raw arrays use
`3 × 8 + 4 × 8 + 3 × 8 = 80` bytes. The dense values alone take
96 bytes. That is a small saving before any descriptors, alignment
or spare capacity. Another two stored entries would already put
these sparse arrays above the dense size. Index width, row count
and distribution of entries matter alongside overall density.

A compiler also pays for indirect accesses, irregular trip counts,
possible sorting and conversion between layouts. Prefer an encoding
that the important consumers can reuse. A single small reduction
may not pay back a conversion from dense storage. Repeated products
with an already sparse matrix can be a very different case.

## Core concepts

### Sparse Encoding

The main attribute is `#sparse_tensor.encoding`. It is attached to a ranked tensor type:

```text
tensor<?x?xf64, #CSR>
```

The encoding describes how semantic tensor dimensions map to storage levels. A dimension is an axis in the mathematical tensor. A level is an axis in the physical sparse storage format.

For example, CSR can be described as dense rows and compressed columns:

```text
#CSR = #sparse_tensor.encoding<{
  map = (d0, d1) -> (d0 : dense, d1 : compressed)
}>
```

Important level formats include:

- `dense`: every coordinate along this level is stored.
- `batch`: every coordinate is stored, but the level is not linearized in the same way as `dense`.
- `compressed`: only stored coordinates appear, represented with position and coordinate arrays.
- `loose_compressed`: like compressed, but with extra room or non-contiguous intervals.
- `singleton`: one coordinate per parent position, commonly used in COO-like formats.
- `structured[n, m]`: stores structured n-out-of-m sparsity.

Important level properties include:

- `nonunique`: duplicate coordinates may appear.
- `nonordered`: coordinates may appear out of sorted order.
- `soa`: singleton coordinates are stored structure-of-arrays style instead of array-of-structures style.

Optional encoding fields include `posWidth`, `crdWidth`, `explicitVal`, and `implicitVal`. Position and coordinate widths let the storage use narrower integer types. Explicit and implicit values support patterns such as binary-valued sparse tensors.

### Positions, Coordinates, and Values

Sparse storage is usually represented with:

- Position arrays: ranges into a child level.
- Coordinate arrays: explicit level coordinates.
- Value arrays: stored element values.
- Metadata: level sizes, dimension sizes, slice information, and buffer sizes.

`sparse_tensor.positions`, `sparse_tensor.coordinates`, `sparse_tensor.coordinates_buffer`, and `sparse_tensor.values` expose these arrays after sparse lowering has made storage visible.

### Storage Specifiers

`!sparse_tensor.storage_specifier<#encoding>` is a structured metadata type for the chosen sparse layout. It carries information such as dimension sizes, level sizes, position buffer sizes, coordinate buffer sizes, and slice metadata.

The type is intentionally low level. Beginner-facing sparse code usually starts from tensor encodings, not storage specifiers.

### Sparse Iteration

The dialect has two iteration models:

- `sparse_tensor.foreach` iterates over stored elements of a sparse tensor and is easier to read.
- `sparse_tensor.extract_iteration_space`, `sparse_tensor.iterate`, `sparse_tensor.coiterate`, and `sparse_tensor.extract_value` represent sparse iteration spaces and iterators more explicitly.

The main sparsifier can emit either direct SCF-style loops or an intermediate iterator form depending on pass options.

### Sparse Set Operations in Linalg

Inside `linalg.generic`, operations such as `sparse_tensor.binary`, `sparse_tensor.unary`, `sparse_tensor.reduce`, and `sparse_tensor.select` express behavior that depends on whether sparse operands are present or absent at a coordinate. These operations are not general-purpose arithmetic ops. They describe sparse set semantics for the sparsifier.

## Operations

::: {.op-index dialect="sparse_tensor"}
:::

The dialect operation surface falls into several groups.

### Tensor Construction, Conversion, and I/O

- `sparse_tensor.new` creates a sparse tensor from an external source, usually an opaque pointer or reader-like object.
- `sparse_tensor.assemble` builds a sparse tensor from explicit level arrays and a values tensor.
- `sparse_tensor.disassemble` copies a sparse tensor's level arrays and values into caller-provided output tensors.
- `sparse_tensor.convert` converts between dense and sparse tensors or between sparse tensors with different encodings.
- `sparse_tensor.reinterpret_map` reinterprets a sparse tensor using a different dimension/level map when the physical storage can be viewed through another encoding.
- `sparse_tensor.concatenate` concatenates ranked tensors along one dimension, preserving or producing a sparse result when appropriate.
- `sparse_tensor.load` finalizes pending insertions and returns the loaded tensor value. With `hasInserts`, it tells the compiler that insertions occurred before the load.
- `sparse_tensor.out` writes a sparse tensor to an external destination.
- `sparse_tensor.print` prints a sparse tensor, mainly for debugging or test-style usage.
- `sparse_tensor.has_runtime_library` returns whether the sparse runtime library is enabled in the current lowering configuration.

### Storage Access

- `sparse_tensor.positions` extracts the positions array for a level.
- `sparse_tensor.coordinates` extracts the coordinates array for a level.
- `sparse_tensor.coordinates_buffer` extracts a linear coordinates buffer, useful for COO-style layouts.
- `sparse_tensor.values` extracts the stored values array.
- `sparse_tensor.number_of_entries` returns the number of explicitly stored entries.
- `sparse_tensor.slice.offset` reads the offset for a sparse tensor slice dimension.
- `sparse_tensor.slice.stride` reads the stride for a sparse tensor slice dimension.
- `sparse_tensor.storage_specifier.init` creates a storage specifier, optionally from another compatible specifier.
- `sparse_tensor.storage_specifier.get` reads metadata from a storage specifier, such as `lvl_sz`, `dim_offset`, `dim_stride`, or buffer sizes.
- `sparse_tensor.storage_specifier.set` returns an updated storage specifier with one metadata field changed.
- `sparse_tensor.lvl` returns the size of a storage level, which can differ from a semantic dimension size when the map remaps dimensions to levels.
- `sparse_tensor.crd_translate` translates coordinates between dimension space and level space for an encoding.

### Workspace and Buffer Helpers

- `sparse_tensor.expand` creates a temporary one-dimensional workspace for sparse output assembly.
- `sparse_tensor.compress` compresses a workspace back into a sparse tensor level.
- `sparse_tensor.push_back` appends one or more values into a one-dimensional memref-like buffer, growing it if needed unless marked `inbounds`.
- `sparse_tensor.sort` sorts coordinate arrays, optionally sorting other arrays jointly.
- `sparse_tensor.reorder_coo` reorders an unordered COO tensor into the ordering required by another COO-like encoding.

These operations are normally introduced by sparse lowering or sparse conversion passes. They are implementation tools, not the preferred source-level interface.

### Sparse Semantics Inside Linalg

- `sparse_tensor.binary` describes a binary sparse set operation with separate overlap, left-only, and right-only regions.
- `sparse_tensor.unary` describes present and absent behavior for a unary sparse operation.
- `sparse_tensor.reduce` defines a custom reduction over sparse values.
- `sparse_tensor.select` keeps or drops a sparse value based on a predicate.
- `sparse_tensor.yield` terminates the regions of sparse set operations, sparse foreach, sparse iterate, and sparse coiterate.

These operations are important because sparse elementwise behavior is not always the same as dense elementwise behavior. For example, "missing" may mean "use zero", "skip this coordinate", or "copy the present side unchanged", depending on the operation.

### Element and Iterator Traversal

- `sparse_tensor.foreach` iterates over stored elements of a tensor, passing coordinates, values, and optional loop-carried state.
- `sparse_tensor.extract_iteration_space` extracts an abstract sparse iteration space for a range of levels.
- `sparse_tensor.iterate` iterates over one sparse iteration space.
- `sparse_tensor.coiterate` co-iterates multiple sparse iteration spaces and has cases for which spaces are present.
- `sparse_tensor.extract_value` reads the tensor value at a sparse iterator.

These operations make sparse traversal explicit. They are useful for sparse lowering, experiments with sparse iterators, and compiler tests.

## Transformations

The main transformations are registered as sparse tensor passes.

- `sparse-assembler`: adds `sparse_tensor.assemble` and `sparse_tensor.disassemble` around public entry points so external code can pass sparse tensors as arrays instead of relying on an unstable internal ABI. The `direct-out` option can return output buffers directly.
- `sparse-reinterpret-map`: rewrites sparse tensor mappings so later sparsification can work in level-coordinate space. It can run on all applicable ops, only `linalg.generic`, or everything except generic ops, and it has loop-ordering strategies such as `default`, `dense-outer`, and `sparse-outer`.
- `pre-sparsification-rewrite`: applies cleanup and canonical sparse rewrites before the main sparsifier.
- `sparsification`: the central pass. It converts `linalg` operations over sparse tensor types into explicit sparse loops and storage logic. Options control parallelization, whether to emit functional SCF-like loops or sparse iterator IR, and whether runtime library support is enabled.
- `stage-sparse-ops`: decomposes complex sparse operations into simpler stages, such as converting CSR to CSC through COO plus sorting.
- `lower-sparse-ops-to-foreach`: lowers higher-level sparse operations to `sparse_tensor.foreach`.
- `lower-sparse-foreach-to-scf`: lowers `sparse_tensor.foreach` to `scf`.
- `sparse-tensor-conversion`: converts sparse tensor primitives to runtime-library calls and represents sparse tensors as opaque pointers.
- `sparse-tensor-codegen`: lowers sparse tensors to compiler-visible buffers and metadata instead of opaque runtime objects.
- `sparse-buffer-rewrite`: rewrites sparse primitives on buffers into concrete MLIR code, including implementations for operations such as sorting.
- `sparse-vectorization`: vectorizes loops produced after sparsification, using the `vector` dialect. Options include `vl`, `enable-vla-vectorization`, and `enable-simd-index32`.
- `sparse-gpu-codegen`: enables GPU-oriented sparse code generation or library-call generation. If the thread count is zero, it can choose direct library calls such as cuSPARSE-like paths.
- `sparse-storage-specifier-to-llvm`: lowers sparse storage specifier operations and types to LLVM dialect structures.
- `sparsification-and-bufferization`: a mini-pipeline that combines sparse reinterpretation, sparsification, staged sparse operations, sparse operation lowering, vectorization, runtime conversion or direct codegen, and buffer rewrites.
- `sparse-space-collapse`: experimental pass that collapses consecutive sparse iteration spaces extracted from the same tensor.
- `lower-sparse-iteration-to-scf`: lowers `sparse_tensor.iterate` and `sparse_tensor.coiterate` to `scf`.

The Transform dialect also has a sparse matcher, `transform.sparse_tensor.match.sparse_inout`, which matches payload operations that have sparse inputs or outputs.

## Conversions and lowering

The most common lowering path is:

1. Start with tensor or `linalg` IR whose tensor types carry sparse encodings.
2. Run sparse reinterpretation and pre-sparsification rewrites when needed.
3. Run `sparsification` to turn sparse tensor algebra into explicit sparse iteration.
4. Lower high-level sparse ops to `sparse_tensor.foreach` or sparse iterator IR if the selected strategy uses them.
5. Lower sparse iteration to `scf`.
6. Choose either runtime-library conversion or direct codegen.
7. Continue through bufferization, memref, vector, LLVM, GPU, or target-specific lowering.

There are two important implementation choices:

- Runtime-library path: `sparse-tensor-conversion` turns sparse tensors into opaque pointers and calls helper functions for storage operations. This is simpler and often useful for interoperability.
- Direct-codegen path: `sparse-tensor-codegen` and `sparse-buffer-rewrite` expose the buffers and metadata in MLIR. This can enable more optimization because the compiler sees the storage operations.

The dialect also supports ABI and data movement paths:

- External array input can use `sparse-assembler` or direct `sparse_tensor.assemble`.
- External array output can use `sparse_tensor.disassemble`.
- Data import/export can use `sparse_tensor.new`, `sparse_tensor.out`, and runtime-library support.
- Format conversion uses `sparse_tensor.convert`, `stage-sparse-ops`, sorting, COO reordering, and storage-level lowering.

## More examples

This function converts a dense value to CSR and returns views of
its row boundaries and values. Keep the sparse storage alive while
those views are used. A positions array gives entry ranges, not
column numbers.

```mlir
#CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>

func.func @convert_and_access(%dense: tensor<4x4xf32>) -> (tensor<4x4xf32, #CSR>, memref<?xindex>, memref<?xf32>) {
  %s = sparse_tensor.convert %dense : tensor<4x4xf32> to tensor<4x4xf32, #CSR>
  %pos = sparse_tensor.positions %s level = 1 : tensor<4x4xf32, #CSR> to memref<?xindex>
  %vals = sparse_tensor.values %s : tensor<4x4xf32, #CSR> to memref<?xf32>
  return %s, %pos, %vals : tensor<4x4xf32, #CSR>, memref<?xindex>, memref<?xf32>
}
```

This example assembles a sparse vector from external arrays.

```mlir
#SV = #sparse_tensor.encoding<{map = (d0) -> (d0 : compressed), posWidth=32, crdWidth=32}>

func.func @assemble_vector(%pos: tensor<2xi32>, %crd: tensor<3x1xi32>, %values: tensor<3xf64>) -> tensor<10xf64, #SV> {
  %s = sparse_tensor.assemble (%pos, %crd), %values : (tensor<2xi32>, tensor<3x1xi32>), tensor<3xf64> to tensor<10xf64, #SV>
  return %s : tensor<10xf64, #SV>
}
```

This example uses `sparse_tensor.foreach` to visit only stored values and sum them.

```mlir
#DCSR = #sparse_tensor.encoding<{map = (d0, d1) -> (d0 : compressed, d1 : compressed)}>

func.func @sum_stored(%arg0: tensor<2x4xf64, #DCSR>, %init: f64) -> f64 {
  %ret = sparse_tensor.foreach in %arg0 init(%init) : tensor<2x4xf64, #DCSR>, f64 -> f64 do {
    ^bb0(%i: index, %j: index, %v: f64, %acc: f64):
      %next = arith.addf %acc, %v : f64
      sparse_tensor.yield %next : f64
  }
  return %ret : f64
}
```

This example shows the lower-level sparse iterator model.

```mlir
#COO = #sparse_tensor.encoding<{ map = (i, j) -> (i : compressed(nonunique), j : singleton(soa)) }>

func.func @iterate_rows(%sp : tensor<4x8xf32, #COO>, %init : index) -> index {
  %space = sparse_tensor.extract_iteration_space %sp lvls = 0 : tensor<4x8xf32, #COO> -> !sparse_tensor.iter_space<#COO, lvls = 0>
  %ret = sparse_tensor.iterate %it in %space at (%row) iter_args(%acc = %init) : !sparse_tensor.iter_space<#COO, lvls = 0 to 1> -> index {
    sparse_tensor.yield %acc : index
  }
  return %ret : index
}
```

## Choose the right iteration domain

For two matrices with implicit zeros, ordinary integer addition may
need the **union** of their stored coordinates. A position present
on only one side still contributes. Ordinary integer multiplication
can often use the **intersection**, because multiplying by a missing
zero gives zero. With floating-point values, check the treatment of
infinities, NaNs and signed zero before importing that argument.

Finally revisit adding one everywhere. For this matrix the nine
omitted positions would all become one. Visiting just the three
stored coordinates would silently leave nine wrong answers. A
lowering must represent the changed default or visit the missing
positions too. This is the semantic question behind the
[sparsifier's](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SparseTensor/sparse_foreach.mlir)
choice of loops.

## Common mistakes

- Sparse tensor encodings describe storage, not just optimization hints. Changing an encoding can change lowering behavior and ABI.
- Dimension order and level order are different concepts. A tensor can have dimensions `(i, j)` but store levels in another order or split them into more levels.
- `compressed`, `singleton`, `nonunique`, and `nonordered` have concrete implications for whether loops can assume sorted unique coordinates.
- `sparse_tensor.binary`, `sparse_tensor.unary`, `sparse_tensor.reduce`, and `sparse_tensor.select` are sparse semantic operations for `linalg.generic`; they are not replacements for normal arithmetic operations.
- Runtime-library lowering places storage management behind calls. It needs the corresponding runtime at link time.
- Direct sparse codegen exposes more IR but can make the pipeline more complex.
- `sparse_tensor.positions`, `sparse_tensor.coordinates`, and `sparse_tensor.values` expose implementation storage arrays. Use them only when you are intentionally working below the tensor abstraction.
- `sparse_tensor.assemble` trusts the provided arrays. The compiler does not prove that external sparse data is sorted, unique, or structurally valid.
- Slices carry offset, size, and stride metadata. Slice encodings can affect both iteration and storage specifier handling.
- Some sparse iterator passes are marked experimental or not yet stabilized in the source. Treat `sparse_tensor.iterate`, `sparse_tensor.coiterate`, and `sparse-space-collapse` as lower-level compiler-building tools.

## Source references

- [`mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorBase.td)
- [`mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorAttrDefs.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorAttrDefs.td)
- [`mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorTypes.td)
- [`mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorOps.td)
- [`mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/IR/SparseTensorInterfaces.td)
- [`mlir/include/mlir/Dialect/SparseTensor/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/Transforms/Passes.td)
- [`mlir/include/mlir/Dialect/SparseTensor/Pipelines/Passes.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/Pipelines/Passes.h)
- [`mlir/include/mlir/Dialect/SparseTensor/TransformOps/SparseTensorTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/SparseTensor/TransformOps/SparseTensorTransformOps.td)
- [`mlir/lib/Dialect/SparseTensor/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SparseTensor/Transforms)
- [`mlir/lib/Dialect/SparseTensor/Pipelines/SparseTensorPipelines.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/SparseTensor/Pipelines/SparseTensorPipelines.cpp)
- [`mlir/test/Dialect/SparseTensor/roundtrip.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SparseTensor/roundtrip.mlir)
- [`mlir/test/Dialect/SparseTensor/sparse_iteration_to_scf.mlir`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SparseTensor/sparse_iteration_to_scf.mlir)

Useful entry points:

- Start with `SparseTensorBase.td` for the dialect purpose and conceptual background.
- Read `SparseTensorAttrDefs.td` for encoding syntax and dimension-to-level mapping.
- Read `SparseTensorOps.td` for operation semantics.
- Read `Passes.td` and `SparseTensorPipelines.cpp` for the expected lowering pipelines.
- Read the tests under [`mlir/test/Dialect/SparseTensor/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/SparseTensor) for runnable examples of encodings, conversion, foreach, iterator lowering, and storage access.
