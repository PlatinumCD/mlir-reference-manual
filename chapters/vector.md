# `vector` Dialect

A loop processes four scores at a time. The input has ten scores.
The first two groups fit. The last group starts at position 8
and has just two real scores. Should we switch to a scalar loop,
mask the remaining lanes, or fill them with something that will
not affect the answer?

The `vector` dialect gives us a way to describe **which values the
lanes should hold** before committing to instructions for loading
and combining them. The hard part of vectorizing this example is
not adding four numbers. It is deciding what two of those numbers
mean when the input ends.

## Draw the last transfer

Open [tail.mlir](../examples/tail.mlir). Its entry point writes
6 and 11 into positions 8 and 9. This helper is responsible only
for the last group.

```mlir
func.func @tail_sum(%data: memref<10xi32>) -> i32 {
  %start = arith.constant 8 : index
  %pad = arith.constant 0 : i32
  %tail = vector.transfer_read %data[%start], %pad
      : memref<10xi32>, vector<4xi32>
  %sum = vector.reduction <add>, %tail : vector<4xi32> into i32
  return %sum : i32
}
```

The transfer requests four `i32` elements from a rank-one buffer.
The buffer has positions 0 through 9. Padding applies to the part
of the vector transfer that extends past the end.

| Lane | Requested position | Source | Value |
|---|---|---|---|
| 0 | 8 | Buffer | 6 |
| 1 | 9 | Buffer | 11 |
| 2 | 10 | Padding | 0 |
| 3 | 11 | Padding | 0 |

The result is the SSA vector `[6, 11, 0, 0]`. The reduction takes
that vector to the scalar 17. The last two lanes are defined, but
no memory outside the ten-element buffer supplies their values.
An unconditional four-lane load at the same position would lack
this padding behavior. Adding `in_bounds = [true]` to the transfer
would make a false promise about the last two lanes.

## Check what survives the boundary

```bash
mlir-opt examples/tail.mlir \
  --convert-vector-to-scf='full-unroll target-rank=0' --canonicalize
```

In `@tail_sum` look for a zero-filled vector and insertions at
positions 0 and 1. Only the transfers from positions 8 and 9
remain in this build. The fixed buffer shape and constant starting
position let the compiler decide which lanes exist. With an unknown
length, the same work may require runtime conditions or masks.

This command deliberately requests a low target rank so the
experiment exposes the lane decisions. It is not a recommendation
to fully unroll every transfer in a production kernel. A target
with masked loads can have a much better strategy.

## Execute it and change one lane policy

```bash
mlir-opt examples/tail.mlir \
  --convert-vector-to-scf='full-unroll target-rank=0' --canonicalize \
  --convert-vector-to-llvm --convert-to-llvm --reconcile-unrealized-casts |
  mlir-runner -e main -entry-point-result=i32
```

The result is 17. Change the padding constant from 0 to 1. The
compiled program now returns 19. Both padded lanes participated in
the reduction. The explicit vector conversion is important here:
the generic LLVM conversion alone leaves transfer operations in
this pipeline on the reference build.

The correct padding comes from the **consumer**. Zero is neutral
for addition. One is neutral for multiplication. If the reduction
takes the signed maximum of negative temperatures, padding with
zero can make an invented lane win. Use a suitable minimum value
or a reduction that properly excludes inactive lanes. For floating
point, check the specific NaN and signed-zero rules too.

## When does the vector become a register?

`vector<4xi32>` gives the compiler four integer lanes. A target may
place them in one register, split the operation, or turn parts of
it into scalar instructions. A multidimensional `vector.contract`
can retain the structure of a [matrix product](linalg.md) long
enough for a target-specific lowering to recognize it.

Prefer vector operations when lane relationships, masks, permutations
and reductions are the information the next pass needs. Keep a
tensor computation structured if you are still deciding **which**
dimensions to vectorize. Move into target-specific operations when
the selected hardware shape and constraints are known.

## Core concepts

### Vector Types

MLIR vector types describe shaped SSA values:

```mlir
vector<4xf32>
vector<4x8xf32>
vector<[4]xf32>
vector<2x[4]xf32>
```

The first two are fixed-size vectors. The forms with brackets contain scalable
dimensions. A scalable dimension has a minimum size known in IR, multiplied by a
runtime scale factor known to the target.

The `vector` dialect can represent more than one dimension. That is important
because MLIR often vectorizes structured operations such as matrix multiplication
before flattening them to the one-dimensional vectors expected by many targets.

### Values, Not Memory

Most `vector` operations manipulate SSA vector values. For example,
`vector.broadcast`, `vector.shuffle`, `vector.transpose`, and
`vector.reduction` do not access memory.

Memory access is explicit:

- `vector.load` and `vector.store` are simple contiguous vector accesses.
- `vector.transfer_read` and `vector.transfer_write` are higher-level transfers
  that can describe permutation maps, padding, tensor operands, and partial
  boundary behavior.
- `vector.gather` and `vector.scatter` use index vectors.
- `vector.maskedload`, `vector.maskedstore`, `vector.expandload`, and
  `vector.compressstore` model masked memory forms.

### Transfers

`vector.transfer_read` and `vector.transfer_write` are some of the most
important operations in this dialect.

They describe moving a shaped vector between an SSA value and a slice of a
memref or ranked tensor. They can represent out-of-bounds behavior through
padding or masks, and they preserve layout information long enough for later
passes to choose a lowering strategy.

For beginners, think of a transfer as:

```text
read or write a rectangular vector tile
starting at these indices
with this boundary behavior
```

### Masks

Vector masks are vectors of `i1`.

The dialect has two styles:

- Mask values built by `vector.create_mask` and `vector.constant_mask`.
- Region-based masking through `vector.mask`.

`vector.mask` wraps one maskable operation in a region. The mask controls which
lanes are active. A passthrough value may provide results for inactive lanes
when the masked operation supports it.

### Contractions and Reductions

The dialect distinguishes several levels of reduction-like work:

- `vector.reduction` reduces a one-dimensional vector to a scalar.
- `vector.multi_reduction` reduces selected dimensions of a multi-dimensional
  vector.
- `vector.contract` represents generalized multiply-and-accumulate behavior
  with explicit indexing maps and iterator types.
- `vector.outerproduct` is a simpler vector outer-product operation.
- `vector.scan` computes prefix-style results along one dimension.

This distinction lets a pipeline preserve high-level structure and then choose a
lowering form late.

## Operations

::: {.op-index dialect="vector"}
:::

The 39 operations below cover vector values, transfers, reductions and
ways to express parallel arithmetic.

### Shape, Construction, and Casting

`vector.broadcast`
: Broadcasts a scalar or lower-rank vector to a larger vector shape.

`vector.bitcast`
: Reinterprets vector element type and minor vector size while preserving the
  total bitwidth constraints required by the op.

`vector.shape_cast`
: Changes vector shape without changing the number of elements, element type, or
  scalable dimensions.

`vector.from_elements`
: Builds a vector from scalar elements in row-major order.

`vector.to_elements`
: Decomposes a vector into scalar results in row-major order.

`vector.vscale`
: Produces the runtime vector scale used for scalable vector lengths.

`vector.step`
: Produces a one-dimensional index vector containing `0, 1, ..., N - 1`.

`vector.scalable.extract`
: Extracts a fixed or scalable subvector from a rank-1 scalable vector.

`vector.scalable.insert`
: Inserts a fixed or scalable subvector into a rank-1 scalable vector.

### Element Movement Within Vectors

`vector.extract`
: Extracts a scalar or subvector from a vector at static and/or dynamic
  positions.

`vector.insert`
: Inserts a scalar or subvector into a vector at static and/or dynamic
  positions.

`vector.extract_strided_slice`
: Extracts a strided subvector using static offsets, sizes, and strides.

`vector.insert_strided_slice`
: Inserts a strided subvector into a larger vector.

`vector.shuffle`
: Forms a one-dimensional vector by selecting elements from one or two input
  vectors according to a mask.

`vector.transpose`
: Permutes the dimensions of an n-D vector.

`vector.interleave`
: Interleaves elements from the trailing dimension of two vectors.

`vector.deinterleave`
: Splits even and odd elements from the trailing dimension into two result
  vectors.

### Vector Computation

`vector.fma`
: Computes fused vector multiply-add: `lhs * rhs + acc`.

`vector.reduction`
: Horizontally reduces a one-dimensional vector to a scalar, with an optional
  accumulator.

`vector.multi_reduction`
: Reduces selected dimensions of an n-D vector to a lower-rank vector or scalar.

`vector.contract`
: Represents generalized contraction, commonly used for matrix-like multiply
  and accumulate.

`vector.outerproduct`
: Builds a two-dimensional outer product from two one-dimensional vectors, with
  optional fused accumulation.

`vector.scan`
: Computes inclusive or exclusive scan results along one dimension.

### Masks

`vector.create_mask`
: Builds a runtime mask from dynamic dimension sizes.

`vector.constant_mask`
: Builds a compile-time rectangular mask from static dimension sizes.

`vector.mask`
: Applies an `i1` vector mask to one maskable operation inside a region.

`vector.yield`
: Terminates regions owned by Vector dialect operations, especially
  `vector.mask`.

### Memory and Tensor Access

`vector.load`
: Reads an n-D slice of a memref into an n-D vector.

`vector.store`
: Writes an n-D vector to an n-D slice of a memref.

`vector.transfer_read`
: Reads a vector tile from a memref or ranked tensor, with padding, maps, masks,
  and boundary semantics.

`vector.transfer_write`
: Writes a vector tile to a memref or ranked tensor, with maps, masks, and
  boundary semantics.

`vector.maskedload`
: Loads vector elements from memory according to a mask, using a passthrough
  value for inactive lanes.

`vector.maskedstore`
: Stores vector elements to memory according to a mask.

`vector.expandload`
: Loads selected memory elements and expands them into vector lanes according to
  a mask.

`vector.compressstore`
: Compresses active vector lanes and stores them contiguously according to a
  mask.

`vector.gather`
: Loads vector lanes from indexed memory or tensor locations according to an
  index vector and mask.

`vector.scatter`
: Stores vector lanes to indexed memory or tensor locations according to an
  index vector and mask.

`vector.type_cast`
: Reinterprets a scalar-element memref as a memref whose element is a vector,
  copying the memref shape into the vector layout.

`vector.print`
: Prints vector values or punctuation for testing and debugging.

## Transformations

The Vector dialect is transformation-heavy. Many operations are deliberately
high-level and are expected to be rewritten before final lowering.

### Native Vector Passes

`lower-vector-mask`
: Lowers `vector.mask` operations, especially masks around side-effecting vector
  operations.

`lower-vector-multi-reduction`
: Lowers `vector.multi_reduction`. It supports `inner-parallel` and
  `inner-reduction` strategies.

`lower-vector-to-from-elements-to-shuffle-tree`
: Lowers `vector.to_elements` and `vector.from_elements` to a tree of
  `vector.shuffle` operations.

### Important Rewrite Pattern Families

The Vector transform library exposes many pattern-population entry points. In a
normal compiler pipeline these appear either through C++ pass construction or
through transform dialect operations.

Important families include:

- Bitcast lowering: `vector.bitcast` to finer vector primitives.
- Broadcast lowering: `vector.broadcast` to inserts, shuffles, or simpler forms.
- Contraction lowering: `vector.contract` to dot products, outer products,
  matrix intrinsics, or elementwise arithmetic.
- Outer-product lowering: `vector.outerproduct` to simpler vector primitives.
- Multi-reduction reorder, flattening, and unrolling.
- Mask materialization: `vector.create_mask` and `vector.constant_mask` to
  arithmetic or comparison operations.
- Masked transfer lowering: masked `vector.transfer_read`,
  `vector.transfer_write`, and `vector.gather` forms.
- Gather lowering: `vector.gather` to conditional loads or lower-level forms.
- Transfer permutation lowering: arbitrary transfer maps to minor-identity
  transfers plus `vector.transpose`.
- Transfer splitting: full-tile and partial-tile paths.
- Transfer-to-SCF: large or high-rank transfers to loops around lower-rank
  transfers.
- Shape-cast and unit-dimension cleanup.
- Transpose lowering: elementwise, LLVM intrinsic, one-dimensional shuffle, or
  16x16 shuffle strategies.
- Interleave/deinterleave lowering or rewriting to `vector.shuffle`.
- Narrow type emulation for targets that need wider legal element types.
- Sink patterns that move vector ops across elementwise or memory operations.
- Linearization and flattening of vector transfers.
- Vector unrolling through `vector.to_elements` and `vector.from_elements`.

### Transform Dialect Hooks

The Vector dialect also registers transform-dialect pattern descriptors. These
do not run by themselves; they are handles that a transform script can use to
populate rewrite or conversion patterns.

Conversion pattern hook:

- `apply_conversion_patterns.vector.vector_to_llvm`
- `apply_conversion_patterns.vector.linearize`
- `apply_conversion_patterns.vector.linearize_type_converter`

Rewrite pattern hooks:

- `apply_patterns.vector.cast_away_vector_leading_one_dim`
- `apply_patterns.vector.rank_reducing_subview_patterns`
- `apply_patterns.vector.drop_unit_dims_with_shape_cast`
- `apply_patterns.vector.drop_inner_most_unit_dims_from_xfer_ops`
- `apply_patterns.vector.transfer_permutation_patterns`
- `apply_patterns.vector.lower_bitcast`
- `apply_patterns.vector.lower_broadcast`
- `apply_patterns.vector.lower_contraction`
- `apply_patterns.vector.lower_create_mask`
- `apply_patterns.vector.remove_masks_from_compute_ops`
- `apply_patterns.vector.lower_step`
- `apply_patterns.vector.lower_transpose_to_interleave`
- `apply_patterns.vector.unroll_contract`
- `apply_patterns.vector.lower_masked_transfers`
- `apply_patterns.vector.materialize_masks`
- `apply_patterns.vector.reorder_multi_reduction_dims`
- `apply_patterns.vector.multi_reduction_flattening`
- `apply_patterns.vector.multi_reduction_unrolling`
- `apply_patterns.vector.lower_outerproduct`
- `apply_patterns.vector.lower_gather`
- `apply_patterns.vector.unroll_from_elements`
- `apply_patterns.vector.unroll_to_elements`
- `apply_patterns.vector.lower_scan`
- `apply_patterns.vector.lower_shape_cast`
- `apply_patterns.vector.lower_transfer`
- `apply_patterns.vector.lower_transpose`
- `apply_patterns.vector.lower_interleave`
- `apply_patterns.vector.interleave_and_deinterleave_to_shuffle`
- `apply_patterns.vector.rewrite_narrow_types`
- `apply_patterns.vector.split_transfer_full_partial`
- `apply_patterns.vector.transfer_to_scf`
- `apply_patterns.vector.fold_arith_extension`
- `apply_patterns.vector.elementwise_to_vector`
- `apply_patterns.vector.reduction_to_contract`
- `apply_patterns.vector.sink_ops`
- `apply_patterns.vector.sink_mem_ops`
- `apply_patterns.vector.flatten_vector_transfer_ops`

The beginner takeaway is that Vector lowering is intentionally staged. A pass
pipeline often applies several small vector rewrites before asking a target
conversion pass to finish the job.

## Conversions and lowering

### To SCF

`convert-vector-to-scf` lowers a subset of vector operations, especially vector
transfers, into `scf` loops and smaller vector operations.

Important options:

- `full-unroll`
- `target-rank`
- `lower-tensors`
- `lower-scalable`

Use this when high-rank or partially out-of-bounds transfers need to become
explicit control flow before lower-level code generation.

### To LLVM

`convert-vector-to-llvm` lowers supported Vector dialect operations to the LLVM
dialect.

It directly contains conversion patterns for operations such as:

- `vector.reduction`
- `vector.create_mask`
- `vector.load`
- `vector.store`
- `vector.maskedload`
- `vector.maskedstore`
- `vector.gather`
- `vector.scatter`
- `vector.bitcast`
- `vector.shuffle`
- `vector.extract`
- `vector.insert`
- `vector.fma`
- `vector.print`
- `vector.type_cast`
- `vector.vscale`
- `vector.expandload`
- `vector.compressstore`
- `vector.broadcast`
- `vector.scalable.insert`
- `vector.scalable.extract`
- `vector.mask`
- `vector.interleave`
- `vector.deinterleave`
- `vector.from_elements`
- `vector.to_elements`
- `vector.step`

Important options:

- `reassociate-fp-reductions`
- `force-32bit-vector-indices`
- `use-vector-alignment`
- `enable-gep-inbounds-nuw`
- `enable-arm-neon`
- `enable-arm-sve`
- `enable-arm-i8mm`
- `enable-arm-bf16`
- `enable-x86`
- `vector-contract-lowering`
- `vector-transpose-lowering`

`convert-to-llvm` can also use the Vector dialect's conversion interface when
the dialect is loaded with the generic conversion driver.

### To GPU and NVGPU

`convert-vector-to-gpu` lowers selected vector operations toward GPU dialect
matrix forms. With `use-nvgpu`, it can choose NVGPU operations instead of only
generic GPU operations.

This path is mainly about recognizing vector contractions, transfer reads,
transfer writes, broadcasts, transposes, and slices that fit GPU MMA-style
execution.

### To Arm SME

`convert-vector-to-arm-sme` lowers supported Vector operations to Arm SME and
Arm SVE dialect operations.

The implementation includes patterns for operations such as transfer reads,
transfer writes, loads, stores, broadcasts, transposes, outer products,
extracts, inserts, masks, and scalable-vector-related forms when they match the
Arm SME model.

### To SPIR-V

`convert-vector-to-spirv` converts supported Vector operations to the SPIR-V
dialect. SPIR-V has stricter type and capability rules than generic MLIR
vectors, so pipelines usually simplify vector IR before this pass.

The Vector-to-SPIR-V library also provides patterns for vector reductions that
can map to SPIR-V dot-product forms.

### To XeGPU

`convert-vector-to-xegpu` lowers selected Vector operations into the XeGPU
dialect for Intel GPU-oriented pipelines.

Use it when the pipeline wants to preserve GPU-tile semantics in XeGPU before
continuing to XeVM or LLVM.

### To AMX

`convert-vector-to-amx` lowers selected Vector operations to X86 AMX dialect
operations.

This path is mainly useful for tile-shaped contractions and transfers that match
AMX-style matrix computation.

### Lowering Strategy

A practical lowering strategy is:

```text
1. Keep high-level vector ops while optimizing structured computation.
2. Normalize transfers, masks, transposes, reductions, and contractions.
3. Lower high-rank or high-level vector forms to smaller vector forms or SCF.
4. Use the target conversion pass that matches the backend.
```

Trying to run a target conversion too early often leaves illegal Vector ops in
the IR. That usually means the pipeline still needs a Vector rewrite pass or a
target-specific preparation step.

## More examples

### Basic Vector Computation

```mlir
func.func @shape_ops(%x: f32, %y: vector<4xf32>) -> vector<4xf32> {
  %b = vector.broadcast %x : f32 to vector<4xf32>
  %z = vector.fma %b, %y, %y : vector<4xf32>
  %r = vector.reduction <add>, %z : vector<4xf32> into f32
  %out = vector.broadcast %r : f32 to vector<4xf32>
  func.return %out : vector<4xf32>
}
```

This example starts with one scalar, broadcasts it to four lanes, computes a
fused multiply-add, reduces the lanes, and broadcasts the scalar result back to
a vector.

### Transfer Read and Transfer Write

```mlir
func.func @memory_ops(
    %A: memref<?x?xf32>,
    %i: index,
    %j: index,
    %v: vector<4x8xf32>) -> vector<4x8xf32> {
  %pad = arith.constant 0.0 : f32
  %read = vector.transfer_read %A[%i, %j], %pad
      {in_bounds = [true, true]} : memref<?x?xf32>, vector<4x8xf32>
  vector.transfer_write %v, %A[%i, %j]
      {in_bounds = [true, true]} : vector<4x8xf32>, memref<?x?xf32>
  func.return %read : vector<4x8xf32>
}
```

The transfer operations describe a two-dimensional vector tile moving between a
memref and an SSA value.

### Masked Transfer

```mlir
func.func @mask_ops(
    %A: memref<?xf32>,
    %i: index,
    %n: index) -> vector<4xf32> {
  %pad = arith.constant 0.0 : f32
  %mask = vector.create_mask %n : vector<4xi1>
  %read = vector.mask %mask {
    vector.transfer_read %A[%i], %pad : memref<?xf32>, vector<4xf32>
  } : vector<4xi1> -> vector<4xf32>
  func.return %read : vector<4xf32>
}
```

This example models a vector read where only the first `%n` lanes are active.

### Multi-Dimensional Reduction

```mlir
func.func @multi_reduce(%v: vector<4x8xf32>) -> vector<4xf32> {
  %zero = arith.constant dense<0.0> : vector<4xf32>
  %r = vector.multi_reduction <add>, %v, %zero [1]
      : vector<4x8xf32> to vector<4xf32>
  func.return %r : vector<4xf32>
}
```

This reduces dimension 1 of a `4x8` vector, producing one result per row.

## Review a tail test

For a four-lane kernel, include lengths just below, equal to, and
just above a multiple of four. A length of eight tests no padding.
Nine exercises three padded lanes. Eleven exercises one. For a
general loop, include length zero and check whether the transfer
should execute at all.

A mask and a padding value have different jobs. The mask tells the
transfer which lanes to read. Padding tells downstream operations
what excluded lanes contain. A later reduction can still observe
those values unless it too accounts for the mask.

## Common mistakes

`vector.transfer_read` is not the same as `vector.load`.

`vector.load` is a simpler memref vector load. `vector.transfer_read` is a
higher-level transfer that can carry padding, permutation maps, tensor access,
in-bounds information, and boundary semantics.

`vector.store` is not the same as `vector.transfer_write`.

The same distinction applies on the write side. Transfer writes are usually
better while a compiler is still preserving tile structure.

`vector.contract` is not always a hardware matrix instruction.

It is a semantic contraction. The target pipeline decides whether it becomes
dot products, outer products, LLVM matrix intrinsics, GPU MMA, SME, AMX, or
ordinary arithmetic.

Multi-dimensional vectors often need lowering before LLVM conversion.

LLVM itself mainly wants one-dimensional vector types. MLIR's LLVM conversion
has support for representing n-D vectors, but many high-level n-D Vector ops
need rewrite patterns before they become legal or efficient LLVM dialect IR.

Masks are values, not just attributes.

Runtime masks are SSA values such as `vector<4xi1>`. A mask can be built with
`vector.create_mask`, materialized with patterns, or wrapped around a maskable
operation with `vector.mask`.

Scalable vectors need target awareness.

`vector.vscale`, `vector.step`, `vector.scalable.extract`, and
`vector.scalable.insert` are useful for scalable-vector targets, but they also
make legality more target-dependent.

Target conversion passes are partial.

`convert-vector-to-gpu`, `convert-vector-to-arm-sme`, `convert-vector-to-xegpu`,
and `convert-vector-to-amx` are not general "lower every vector op" passes. They
look for patterns that match target-specific capabilities. Unsupported Vector
ops need earlier canonicalization, lowering, or a different path.

## Source references

- [`mlir/include/mlir/Dialect/Vector/IR/Vector.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/IR/Vector.td)
- [`mlir/include/mlir/Dialect/Vector/IR/VectorOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td)
- [`mlir/lib/Dialect/Vector/IR/VectorOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Vector/IR/VectorOps.cpp)
- [`mlir/include/mlir/Dialect/Vector/Interfaces/MaskableOpInterface.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/Interfaces/MaskableOpInterface.td)
- [`mlir/include/mlir/Dialect/Vector/Interfaces/MaskingOpInterface.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/Interfaces/MaskingOpInterface.td)
- [`mlir/include/mlir/Dialect/Vector/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/Transforms/Passes.td)
- [`mlir/include/mlir/Dialect/Vector/Transforms/VectorTransformsBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/Transforms/VectorTransformsBase.td)
- [`mlir/include/mlir/Dialect/Vector/TransformOps/VectorTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Vector/TransformOps/VectorTransformOps.td)
- [`mlir/lib/Dialect/Vector/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Vector/Transforms)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToLLVM/ConvertVectorToLLVM.cpp)
- [`mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToSCF/VectorToSCF.cpp)
- [`mlir/lib/Conversion/VectorToGPU/VectorToGPU.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToGPU/VectorToGPU.cpp)
- [`mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp)
- [`mlir/lib/Conversion/VectorToSPIRV/VectorToSPIRV.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToSPIRV/VectorToSPIRV.cpp)
- [`mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToXeGPU/VectorToXeGPU.cpp)
- [`mlir/lib/Conversion/VectorToAMX/VectorToAMX.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToAMX/VectorToAMX.cpp)

To generate the operation reference from an LLVM source tree, set
`LLVM_BUILD` to its build directory and run this at the source root.

```bash
mlir-tblgen --gen-op-doc -dialect=vector -I mlir/include \
  -I "$LLVM_BUILD/tools/mlir/include" \
  mlir/include/mlir/Dialect/Vector/IR/VectorOps.td
```
