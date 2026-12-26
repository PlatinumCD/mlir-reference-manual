# IREE `iree_vector_ext` Dialect

Suppose a kernel needs four elements from one row of a matrix. The first
column number comes from a list, the second request is disabled, and two
requests may name the same column. A four-element contiguous load would be
short, fast, and wrong. Expanding to four independent branches would express
the answer, but a later vectorizer would have to rediscover that all four
requests belong together.

`iree_vector_ext` keeps the group, the address calculation, and the active
lanes visible together. It sits between the tensor computation and the vector
instructions available to a particular target. It also records how a logical
vector is divided among threads. **Which element does a lane need?** and
**Which thread owns it?** are separate questions. You can work out the first
without knowing anything about a GPU.

## Trace one masked read

In [masked-pick.mlir](../examples/ecosystem/masked-pick.mlir), imagine
filling the matrix in row-major order with the numbers 0 through 23.
Row 1 contains 8 through 15. Indices start at zero.

```mlir
func.func @pick(%matrix: tensor<3x8xf32>) -> vector<4xf32> {
  %row = arith.constant 1 : index
  %start = arith.constant 0 : index
  %indices = arith.constant dense<[6, 1, 1, 4]> : vector<4xindex>
  %pad = arith.constant -1.0 : f32
  %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
  %v = iree_vector_ext.transfer_gather %matrix[%row, %start]
      [%indices : vector<4xindex>], %pad, %mask <
        indexing_maps = [affine_map<(d0)[s0] -> (0, s0)>,
                         affine_map<(d0)[s0] -> (d0)>,
                         affine_map<(d0)[s0] -> (d0)>]
      > : tensor<3x8xf32>, vector<4xf32>, vector<4xi1>
  return %v : vector<4xf32>
}
```

Start with an output lane number `d0`. Map two says where to look in the
index vector. Its entry becomes the symbol `s0` in map one. Map one gives
the displacement **from** the base coordinates `[1, 0]`. Its first result
is zero, so we stay in row 1. The last map selects a bit of the mask.
For an inactive lane we take the padding value; we do not need a memory
read to produce that result.

| Lane | Index | Enabled? | Value and reason |
|---:|---:|:---:|:---|
| 0 | 6 | yes | 14, at row 1, column 6 |
| 1 | 1 | no | -1, the padding value |
| 2 | 1 | yes | 9, at row 1, column 1 |
| 3 | 4 | no | -1, the padding value |

With all mask bits set, the result would be `[14, 9, 9, 12]`. Reading
column 1 twice is fine. Reversing this into a scatter of four distinct
values would give two competing writes to the same cell. The gather's
validity does not establish that the reverse operation is valid. Also,
the mask comes from the program: a padding operand does not itself check
that every enabled index is in bounds.

## What the ordinary Vector dialect can express

Run this from the manual root with IREE's optimizer:

```bash
iree-opt examples/ecosystem/masked-pick.mlir \
  --pass-pipeline='builtin.module(func.func(iree-vector-ext-lower-transfer-gather-scatter-to-vector))'
```

Look for `vector.gather`. The indices and mask are still vectors. The scalar
`-1` has become a vector of four `-1` values, the pass-through operand
that supplies inactive lanes. The maps disappeared because the address
calculation now fits the more specific operation. That does not promise
one hardware instruction; the target still has to implement this gather.

Try a column instead: set `%row` to 0, use indices `[2, 1, 1, 0]` and
replace `(0, s0)` with `(s0, 0)`. Now the expected result is
`[16, -1, 8, -1]`. The same command leaves `transfer_gather` in place.
This pattern needs the indirect dimension **last**. A successful optimizer
exit means the pass ran; it is not proof that every operation matched.
When reading a dump, check which map result contains the symbol before
looking for a missing pass.

## Operation reference

::: {.op-index dialect="iree_vector_ext"}
:::

| Operation | What It Means |
| --- | --- |
| `iree_vector_ext.to_layout` | Converts a shaped value to a requested vector layout. The operand and result types match, but the layout attribute records the intended distribution or packing. An optional `shared_memory_conversion` attribute marks conversions that must be materialized through shared memory. |
| `iree_vector_ext.to_simd` | Materializes a conversion from a SIMT/distributed vector view to a SIMD/non-distributed vector view. It is a temporary conversion marker used during type conversion. |
| `iree_vector_ext.to_simt` | Materializes a conversion from a SIMD/non-distributed vector view to a SIMT/distributed vector view. It is the inverse marker for `iree_vector_ext.to_simd`. |
| `iree_vector_ext.transfer_gather` | Reads a supervector from a tensor or memref. Each base dimension can be contiguous, gathered through an index vector, or broadcast, as described by affine indexing maps. |
| `iree_vector_ext.transfer_scatter` | Writes a supervector into a tensor or memref. It is the write-side counterpart of `iree_vector_ext.transfer_gather`; for tensor bases it returns the updated tensor, and for memref bases it writes in place and has no result. |
| `iree_vector_ext.arg_compare` | Performs a vectorized arg-reduction along one dimension. It returns the chosen values and the corresponding indices. The comparator region decides whether the new candidate wins over the current accumulator. |
| `iree_vector_ext.yield` | Terminates the comparator region inside `iree_vector_ext.arg_compare`. It must yield exactly one `i1` predicate. |

## Transformations and conversions

| Pass or Pattern | Role |
| --- | --- |
| `iree-vector-ext-fold-unit-extent-dims` | Folds unit dimensions around `iree_vector_ext.to_layout` for tensor values. It uses rank-reducing tensor slices, projects the layout, applies the reduced layout conversion, and expands the result back to the original shape. |
| `iree-vector-ext-lower-transfer-gather-scatter-to-vector` | Lowers supported `iree_vector_ext.transfer_gather` and `iree_vector_ext.transfer_scatter` operations to `vector.gather` and `vector.scatter`. The current lowering expects exactly one index vector, constants for non-gathered dimensions, and a pure symbol expression in the final gathered dimension. |
| `iree-vector-ext-lower-arg-compare-to-vector` | Lowers `iree_vector_ext.arg_compare` to `vector`, `scf`, and `arith` operations. It clones the comparator region, loops over the reduction dimension, and updates value/index accumulators with `arith.select`. |
| `populateVectorTransferGatherScatterLoweringPatterns` | Pattern helper, not a standalone pass name. It unrolls high-rank transfer gather/scatter operations along dimension 0 until they are easier to lower. |
| `populateLowerTransferGatherScatterToVectorPatterns` | Pattern helper used by the gather/scatter lowering pass. It rewrites eligible transfer operations to standard vector gather/scatter operations. |
| `populateLowerArgCompareToVectorPatterns` | Pattern helper used by the arg-compare lowering pass. It rewrites arg-compare operations into standard vector, SCF, and arithmetic IR. |

## Indexed Transfer Semantics

For `iree_vector_ext.transfer_gather`, the base operand is the shaped source. The offsets give the starting point. The result is a vector. The first affine map maps result-vector dimensions and index-vector symbols to source dimensions. A dimension expression means "walk this source dimension along with the vector." A symbol expression means "look up this source dimension through an index vector." A constant zero means "broadcast this source dimension from the base offset."

For `iree_vector_ext.transfer_scatter`, the same structure applies, but the base is the destination and the vector operand is the data being written. The scatter indices are expected to be unique. If multiple vector elements map to the same destination location, the operation has undefined behavior because the write has a data race.

The verifier checks that the number of maps matches the number of index vectors and optional mask, that all maps use the vector rank as their dimension count, and that symbol counts match the number of index vectors. Index-vector maps and mask maps must describe shapes compatible with their operands.

Several canonicalizations simplify transfers before lowering. All-true masks can be removed. All-false gather masks can become a broadcast of the padding value. All-false scatter masks can become the original tensor or disappear for memref writes. Contiguous gathers can become `vector.transfer_read`; contiguous scatters can become `vector.transfer_write`.

## Arg Compare Semantics

`iree_vector_ext.arg_compare` is IREE's vectorized form of an arg-reduction. It takes an input value vector, optional explicit index vector, initial value accumulator, initial index accumulator, an optional `index_base`, and a reduction dimension. It returns two vectors: the reduced values and the selected indices.

In implicit-index mode, the operation computes candidate indices from the reduction loop induction variable. If `index_base` is present, it adds that base to the computed index. In explicit-index mode, the operation reads candidate indices from the `input_index` vector, and `index_base` is not allowed.

The comparator region receives two scalar values of the input element type. It yields an `i1`. When the predicate is true, the candidate value wins; otherwise the accumulator remains. The verifier requires the comparator region to have exactly two arguments of the input element type, to yield one `i1`, and to contain only pure operations.

The lowering to `vector`, `scf`, and `arith` moves the reduction dimension to the last position when needed, fully unrolls parallel dimensions at compile time, uses an `scf.for` for the reduction dimension, and updates both value and index accumulators with `arith.select`.

## Layout Semantics

The `#iree_vector_ext.nested_layout` attribute is not an operation, but it is central to the dialect. It describes how an undistributed vector shape is packed into a hierarchy. The key fields are subgroup tile, batch tile, outer tile, thread tile, element tile, subgroup strides, and thread strides.

This layout matters for GPU codegen because a logical vector may be split across subgroups and threads. The compiler needs to know which pieces each lane owns and how to recombine layouts after transformations. The `VectorLayoutInterface` exposes operations such as validation, permutation, projection, reshape, and recombination from operand layouts and indexing maps.

`iree_vector_ext.to_layout` is the operation that attaches this layout to a shaped value. If the value has tensor semantics, `iree-vector-ext-fold-unit-extent-dims` can temporarily drop unit dimensions, project the layout, and then rebuild the original shape. This is useful because many vector layouts become simpler after dimensions of size one are removed.

## Carry the winning index with the value

There is a similar reason to delay expansion of `arg_compare`. Consider
a maximum over `[3, 9, 9, 4]`, starting below every element. The candidate
at index 1 beats 3. At index 2 the **values** compare equal. A strict
greater-than predicate keeps index 1; a greater-or-equal predicate picks
index 2. Both reductions return 9. A test that prints only the maximum
will miss this difference.

Now place that tile at offset 20 of a larger axis. Implicit indices with
`index_base` equal to 20 should report 21 or 22. Explicit indices might
instead name an entirely different set of original positions. Test the
pair of results, include a tie, and use a nonzero tile offset. These three
choices distinguish a wrong predicate from a missing base adjustment and
from a transformation that updated only one accumulator.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/VectorExt/IR/VectorExtOps.td)
- [Map restrictions and construction of the pass-through vector](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/VectorExt/Transforms/LowerTransferGatherScatterToVector.cpp#L28)
- [Expected vector rewrites](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/VectorExt/Transforms/test/lower_transfer_gather_scatter_to_vector.mlir)
- [Verifier diagnostics for malformed transfers](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/VectorExt/IR/test/invalid.mlir)
