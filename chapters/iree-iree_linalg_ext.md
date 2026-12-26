# IREE `iree_linalg_ext` Dialect

One query, two keys, two values. How much temporary memory
does attention need? For this example it hardly matters. For
4,096 queries and 4,096 keys, just one dense plane of `f32`
scores is 16,777,216 values, or 64 MiB. A backend that sees
only separate matrix multiplications and a softmax has more
work to do to avoid materializing that plane.

IREE's LinalgExt dialect preserves algorithms such as attention,
scans, indexed updates and top-k selection until a transformation
can exploit their structure. The operations still have operands,
destinations and regions that a [Linalg](linalg.md) reader will
recognize. The new operation name tells the compiler which
dependencies it may use when it changes the implementation.

## Two keys are enough to check attention

Open [attention.mlir](../examples/ecosystem/attention.mlir).
This is intentionally smaller than a realistic attention head.
A single query has one feature, each of two keys has one feature,
and each key has one associated scalar value. The score region
returns the incoming score without modifying it. The scale is 1.

The indexing maps at the top give the roles of four axes:

| Axis | Where it appears | Meaning |
|---|---|---|
| `m` | query and output | Which query are we answering? |
| `n` | value and output | Which feature of the answer? |
| `d` | query and key | Which features make the dot product? |
| `k` | key and value | Which candidate contributes to the answer? |

Use query 1, keys `[0,1]` and values `[2,10]`. The two scores
are 0 and 1. Softmax weights are proportional to `[1,e]`, so
the weighted result is `(2 + 10e)/(1 + e)`, about 7.84847.
It must lie between 2 and 10, closer to 10.

```bash
iree-compile examples/ecosystem/attention.mlir \
  --iree-hal-target-backends=vmvx -o mix.vmfb
iree-run-module --module=mix.vmfb --device=local-task \
  --function=mix --input='1x1xf32=1' --input='2x1xf32=0 1' \
  --input='2x1xf32=2 10'
```

Change the keys to `0 0`. Both scores now have equal weight
and the result should be 6. This catches a surprisingly common
mistake: adding weighted values without dividing by the sum
of the weights.

## Why three results replace one

```bash
iree-opt examples/ecosystem/attention.mlir \
  --iree-linalg-ext-convert-attention-to-online-attention -o online.mlir
```

Find `iree_linalg_ext.online_attention`. It produces an
unnormalized weighted sum, a running maximum and a running sum
of weights. The following `linalg.generic` uses the first and
third results to finish the normalization. The maximum helped
build those results even though it doesn't appear in the final
division.

To see why all three matter, process one candidate at a time
on paper. Keep weights relative to the largest score seen so
far. After the first key the maximum is 0, the sum of weights
is 1 and the weighted value is 2. The next score, 1, becomes
the new maximum. The old contribution must now be rescaled by
`exp(0 - 1)`. The new candidate has weight 1 in the new scale.

```text
maximum        = 1
weight sum     = 1/e + 1
weighted value = 2/e + 10
answer         = (2/e + 10) / (1/e + 1)
```

That is the same answer without keeping a row of earlier scores.
Keeping just the previous **average** would lose how much
weight that average represented. This is the opportunity
created by the online form; actual peak memory still depends
on later tiling, fusion and bufferization.

## Types and attributes

These operations use standard MLIR tensor, memref, scalar, index, vector, affine-map, and dictionary attributes.

The dialect defines two important attributes:

- `#iree_linalg_ext.iterator_type<parallel>` and `#iree_linalg_ext.iterator_type<reduction>` describe loop iterator kinds for LinalgExt operations that look like structured operations. They play the same conceptual role as iterator types on `linalg.generic`.
- `#iree_linalg_ext.split_reduction_mapping<N>` is a device-mapping attribute used after split-reduction transformations. It marks `scf.forall` dimensions that represent parallel partial reductions.

Several operations also use ordinary MLIR attributes with dialect-specific meaning:

- `indexing_maps` describes how loop or tile dimensions index operands and results.
- `iterator_types` distinguishes parallel and reduction iteration spaces.
- `dimension`, `dimension_map`, `unique_indices`, and `is_sorted` control gather, scatter, sort, scan, and top-k behavior.
- `decomposition_config` is a dictionary used by attention-like ops to pass attributes into decomposed matmul operations, such as `qk_attrs`, `pv_attrs`, and `use_exp2`.
- Winograd and im2col operations carry layout and convolution metadata such as `strides`, `dilations`, `kernel_size`, `image_dimensions`, `kernel_dimensions`, `batch_pos`, `m_pos`, `k_pos`, `input_k_perm`, and `output_perm`.

## Interfaces

`LinalgExtInterface` is a small structured-op-style interface. It exposes shape information for operands, supports result shape reification, and provides helper methods for updating segmented input and output operands.

`LinalgFusionInterface` lets LinalgExt and Linalg operations participate in fusion. It exposes indexing maps for operands and results, loop counts, parallel loop counts, and static loop ranges.

Many concrete operations also implement upstream interfaces such as `TilingInterface`, `DestinationStyleOpInterface`, `ReifyRankedShapedTypeOpInterface`, `IndexingMapOpInterface`, `PartialReductionOpInterface`, and `AggregatedOpInterface`. Those interfaces are the reason the dialect can be progressively lowered rather than immediately erased.

## Operation reference

::: {.op-index dialect="iree_linalg_ext"}
:::

### Utility Operations

`iree_linalg_ext.index` is a region-local index operation. It mirrors `linalg.index`, but verifies that it appears in supported LinalgExt parent operations such as `iree_linalg_ext.custom_op`, `iree_linalg_ext.attention`, or `iree_linalg_ext.online_attention`.

`iree_linalg_ext.yield` terminates regions inside LinalgExt operations. It is the dialect's counterpart to `linalg.yield`.

### Irregular Indexing and Movement

`iree_linalg_ext.scatter` scatters update slices into an original tensor or memref according to an indices tensor and `dimension_map`. It has an optional mask and a `unique_indices` attribute. If indices are not unique, the batch loops are treated as reductions because multiple updates may target the same destination element.

`iree_linalg_ext.gather` is the opposite direction: it gathers slices from a source into an output according to indices and `dimension_map`. Like scatter, it can use an optional mask.

`iree_linalg_ext.map_load` loads from a source into an output using an index transformation region. The region maps output indices to source indices and yields a padding value for out-of-bounds reads. This is useful for explicit layout transforms, padding-aware loads, and vectorized mapped reads.

`iree_linalg_ext.map_store` stores from an input into an output using an index transformation region. The region maps input indices to output indices and yields a mask deciding whether the write happens. Later decomposition can turn vectorized, bufferized forms into `vector.store` sequences or `vector.scatter`.

### Ordering, Selection, and Reductions

`iree_linalg_ext.sort` sorts one or more shaped values along a selected dimension using a comparator region. Its semantics follow the XLA-style sort model.

`iree_linalg_ext.topk` is the legacy top-k operation. It reduces one dimension from size N to K and produces output values and output indices. Its comparator region uses swap-style semantics.

`iree_linalg_ext.topk_v2` is the newer top-k form. It has optional output indices, supports input indices of any integer type, and uses a pure ordering predicate in its comparator region. The `is_sorted` marker requests sorted top-k output.

`iree_linalg_ext.arg_compare` performs an arg-style reduction with a user-defined comparator. It can compute implicit local indices, implicit indices with an `index_base` for tiled reductions, or explicit indices supplied as an input tensor. This makes it useful for argmax, argmin, and partial-reduction merging.

`iree_linalg_ext.scan` computes an inclusive or exclusive scan along a dimension. The local StableHLO conversion path notes that the operation supports purely inclusive prefix-scan cases.

`iree_linalg_ext.exp_reduction` is a restricted reduction form for exponential reductions, especially numerically stable online normalization. It represents computations such as softmax-like running maximum and running sum patterns that are hard to infer safely from arbitrary `linalg.generic` regions.

### Grouped products and affine quantization

`iree_linalg_ext.group_matmul` chooses a weight matrix for
each group of input rows. Offsets are **exclusive ends**, not
group lengths. For five rows and offsets `[2, 2, 5]`, the
first expert gets rows 0 and 1, the second gets no rows,
and the third gets rows 2 through 4. Treating the middle 2 as
a length would assign two rows to the wrong weights.
`iree_linalg_ext.group_mmt4d` uses tiled data with the same
ownership rule.

`iree_linalg_ext.choose_qparams_affine` computes parameters
for `iree_linalg_ext.quantize_affine`. For scale 0.5 and
zero point 3, a value of 2.0 maps to integer 7 if the range
permits it. `iree_linalg_ext.dequantize_affine` computes
`(7 - 3) * 0.5 = 2.0`. Rounding or clipping can make a round
trip lossy. Inspect the indexing maps to see which elements
share the same scale.

### Attention

`iree_linalg_ext.attention` represents scaled dot-product attention:

```text
softmax(Q @ K.T * scale) @ V
```

It can also take a mask that is added into the score matrix before softmax. It carries indexing maps for query, key, value, scale, optional mask, and output. It preserves the high-level operation long enough for IREE to choose a useful attention lowering strategy.

`iree_linalg_ext.online_attention` represents a tiled, online-normalized form of attention. Instead of materializing a complete softmax matrix, it tracks output, running maximum, and running sum. This makes the attention reduction dimension tileable and mergeable. After the full reduction is complete, the output is normalized by the final sum.

### FFT

`iree_linalg_ext.fft` represents a 1D iterative FFT over the innermost dimension. The source expects the FFT length to be a power of two and assumes bit-reversal has already been handled. It may carry coefficient tensors or buffers. StableHLO FFT conversion and Torch RFFT conversion use helper rewrites that create LinalgExt FFT-related IR.

### Convolution Preparation

`iree_linalg_ext.im2col` transforms convolution input data into a GEMM-compatible layout. It carries detailed convolution metadata, dimension mappings, output delinearization sizes, layout permutations, and optional input/output padding. This operation lets IREE expose convolution as matmul-like work without losing all indexing structure too early.

`iree_linalg_ext.winograd.input_transform` computes the input-side Winograd transform for convolution. It transforms image tiles before the Winograd-domain multiplication.

`iree_linalg_ext.winograd.filter_transform` computes the filter-side Winograd transform. It transforms convolution filters into the Winograd domain.

`iree_linalg_ext.winograd.output_transform` converts Winograd-domain results back to the normal output image domain.

These Winograd operations are normally temporary. After tiling, `iree-linalg-ext-decompose-winograd` lowers them into matrix multiplications and related tensor operations.

### Custom Tiled Computation

`iree_linalg_ext.custom_op` represents a prescribed tile-level computation. It is similar in spirit to `linalg.generic`, with `indexing_maps`, `iterator_types`, inputs, outputs, and a region, but its region receives slices instead of just scalar elements. It exists for cases where IREE wants a fused tiled computation that current automatic fusion cannot discover or express cleanly.

## Transformations and conversions

The dialect has internal lowering and cleanup passes.

`iree-linalg-ext-to-loops` converts LinalgExt operations to loops and Linalg operations. This is the broad escape path when an operation needs to become ordinary structured control flow.

`iree-linalg-pad-contraction-to-block-size` pads supported matmul-style contractions to row and column block-size alignments.

`iree-linalg-ext-topk-split-reduction` splits top-k into a map-reduce style computation with parallel partial reductions and a final merge.

`iree-linalg-ext-decompose-aggregated-ops` calls the `AggregatedOpInterface` decomposition on selected operations, such as attention-like or custom aggregated operations. It can be filtered by fully qualified operation name.

`iree-linalg-ext-decompose-im2col` decomposes `iree_linalg_ext.im2col` into lower-level slice, insert, loop, or async-copy-like forms. It can optionally unroll the resulting loop nest.

`iree-linalg-ext-decompose-map-store` decomposes vectorized, bufferized `iree_linalg_ext.map_store` operations into vector operations. It chooses direct load/store-style sequences when the mapping is unit-stride-friendly and `vector.scatter` otherwise.

`iree-linalg-ext-decompose-winograd` lowers tiled Winograd transform operations into matrix multiplications, fills, slices, pads, and tensor operations.

`iree-linalg-ext-convert-conv-to-im2col-op` rewrites compatible Linalg convolution operations into an im2col plus GEMM-style implementation.

`iree-linalg-ext-convert-conv2d-to-winograd` rewrites compatible 2D convolutions into Winograd input/filter/output transform structure. By default, it targets annotated convolutions, with an option to replace all compatible convolutions.

`iree-linalg-ext-decompose-attention` decomposes online attention into lower-level Linalg operations, with an option to use `exp2` rather than `exp`.

`iree-linalg-ext-convert-attention-to-online-attention` rewrites normal attention into online attention, adding running max and running sum outputs and a final normalization step.

`iree-linalg-ext-fold-unit-extent-dims` folds unit dimensions in LinalgExt operations, using reshapes or slices depending on the option.

`iree-linalg-ext-test-reshape-fusion` is a test pass for reshape fusion patterns around LinalgExt operations.

The dialect also has related transform-dialect operations: `transform.iree.decompose_aggregate_op` and `transform.iree.convert_to_online_attention`. They are not `iree_linalg_ext` operations, but they let transform dialect scripts target LinalgExt attention and aggregate decomposition behavior.

## Frontend conversions

LinalgExt is created by multiple frontend conversion paths.

`iree-stablehlo-to-linalg-ext` converts selected StableHLO and CHLO patterns to LinalgExt. Local source patterns include StableHLO sort to `iree_linalg_ext.sort`, StableHLO scatter to `iree_linalg_ext.scatter`, StableHLO FFT forms to FFT rewrites, StableHLO scan to `iree_linalg_ext.scan`, and CHLO top-k to `iree_linalg_ext.topk`. Elementwise operations inside LinalgExt regions are also converted so the regions can use IREE-compatible operations and `iree_linalg_ext.yield`.

`iree-tosa-to-linalg-ext` converts TOSA scatter-style behavior to LinalgExt scatter, including materializing batch-index information that LinalgExt's scatter expects explicitly.

`torch-iree-tm-tensor-to-linalg-ext` converts torch-mlir `tm_tensor` operations into LinalgExt forms. The conversion maps TMTensor scatter and attention into `iree_linalg_ext.scatter` and `iree_linalg_ext.attention`.

`torch-iree-torch-unstructured-to-linalg-ext` handles unstructured Torch operations that benefit from LinalgExt staging. The plugin includes conversions for FFT/RFFT, scaled dot-product attention to `iree_linalg_ext.online_attention`, and arg-style reductions to `iree_linalg_ext.arg_compare`.

These conversions explain why LinalgExt appears even if a source model never mentioned IREE. It is a compiler-selected intermediate form.

## Stress the numerical assumption

Run the first command again with `online.mlir` as the source
and a new output name, then use the same inputs. Both forms
produced about 7.84847 in the VMVX test. Now shift **both**
keys by 1,000 while leaving the query equal to 1. In exact
arithmetic this adds 1,000 to both scores, multiplying all
unnormalized weights by the same factor. The factor cancels.

Computing `exp(1001)` directly in single precision would
overflow. Subtracting the maximum first gives exponents of -1
and 0 instead. The tested compiled program returned about
7.84839 for the shifted inputs. This is a useful occasion to
check the precision and approximations used by the backend:
the mathematical identity predicts the same answer, not a
guarantee of bitwise equality from two floating-point runs.

When debugging a real model, first reproduce a one-query case
without masking. Try equal scores, then unequal scores, then a
common offset. Only then introduce a mask or a larger feature
dimension. If equal scores already fail, a more complicated
tiling strategy is unlikely to clarify whether the basic index
maps and normalization were correct.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.td)
- [Additional operation definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/LinalgExt/IR/LinalgExtPureOps.td)
- [Initialization and final normalization](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/LinalgExt/Transforms/test/convert_to_online_attention.mlir)
- [How the online state is updated](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/LinalgExt/Transforms/DecomposeAttention.cpp)
- [Reference loop lowerings for other operations](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/LinalgExt/Transforms/test/convert_to_loops.mlir)
- [Conversion from Torch-MLIR algorithms](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/input/Torch/InputConversion/ConvertTMTensorToLinalgExt.cpp)
