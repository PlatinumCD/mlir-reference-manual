# torch-mlir `tm_tensor` Dialect

A data loader has four records of lengths `[3, 1, 4, 2]`.
You want to pack them into one buffer. How many positions do
you need? A sum gives 10. Where should **each** record start?
That requires the partial sums, not just the final one.

This is a scan. Torch-MLIR keeps scans, scatters, sorts and
several other algorithms recognizable in `tm_tensor`. An
ordinary elementwise map can't express the dependence of an
output on its predecessors. A nest of scalar loops can, but
then a backend that knows a fast parallel scan has to recognize
the algorithm all over again.

## Start offsets or end offsets?

Suppose the buffer already contains a header of length 10.
The first record must start at 10. In an **exclusive** scan
each position sees the preceding lengths, excluding its own:

| Record | Length | Start including the header | End, exclusive |
|---:|---:|---:|---:|
| 0 | 3 | 10 | 13 |
| 1 | 1 | 13 | 14 |
| 2 | 4 | 14 | 18 |
| 3 | 2 | 18 | 20 |

An **inclusive** sum on the same lengths gives `[3, 4, 8, 10]`.
Here the first position is the first input, not the initial
accumulator plus that input. These are end offsets **relative to
the payload**. Add the header size to get the last column. If
you allocate only 18 slots because 18 is the final exclusive
prefix, the last record has nowhere to go.

## Run the loop lowering

[The complete example](../examples/ecosystem/prefix.mlir)
initializes the accumulator to 10 and returns the last start
offset. The output and accumulator are buffers, so the operation
writes into them directly:

```mlir
memref.global "private" constant @data : memref<4xi32> = dense<[3, 1, 4, 2]>
func.func @main() -> i32 {
  %x = memref.get_global @data : memref<4xi32>
  %out = memref.alloca() : memref<4xi32>
  %acc = memref.alloca() : memref<i32>
  %seed = arith.constant 10 : i32
  memref.store %seed, %acc[] : memref<i32>
  tm_tensor.scan dimension(0) inclusive(false)
      ins(%x : memref<4xi32>)
      outs(%out, %acc : memref<4xi32>, memref<i32>) {
    ^bb0(%prefix: i32, %value: i32):
      %sum = arith.addi %prefix, %value : i32
      tm_tensor.yield %sum : i32
  }
  %last = arith.constant 3 : index
  %result = memref.load %out[%last] : memref<4xi32>
  return %result : i32
}
```

Use the Torch tool for the dialect-specific part and upstream
MLIR for the rest:

```bash
torch-mlir-opt examples/ecosystem/prefix.mlir \
  --tm-tensor-to-loops -o prefix-loops.mlir
mlir-opt prefix-loops.mlir --convert-scf-to-cf --convert-to-llvm \
  --reconcile-unrealized-casts |
  mlir-runner -e main -entry-point-result=i32 -O0
```

The result is `18`. Change `inclusive(false)` to `inclusive(true)`
and repeat both commands. Now it is `10`. To check the entire
sequence, change the constant defining `%last` to 0, 1 and 2
in turn. The two sequences differ at **every** position.

Look inside `prefix-loops.mlir`. At position 0 an `scf.if`
avoids an out-of-bounds access to position -1. In the other
branch the exclusive scan reads both the previous output and
the **previous** input. At position 3 that is `14 + 4`.
The inclusive version reads the previous output and the
**current** input: `8 + 2`. The region with `arith.addi` is
identical in both source programs. The operation that owns the
region decides which two values it receives.

## Types and Interfaces

The dialect does not define custom data types. Its operations use normal MLIR tensor and memref types, plus standard scalar and index types. The dialect does define a helper constraint for operands that can be ranked tensors or memrefs.

`TMTensorInterface` is a structured-op-style interface. It exposes an operation's input operands, output operands, tensor operands, buffer operands, output types, and tied destination operands. This is why the dialect looks similar to destination-style `linalg`: tensor forms produce result tensors, while buffer forms write into output buffers.

`ScalarLoopOpInterface` lets an operation describe how to lower itself into scalar loops. It provides destination operands, iterator types, loop ranges, and a `generateScalarImplementation` hook. The loop lowering pass uses this interface generically rather than hard-coding a separate pass pattern for every operation.

For the scan above, the first interface identifies the two destinations. The second tells the pass which axis carries a dependence and how to generate the first-iteration branch.

## Operation reference

::: {.op-index dialect="tm_tensor"}
:::

### `tm_tensor.scan`

`tm_tensor.scan` computes an inclusive or exclusive scan along one dimension. It has one input, two outputs, a `dimension` attribute, an `inclusive` attribute, and a region that combines the running value with the next input value.

The first output is the scan result. The second output is an accumulator whose rank is one less than the input rank because it removes the scan dimension. The verifier checks that the input, output, and accumulator have compatible shapes and element types.

For an inclusive scan, the first result along the scan dimension comes from the input, and later elements combine the previous output with the current input. For an exclusive scan, the first result comes from the accumulator, and later elements combine the previous output with the previous input.

Torch conversions use this operation for cumulative operations. `aten.cumsum` becomes a `tm_tensor.scan` with an addition region. `aten.cumprod` becomes a `tm_tensor.scan` with a multiplication region.

### `tm_tensor.scatter`

`tm_tensor.scatter` updates an output tensor or buffer according to an index tensor. It takes two inputs, `updates` and `indices`, and one output, the original destination. Its region receives an update element and the current destination element, then yields the replacement value.

The operation uses a `dimension_map` attribute to say which destination dimensions are indexed by the index tensor. The `unique_indices` attribute records whether updates are known to target distinct locations. If indices are not unique, the first loop is treated as a reduction because multiple updates may write the same destination element.

The index tensor must be rank 2 with integer elements, and its index depth must be static. The dimension map length must match the index depth. Update shape, original shape, region argument types, and yielded type all have to agree.

Torch conversions use `tm_tensor.scatter` for `aten.scatter`, `aten.scatter_add`, `aten.scatter_reduce`, `aten.bincount`, `aten.index_put`, and parts of `aten.max_pool2d_with_indices_backward`. The combining region explains whether the scatter overwrites, adds, multiplies, takes min/max, or counts.

### `tm_tensor.sort`

`tm_tensor.sort` sorts one or more output tensors along a selected dimension. Its region is a comparator. For each sorted tensor, the region receives the left and right element values. The region must yield one `i1` predicate.

The operation has no `ins` operands in the current verifier; the tensors being sorted are passed as `outs`. This follows the destination-style pattern used by the dialect. Every output tensor must have the same rank and shape, and the region must have exactly two block arguments per output tensor.

Torch conversion uses `tm_tensor.sort` for `aten.sort`. The converter also creates an indices tensor, so the sort returns both sorted values and sorted indices. The comparator is built from the requested descending flag.

In loop lowering, `tm_tensor.sort` currently lowers through a simple bubble-sort-like scalar implementation over the selected dimension. That is a reference lowering, not a claim that production backends should use bubble sort.

### `tm_tensor.attention`

`tm_tensor.attention` represents scaled dot-product-style attention without carrying every PyTorch option directly. It takes query, key, value, and optionally a mask. Its output shape follows the usual attention structure.

The TableGen description presents the computation as:

```text
matmul(softmax(matmul(Q, transpose(K)) + M), V)
```

The verifier checks that query, key, value, mask, and output shapes agree on their batch dimensions, sequence dimensions, and head dimensions. The implementation's scalar reference path builds matmul, masking, softmax-like normalization, and the value projection using lower-level operations after bufferization.

Torch conversion uses this operation for `aten.scaled_dot_product_attention` when the supported constraints are met. The converter rejects unsupported dropout, handles causal mask creation, can broadcast masks, checks scale compatibility, and handles grouped-query attention preprocessing in supported static cases.

This operation is especially important because downstream backends often care about attention as an algorithmic unit. Lowering it immediately to generic loops would erase information that a backend could use for tiled or online attention.

### `tm_tensor.topk`

`tm_tensor.topk` selects the top or bottom K values along a dimension. It accepts a values tensor and optionally an input indices tensor. It produces two outputs: selected values and selected indices. If no input indices are provided, indices are inferred from the selected dimension.

The comparator region receives the next input candidate and an existing K output candidate, then yields an `i1`. If the predicate is true, the candidate should replace the existing K value. Equal values keep the first occurrence by comparing indices as a tie breaker in the scalar implementation.

The verifier checks that the operation has one or two inputs, exactly two outputs, a valid dimension, matching value element types, `i32` indices when indices are provided, compatible input/output ranks, and an `i1`-yielding comparator region.

Torch conversion uses this operation as part of `aten.kthvalue`. The conversion builds a min-k style `tm_tensor.topk`, then uses additional `linalg.generic` operations to find the kth value and translate the selected index back to the original input index.

### `tm_tensor.yield`

`tm_tensor.yield` terminates regions inside the other `tm_tensor` operations. It is the dialect's region terminator, similar in role to `linalg.yield` for Linalg operations.

The yielded values are not incidental. They define the scalar combining rule for scan, scatter, sort, and top-k.

## Transformations and conversions

`convert-torch-to-tmtensor` converts recognized Torch ATen operations to a mixture of `tm_tensor` and ordinary `linalg`/`tensor`/`arith` IR. It is similar to torch-mlir's Torch-to-Linalg conversion, but it is allowed to introduce `tm_tensor` operations when no good direct Linalg form exists. Its `allow-non-finites` option controls whether some generated initial values may use infinities or must use the closest finite value for a dtype.

The pass marks these Torch operations illegal and rewrites them when patterns match: `aten.bincount`, `aten.index_put`, `aten.max_pool2d_with_indices_backward`, `aten.scatter_reduce`, `aten.sort`, `aten.cumsum`, `aten.cumprod`, `aten.scaled_dot_product_attention`, `aten.scatter`, `aten.scatter_add`, and `aten.kthvalue`.

`tm-tensor-bufferize` converts tensor-based `tm_tensor` operations to buffer-based operations. It converts ranked tensors to memrefs, unranked tensors to unranked memrefs, materializes tensor/buffer boundary casts, and rewrites each `TMTensorInterface` operation generically. For each tensor result, it either allocates a fresh result buffer or clones an output buffer when the operation's payload reads the destination value.

`tm-tensor-to-loops` lowers `ScalarLoopOpInterface` operations into `scf.for` loops plus supporting dialects such as `arith`, `math`, `memref`, and `linalg`. The pass recursively builds one loop per iteration range, calls the operation's scalar implementation at the innermost point, then erases the original operation. This is the reference escape path when the dialect needs to disappear into ordinary loop IR.

IREE's Torch integration has a `torch-iree-tm-tensor-to-linalg-ext` path that converts selected `tm_tensor` operations into `iree_linalg_ext`, including scatter and attention.

## A scan per row

Extend the example to `tensor<2x4xi32>` and scan dimension 1.
You now have two independent rows. A scalar accumulator would
mix their states. Removing dimension 1 leaves `tensor<2xi32>`,
one initial value per row. If you instead scan dimension 0 you
need four values, one for each column.

For example, use rows `[3, 1, 4, 2]` and `[1, 1, 1, 1]`
with seeds `[10, 100]`. The exclusive starts in the second row
must be `[100, 101, 102, 103]` regardless of when the first
row finishes. A scheduler may assign the two rows to different
workers. It cannot simply run the four iterations **within**
one row in arbitrary order. A different parallel algorithm
needs a way to combine intermediate prefixes while preserving
the required arithmetic.

When reading the tensor form, expect the scan and accumulator
to have separate destination operands and corresponding tensor
results. When reading the buffer form above, check for writes
instead. In this scalar lowering, the first iteration initializes
the output, and subsequent iterations also write the accumulator.
Don't assume the accumulator contains the sum of all inputs:
in the exclusive example the final length 2 never enters the
last prefix. With only one element, even the later write to
the accumulator never runs.

The distinction also matters during [bufferization](bufferization.md).
The old output contents are not needed, but the seed **is**
read in the exclusive case. A fresh uninitialized destination
can replace the former; using one for the latter would discard
the header size. Compare this with the
[IREE conversion patterns](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/plugins/input/Torch/InputConversion/ConvertTMTensorToLinalgExt.cpp#L267),
which can keep the scan explicit in
[LinalgExt](iree-iree_linalg_ext.md) for further scheduling.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/include/torch-mlir-dialects/Dialect/TMTensor/IR/TMTensorOps.td)
- [Shape checks, iterator kinds and scalar implementation](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Dialect/TMTensor/IR/TMTensorOps.cpp#L408)
- [Which input indices the two scans read](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/test/Dialect/TMTensor/convert_to_loops.mlir)
- [Two-result tensor forms and their bufferized equivalents](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/test/Dialect/TMTensor/bufferize.mlir)
- [PyTorch operations that can produce this dialect](https://github.com/llvm/torch-mlir/blob/31c2d8c91f22d7f1e62b9d8dac2b0e67ad29d3b1/lib/Conversion/TorchToTMTensor/TorchToTMTensor.cpp)
