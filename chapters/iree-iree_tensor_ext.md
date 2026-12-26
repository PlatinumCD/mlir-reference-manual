# IREE `iree_tensor_ext` Dialect

A dispatch can have access to a large input and use only six
of its elements. If a diagnostic says “load the tensor,” do
you know which six? The argument type gives the full extent.
The **offsets, sizes and strides** on the load tell you the
part that actually crosses into the computation.

IREE's TensorExt dialect connects a [Flow](iree-flow.md)
dispatch interface to ordinary tensor operations inside its
body. A dispatch tensor is a typed placeholder for an input or
output binding. A load produces a tensor value a computation
can use. A store describes which part of a binding gets the
result. Don't read these as one hardware load or store each.

## Six values out of 48

The [source function](../examples/ecosystem/sample.mlir)
doesn't mention IREE at all:

```mlir
func.func @sample(%a: tensor<6x8xf32>) -> tensor<2x3xf32> {
  %r = tensor.extract_slice %a[1, 2][2, 3][2, 2] :
      tensor<6x8xf32> to tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}
```

Read each bracket group by axis, not by element. The first
group chooses the starting row and column. The second gives
the **number of samples** on each axis. The last gives the
distance between consecutive samples.

For output position `[i,j]`, read source position
`[1 + 2*i, 2 + 2*j]`. Row coordinates are 1 and 3. Column
coordinates are 2, 4 and 6. If the input is filled in row-major
order with 0 through 47, the value at source position `[r,c]`
is `8*r + c`. You can reconstruct the entire answer:

| Output row | Source positions | Values |
|---|---|---|
| 0 | `[1,2]`, `[1,4]`, `[1,6]` | `10,12,14` |
| 1 | `[3,2]`, `[3,4]`, `[3,6]` | `26,28,30` |

Compile to Flow and find the implementation inside
`flow.executable`:

```bash
iree-compile examples/ecosystem/sample.mlir \
  --iree-hal-target-backends=vmvx --compile-to=flow -o slice-flow.mlir
```

In the reference dump no `tensor.extract_slice` remains in
the body. Instead the `iree_tensor_ext.dispatch.tensor.load`
uses offsets `[1,2]`, sizes `[2,3]` and strides `[2,2]`.
It reads from a `readonly` binding for the full `6x8` tensor.
The store has sizes `[2,3]` too, but its offsets are `[0,0]`
and strides `[1,1]`. It fills a **compact** output. Reusing
the input strides for that store would place samples outside
the output.

## Check the coordinates by running the function

The following Bash example uses `seq` to produce the 48
input elements, not 48 separate command-line arguments.

```bash
iree-compile examples/ecosystem/sample.mlir \
  --iree-hal-target-backends=vmvx -o sample.vmfb
iree-run-module --module=sample.vmfb --device=local-task \
  --function=sample --input="6x8xf32=$(seq -s ' ' 0 47)"
```

Expect `2x3xf32=[10 12 14][26 28 30]`. If the first row
matches but the second starts at 18, you advanced one source
row instead of two. If the first row reads `10,11,12`,
investigate the column stride. A sequence of distinguishable
values gives these errors a pattern that a tensor of all ones
would completely hide.

## Binding types

The main TensorExt type is `!iree_tensor_ext.dispatch.tensor`. It is a placeholder for a dispatch region input or output operand. The type carries an access mode and a bound type:

```text
!iree_tensor_ext.dispatch.tensor<readonly:tensor<?x?xf32>>
!iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x?xf32>>
!iree_tensor_ext.dispatch.tensor<readwrite:tensor<?x?xf32>>
```

The access mode can be `readonly`, `writeonly`, or `readwrite`. Readable dispatch tensors can be used by `iree_tensor_ext.dispatch.tensor.load`. Writable dispatch tensors can be used by `iree_tensor_ext.dispatch.tensor.store`. The bound type is either a ranked tensor type or a scalar integer/float type. The dispatch tensor type also exposes rank, shape, dynamic dimension count, element type, and whole-slice checks to compiler code.

## Attributes and interfaces

The dialect defines two attributes for sparse or ragged shape work.

- `#iree_tensor_ext.ragged_shape<n>` marks a shaped type whose dimensions `n` and `n + 1` represent ragged rows. The `n + 1` dimension is logically dynamic because each row can have a different length.
- `#iree_tensor_ext.sparse_iteration_dims<[...]>` records sparse iteration dimensions on loops such as `scf.forall`. It lets tiling and distribution logic know which loop dimensions correspond to sparse data-space dimensions.

TensorExt also defines sparse interfaces. `SparseShapeAttrInterface` lets an attribute report which dimensions are sparse. `SparseCastOpInterface` is implemented by operations that cast a dense shaped value into a sparse or ragged shaped value. The interface supplies methods for lowering sparse loop ranges, estimating loop ranges, resolving a sparse slice back to the source tensor, and reporting which sparse dimensions can be distributed across workgroups.

## Operation reference

::: {.op-index dialect="iree_tensor_ext"}
:::

The TensorExt dialect defines ten operations.

### `iree_tensor_ext.bitcast`

`iree_tensor_ext.bitcast` reinterprets a ranked tensor with a new shape or element type without changing the serialized contents. It is similar in spirit to `flow.tensor.bitcast`, but it is allowed to be cloned into dispatch regions and supports transformations needed by executable translation and bufferization. IREE uses it when a tensor's element type must be changed for target support while the underlying bytes stay the same size.

### `iree_tensor_ext.dispatch.tensor.load`

`iree_tensor_ext.dispatch.tensor.load` reads a tensor or subtensor from a dispatch tensor placeholder. It takes offsets, sizes, and strides, so it can load the whole tensor or a slice. This is the operation that turns a `!iree_tensor_ext.dispatch.tensor<readonly:...>` block argument into an ordinary ranked tensor SSA value that compute operations can use.

### `iree_tensor_ext.dispatch.tensor.store`

`iree_tensor_ext.dispatch.tensor.store` writes a ranked tensor value into a writable dispatch tensor placeholder. Like the load operation, it takes offsets, sizes, and strides, so it can write a whole output or a slice. If multiple workgroups write overlapping regions, behavior is undefined, so later compiler stages must ensure the tiling and distribution are valid.

### `iree_tensor_ext.dispatch.workgroup_count_from_slice`

`iree_tensor_ext.dispatch.workgroup_count_from_slice` is a placeholder for the default workgroup-count calculation. It returns the three index values used as the x, y, and z workgroup counts. The operation assumes that the captured index workload values and a program slice inside the dispatch are enough to compute the count.

### `iree_tensor_ext.dispatch.workgroup_count_split_reduction_modifier`

`iree_tensor_ext.dispatch.workgroup_count_split_reduction_modifier` adjusts a default workgroup count for split reductions. A split reduction introduces an `scf.forall` representing partial reductions. This operation combines the inner workgroup count with the workload values so the final count covers both the normal parallel work and the split-reduction dimension.

### `iree_tensor_ext.dispatch.workload.ordinal`

`iree_tensor_ext.dispatch.workload.ordinal` marks a value inside a dispatch body as corresponding to one captured workload operand. The body signature of `flow.dispatch.workgroups` is not preserved all the way through IREE's compilation stack, so this operation gives backends a way to recover which internal value maps to workload operand 0, 1, and so on.

### `iree_tensor_ext.compute_barrier.start`

`iree_tensor_ext.compute_barrier.start` is an identity operation on a tensor value. Its purpose is not computation. It prevents certain transformations, especially reshape propagation, from moving operations downward across the marked boundary.

### `iree_tensor_ext.compute_barrier.end`

`iree_tensor_ext.compute_barrier.end` is the matching identity marker for the other direction. It prevents transformations from moving operations upward across the boundary. The start and end operations let IREE temporarily fence off compute regions, perform controlled rewrite steps, and then remove the markers later.

### `iree_tensor_ext.cast_to_ragged_shape`

`iree_tensor_ext.cast_to_ragged_shape` reinterprets a tensor or memref as a ragged shaped value. It takes a source, a `ragged_dim`, a `column_lengths` value, and optionally the number of ragged rows. The `column_lengths` input behaves like the row pointer array in CSR sparse storage: row `i` has length `column_lengths[i + 1] - column_lengths[i]`. The result type carries `#iree_tensor_ext.ragged_shape<...>`.

### `iree_tensor_ext.linearize_ragged_dims`

`iree_tensor_ext.linearize_ragged_dims` turns the contiguous sparse dimensions of a ragged tensor or memref into one dense dimension. It removes the ragged encoding or layout and preserves the non-sparse dimensions. This is useful when later lowering wants a linear dense representation of the actual stored elements.

## Transformations and conversions

TensorExt has one pass registered directly under its own transform directory: `iree-tensor-ext-test-sparse-op-interface-methods`. It is a test pass for `SparseCastOpInterface` methods, not a normal production lowering pass.

Most practical TensorExt transformations live in other IREE pipelines. `iree-dispatch-creation-insert-tensor-barriers` inserts `iree_tensor_ext.compute_barrier.start` and `iree_tensor_ext.compute_barrier.end` around compute regions. `iree-dispatch-creation-fold-reshapes-into-tensor-barriers` moves `tensor.expand_shape` and `tensor.collapse_shape` through those markers in a controlled way. `iree-dispatch-creation-remove-tensor-barriers` erases the markers once they have done their job.

`iree-dispatch-creation-bitcast-unsupported-element-types` uses `iree_tensor_ext.bitcast` when tensor element types are unsupported by the HAL or backend path. Inside a dispatch, TensorExt bitcasts are useful because they can participate in dispatch-local transformations.

`iree-dispatch-creation-convert-dispatch-regions-to-workgroups` is one of the most important conversion points. It converts `flow.dispatch.region` operations into `flow.dispatch.workgroups` operations. During that rewrite, ranked tensor operands become `!iree_tensor_ext.dispatch.tensor` block arguments. The body uses `iree_tensor_ext.dispatch.tensor.load` to read inputs and `iree_tensor_ext.dispatch.tensor.store` to write results.

`iree-dispatch-creation-materialize-default-workgroup-count-region` creates the default workgroup-count region. It inserts `iree_tensor_ext.dispatch.workgroup_count_from_slice`, may wrap it with `iree_tensor_ext.dispatch.workgroup_count_split_reduction_modifier`, and adds `iree_tensor_ext.dispatch.workload.ordinal` operations inside the workgroup body to preserve workload operand positions.

`iree-dispatch-creation-convert-tensor-to-flow` folds ordinary `tensor.extract_slice` and `tensor.insert_slice` operations into TensorExt dispatch tensor loads and stores. The folding patterns combine nested slice offsets, sizes, and strides so the dispatch load or store directly describes the slice that crosses the dispatch boundary.

Stream and encoding passes also depend on TensorExt. `iree-stream-materialize-encodings` emits dispatches that use TensorExt dispatch tensor types, loads, stores, and workload ordinals. `iree-stream-encode-host-tensors` and `iree-stream-encode-device-tensors` update tensor storage and dispatch tensor element types when encoded or packed layouts are materialized.

## Static slices inside dynamic syntax

[dispatch-tile.mlir](../examples/ecosystem/dispatch-tile.mlir)
expresses the same access pattern directly at the dispatch
boundary. This time both sizes are SSA values. They happen to
be constants, but the intermediate type says `tensor<?x?xf32>`.

```bash
iree-opt examples/ecosystem/dispatch-tile.mlir --canonicalize
```

The reference result puts 2 and 3 in the size lists and
changes the intermediate to `tensor<2x3xf32>`. The offsets
and strides stay the same. A pass that wants to vectorize
this computation now sees the static extent directly. It
still has to account for the stride-two input. Static size
doesn't imply contiguous access.

Finally change the input column offset from 2 to 4 on paper.
The last sample would be at `4 + (3 - 1) * 2 = 8`. Column 8
is outside a width-eight input. This gives a quick bounds
check for any nonempty, positive-stride axis:

```text
last = offset + (size - 1) * stride
require 0 <= offset and last < source_extent
```

Don't evaluate that formula for a zero-sized slice as though
it had a last element. And don't use successful parsing as
your bounds proof. For dynamic sizes the compiler may not have
the facts needed to establish the inequality. Work back to
the tile-size calculation or the mask protecting the tail.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/TensorExt/IR/TensorExtOps.td)
- [Dispatch load dimensions and type checks](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/TensorExt/IR/TensorExtOps.cpp#L150)
- [Folding constant slice operands](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/TensorExt/IR/test/dispatch_tensor_folding.mlir)
- [Conversion of tensor slices at dispatch boundaries](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/DispatchCreation/ConvertTensorToFlow.cpp)
- [From dispatch tensor accesses to buffer operations](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Common/test/bufferize_dispatch_tensor_load_store.mlir)
