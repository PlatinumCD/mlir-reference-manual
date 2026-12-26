# Intel IMEX `ndarray` Dialect

Two slices of an array can contain exactly the same numbers and
still behave differently. If the parent changes, should the slice
see that change? If the slice is released, who owns the storage?
A type such as `tensor<4xi32>` answers neither question.

Intel's MLIR Extensions (IMEX) uses `ndarray` to carry decisions
about views, copies and updates from an array frontend into
[bufferization](bufferization.md). This implementation uses
**ranked tensors**. You do not need to learn a new array type to
read it. Start by looking at the operation that produced each
tensor, particularly when translating code that resembles NumPy.

## Four numbers at odd positions

Suppose the input is `[10, 11, 12, 13, 14, 15, 16, 17]`.
The expression `data[1::2]` selects `[11, 13, 15, 17]`. Here is
the entire function in [odd-view.mlir](../examples/ecosystem/odd-view.mlir).

```mlir
func.func @odd(%data: tensor<8xi32>) -> tensor<4xi32> {
  %view = ndarray.subview %data[1][4][2]
      : tensor<8xi32> to tensor<4xi32>
  return %view : tensor<4xi32>
}
```

Read the three bracketed groups as **offset, size, stride**. One
is the starting *position*, four is the *number of elements*,
and two is the *distance between successive positions*. They are
not the start, stop and step of a Python slice.

| Index in the view | Index in the parent: `1 + 2 * i` | Value |
|--:|--:|--:|
| 0 | 1 | 11 |
| 1 | 3 | 13 |
| 2 | 5 | 15 |
| 3 | 7 | 17 |

For a contiguous input of 32-bit integers, adjacent elements of
the view start eight bytes apart. A copy into a fresh contiguous
array would take four bytes per step. Both answers have shape
`4xi32`. A consumer that assumes the second layout when it
receives the first will read 12 instead of 13 at index 1.

Try the same file at two boundaries:

```bash
imex-opt examples/ecosystem/odd-view.mlir --convert-ndarray-to-linalg
imex-opt examples/ecosystem/odd-view.mlir \
  --one-shot-bufferize="bufferize-function-boundaries=1"
```

The first output **still contains** `ndarray.subview`. The pass
uses partial conversion and permits that operation to remain.
The second output contains `memref.subview`. There is no loop
to copy four elements. The address calculation is represented
by the view. With an unknown incoming stride `s` and offset `o`,
the new offset is `o + s` and the stride is `2 * s`. That is why
the boundary type can print question marks even though the slice
parameters are constants.

Compare [`tensor.extract_slice`](tensor.md). It specifies a
tensor value that the compiler *may* realize with a view. Use
`ndarray.subview` when preserving the view itself is part of the
frontend's contract. Neither spelling transfers ownership of the
allocation to the slice.

## Operation reference

::: {.op-index dialect="ndarray"}
:::

### `ndarray.copy`

`ndarray.copy` creates a new array with the same shape and element type as the source. During `convert-ndarray-to-linalg`, it lowers through `memref.alloc`, `bufferization.to_buffer`, `memref.copy`, and `bufferization.to_tensor`. The lowering wraps the copy in a Region operation with a `"protect_copy_op"` environment marker so later region-sensitive transformations do not accidentally move or reinterpret the copy.

Use this operation when the program needs a distinct array allocation rather than another view of the same data.

### `ndarray.delete`

`ndarray.delete` explicitly frees an array. It declares a memory free effect and lowers to `memref.dealloc` after converting the input tensor view to a memref. It must be the last use of the input array.

This operation is unusual in a tensor-style IR because tensors normally do not have explicit lifetime management. It exists because NDArray is modeling array allocation and mutation more directly than pure tensor dialects.

### `ndarray.subview`

`ndarray.subview` takes a source ranked tensor plus offsets, sizes, and strides, and returns a reduced view. It implements offset/size/stride and view-like interfaces. The operation can use static entries, dynamic index operands, or a mixture of both.

The important semantic point is that this operation is a guaranteed view. The conversion code contains a memref-subview style lowering path, and the dialect has bufferization support for this operation. In the current `convert-ndarray-to-linalg` pass, `ndarray.subview` is treated as dynamically legal during partial conversion so that this view meaning is preserved for later handling instead of being erased too early.

Use it to represent array slicing when aliasing must be preserved.

### `ndarray.insert_slice`

`ndarray.insert_slice` copies values from a source array into a slice of a destination array. It is a destination-style operation and returns the destination type as its result, but the intended semantic is in-place update.

The bufferization model obtains buffers for the source and destination, creates a `memref.subview` of the destination, and then emits `memref.copy`. If the source is a scalar tensor, that path uses a `linalg.generic` to broadcast the scalar into the destination slice. In the current partial conversion pass, `ndarray.insert_slice` is also treated as dynamically legal, because preserving its in-place update semantics is important for later bufferization and sharding logic.

Use this operation for Python-style slice assignment.

### `ndarray.linspace`

`ndarray.linspace` creates evenly spaced values between `start` and `stop`. It takes `start`, `stop`, `num`, and an `endpoint` unit attribute. The implementation can canonicalize constant `num` into a more precise static result shape.

Lowering computes a step value using arithmetic operations, creates an empty tensor of the result shape, and fills it with a parallel `linalg.generic` using `linalg.index` to compute each element.

Use it for Array API-style array creation.

### `ndarray.reshape`

`ndarray.reshape` changes the shape of an array without changing its data. It accepts a source ranked tensor, variadic index shape operands, and an optional `copy` attribute.

If `copy` is set, the lowering first emits `ndarray.copy`. It then builds a `tensor.from_elements` shape tensor and lowers to `tensor.reshape`. This keeps the high-level copy-vs-view intent explicit until conversion.

Use it when the frontend needs Array API reshape semantics, including the ability to request a copy.

### `ndarray.cast_elemtype`

`ndarray.cast_elemtype` casts an array from one element type to another. It has an optional `copy` attribute. Canonicalization can replace dynamic result shapes with static ones when the input shape is known, and can fold through a preceding tensor cast.

Lowering handles no-op casts specially. If the source and destination types are identical and `copy` is false, the op is erased. If the types are identical and `copy` is true, it becomes `ndarray.copy`. Otherwise it creates an empty tensor and emits a parallel `linalg.generic` with the appropriate arithmetic cast in the body, such as float extension/truncation or integer/float conversion.

Use it when Array API dtype conversion semantics should remain explicit before lowering.

## Attributes and Placement

The dialect defines `#ndarray.envs<...>`, an attribute that stores an array of environment attributes. In tests, GPU placement appears as a ranked tensor encoding:

```text
#GPUENV = #ndarray.envs<#region.gpu_env<device = "XeGPU">>
tensor<33xi64, #GPUENV>
```

The helper APIs in `NDArrayOps.h` inspect ranked tensor encodings and detect GPU environments with functions such as `hasGPUEnv` and `getGPUEnv`. This is what lets the `add-gpu-regions` pass identify NDArray computations that should be wrapped in GPU-marked Region dialect operations.

The RFC also discusses distributed environments and team information. In this source tree, the relevant implemented interaction is with MLIR's `shard` dialect through the NDArray mesh sharding extensions and the `coalesce-shard-ops` pass.

## Transformations and conversions

The NDArray-specific transformation pass is `add-gpu-regions`. It scans operations and, when an operation works on or returns a ranked tensor annotated with a GPU environment, wraps that operation in `region.env_region`. The wrapped operation is cloned inside the region and the region yields the cloned results. This preserves device placement as an explicit region structure for later passes.

The second NDArray transformation pass is `coalesce-shard-ops`. It works with Mesh/Sharding annotations and NDArray view/update operations. Its goal is to reduce redundant sharding or resharding operations. It computes local bounding boxes for multiple uses of repartitioned arrays, updates `ndarray.subview` and `ndarray.insert_slice` users, and treats `ndarray.insert_slice` as a mutation barrier because it writes data.

The `convert-ndarray-to-linalg` pass lowers the creation, copy, deletion, reshape and element conversion operations described above. It can also insert a copy when a view or update would otherwise use a constant as its base. It leaves the two slice operations for bufferization.

Related passes outside the NDArray directory often appear in the same IMEX pipeline. `drop-regions` removes [Region](imex-region.md) dialect operations, `convert-region-parallel-loops-to-gpu` lowers mapped parallel loops in GPU regions to GPU launches, and general GPU memory movement passes such as `insert-gpu-allocs` and `insert-gpu-copy` may run after NDArray has expressed device placement. Those are not NDArray ops, but they are part of the practical path from high-level array code to GPU-oriented IR.

## Write the odd positions, then read one back

[write-odds.mlir](../examples/ecosystem/write-odds.mlir) starts
with the same eight integers. It makes a writable copy before
inserting `[20, 21, 22, 23]` at the four positions in the table.

```mlir
func.func @main() -> i32 {
  %base = arith.constant dense<[10,11,12,13,14,15,16,17]> : tensor<8xi32>
  %data = ndarray.copy %base : tensor<8xi32> -> tensor<8xi32>
  %src = arith.constant dense<[20,21,22,23]> : tensor<4xi32>
  %updated = ndarray.insert_slice %src into %data[1][4][2]
      : tensor<4xi32> into tensor<8xi32>
  %c5 = arith.constant 5 : index
  %r = tensor.extract %updated[%c5] : tensor<8xi32>
  return %r : i32
}
```

Read the **source** first in the custom assembly. It has four
elements. The eight-element **destination** follows `into`. The
result describes the entire updated destination:
`[10, 20, 12, 21, 14, 22, 16, 23]`. The load at position 5
must return **22**, not the fifth element of the short input.

Run the first command alone to inspect the storage. For the
second, set `MLIR_LIB` to the directory containing the matching
MLIR runner libraries (shown for Linux).

```bash
imex-opt examples/ecosystem/write-odds.mlir \
  --convert-ndarray-to-linalg --drop-regions \
  --one-shot-bufferize="bufferize-function-boundaries=1" -o buffers.mlir

imex-opt buffers.mlir --canonicalize --expand-strided-metadata \
  --lower-affine --convert-to-llvm --reconcile-unrealized-casts |
  mlir-runner -e main -entry-point-result=i32 \
    -shared-libs="$MLIR_LIB/libmlir_c_runner_utils.so"
```

Find the copy **into the subview** in `buffers.mlir`. The copy
that initializes the eight-element array has a different job.
The final load reads the parent allocation at index 5. The view
and that allocation refer to the same memory.

Now change just `tensor.extract %updated` to `tensor.extract %data`
and rerun both commands. This pipeline returns **15**. In this
revision `ndarray.insert_slice` is declared `Pure` at the tensor
level. When its result goes unused, the update can disappear
before bufferization. The in-place rule describes **how a live
update is implemented**. It does not turn the old SSA name into
a variable that automatically denotes the new tensor. Follow
the result when expressing the dependency.

This small driver stops after one call. For a long-running
program also plan who releases each allocated buffer. A subview
is not a second allocation to free.

## Sources and tests

- [Dialect definitions](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/include/imex/Dialect/NDArray/IR/NDArrayOps.td)
- [Partial conversion and special handling of constant bases](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Conversion/NDArrayToLinalg/NDArrayToLinalg.cpp#L411)
- [How a live slice update becomes a write into a subview](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Dialect/NDArray/Extensions/BufferizableOpInterfaceImpl.cpp)
- [Dynamic offsets, array writes and scalar broadcasts](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Dialect/NDArray/Transforms/bufferize.mlir)
- [Placement examples](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Dialect/NDArray/Transforms/AddGPURegions.mlir)
