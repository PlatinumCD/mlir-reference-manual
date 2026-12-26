# Intel IMEX `distruntime` Dialect

Transposing a small matrix can be as cheap as swapping two
strides. Transposing a *distributed* matrix can require waiting
for another machine. Shape alone will not tell you the cost.
Ask **who owns each element before and after the operation**.

IMEX uses `distruntime` at the point where a compiler can
describe each participant's piece of a larger tensor, but still
wants the runtime to decide how to move the data. Read this
after [sharding](shard.md) if you want to follow an ownership
decision toward executable code.

## Transpose without losing half the data

Two processes, called ranks 0 and 1, split a four-by-two
matrix by rows. Both run the same algorithm on different data.
That is the idea behind single program, multiple data (SPMD).

| Global row | Column 0 | Column 1 | Input owner |
|--:|--:|--:|:--|
| 0 | 1 | 2 | Rank 0 |
| 1 | 3 | 4 | Rank 0 |
| 2 | 5 | 6 | Rank 1 |
| 3 | 7 | 8 | Rank 1 |

The new matrix has two rows of four elements. Split it by rows
again, one row per rank. Rank 0 now needs `[1, 3, 5, 7]` and
rank 1 needs `[2, 4, 6, 8]`. A local transpose on rank 0 only
produces `[[1, 3], [2, 4]]`. No choice of stride through those
four values can produce 5 or 7.

Track just the value 6. It starts at global coordinate `(2, 1)`,
which is local `(0, 1)` on rank 1. It ends at global `(1, 2)`,
local `(0, 2)` on **the same rank**. In contrast, 5 starts next to
6 but ends up on rank 0. Each participant keeps two elements and
needs two from its peer. With 64-bit values that is **16 bytes of
remote payload per rank**, excluding protocol overhead. It is a
data requirement, not a prediction of packet counts.

## Read the request from the first rank

[transpose-shard.mlir](../examples/ecosystem/transpose-shard.mlir)
builds rank 0's local tensor from four arguments. Supply 1, 2,
3 and 4 mentally. The other rank's numbers never appear here.

```mlir
func.func @row0(%a: i64, %b: i64, %c: i64, %d: i64) -> tensor<?x?xi64> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %local = tensor.from_elements %a, %b, %c, %d : tensor<2x2xi64>
  %ready, %row = distruntime.copy_permute team 22 : i64 %local
      g_shape %c4, %c2 l_offs %c0, %c0
      to n_offs %c0, %c0 n_shape %c1, %c4 axes [1, 0]
      : (tensor<2x2xi64>, index, index, index, index,
         index, index, index, index)
      -> (!distruntime.asynchandle, tensor<?x?xi64>)
  "distruntime.wait"(%ready) : (!distruntime.asynchandle) -> ()
  return %row : tensor<?x?xi64>
}
```

| Field | Rank 0 | Rank 1 | Coordinates in |
|:--|:--|:--|:--|
| `g_shape` | `4,2` | `4,2` | Whole input |
| `l_offs` | `0,0` | `2,0` | Origin of this input shard |
| `axes` | `[1,0]` | `[1,0]` | Input axes in output order |
| `n_offs` | `0,0` | `1,0` | Origin of this output shard |
| `n_shape` | `1,4` | `1,4` | Size of this output shard |

The input type gives the **local** size. The axes determine
the new **global** size, `2,4`. Confusing it with `n_shape`
would ask each rank for the entire answer. Team 22 is an
identifier shared by the participants, not the rank, a group
size or an axis.

The operation has two results for a reason. `%row` identifies
what to return; `%ready` identifies what to wait for. Independent
work can go between the copy and the wait. Reading `%row` there
would rely on data that might still be in flight. The quoted
spelling of `"distruntime.wait"` is MLIR's generic operation
syntax.

## Types and Interfaces

`!distruntime.asynchandle` is the custom type used to represent an asynchronous operation or communication handle. The type is opaque: the dialect does not define how it is implemented. The runtime lowering gives it concrete meaning.

`AsyncOpInterface` marks asynchronous operations and exposes the values that depend on completion. In this revision, `distruntime.copy_reshape` and `distruntime.copy_permute` implement the interface and report their output tensor as dependent.

The main data payloads are ranked tensors. Shape and offset information is passed as variadic `index` operands. The `team` is an attribute, commonly shown as an integer attribute in tests, such as `team 22 : i64`. It is up to the lowering and runtime to interpret the team identifier.

## Operation reference

::: {.op-index dialect="distruntime"}
:::

### `distruntime.copy_reshape`

`distruntime.copy_reshape` copies the necessary data from the local part of a distributed input tensor into the locally owned part of a reshaped distributed output tensor. The local input data is not modified.

The operation takes:

- `team`, the distributed team owning the array,
- `lArray`, the locally owned input tensor,
- `gShape`, the global input shape,
- `lOffsets`, the input local offsets in the global input,
- `ngShape`, the new global output shape,
- `nlOffsets`, the local offsets in the new output,
- `nlShape`, the local output shape.

It returns an async handle and the new local tensor:

```text
!distruntime.asynchandle, tensor<...>
```

Read this as "start the distributed copy needed for reshape, give me a handle for completion, and give me the local output value that depends on that completion."

The operation has a canonicalization pattern that can refine dynamically shaped result tensors to more static shapes when `nlShape` provides that information. It inserts a new operation with the refined type and casts back to the original type if needed.

### `distruntime.copy_permute`

`distruntime.copy_permute` copies the necessary data from the local part of a distributed input tensor into the locally owned part of a permuted distributed output tensor. The local input data is not modified.

The operation takes:

- `team`, the distributed team owning the array,
- `lArray`, the locally owned input tensor,
- `gShape`, the global input shape,
- `lOffsets`, the input local offsets,
- `nlOffsets`, the output local offsets,
- `nlShape`, the output local shape,
- `axes`, a dense integer array attribute describing the permutation.

It returns an async handle and the new local tensor.

`distruntime.copy_permute` has two important canonicalization patterns. One refines dynamically shaped result types using the known output local shape. The other folds a producer `tensor.cast` into the operation when the cast can be folded into the consumer, reducing unnecessary cast noise before lowering.

### `distruntime.wait`

`distruntime.wait` waits for an asynchronous DistRuntime operation to finish. It accepts a `!distruntime.asynchandle` and returns no results.

The semantic rule is simple: results of an asynchronous operation must be preceded by a wait before first use or consumption. In practice, this is the operation that makes async dependencies explicit in the IR.

## Transformations and conversions

`lower-distruntime-to-idtr` lowers DistRuntime operations to calls into IDTR, the Intel Distributed Tensor Runtime. The pass also inserts private runtime function declarations at module scope.

For `distruntime.wait`, the lowering creates a call to `_idtr_wait`.

For `distruntime.copy_reshape`, the lowering:

- creates an output tensor with `tensor.empty`,
- converts shape and offset operands into unranked memref descriptors,
- converts the input and output tensors into unranked memref descriptors using IMEX NDArray utilities,
- selects the element-typed IDTR function name such as `_idtr_copy_reshape_i64`,
- calls that runtime function,
- replaces the operation with the returned handle and the new output tensor.

For `distruntime.copy_permute`, the lowering is similar. It creates the output tensor, converts shape, offset, input, output, and axes data into runtime-call operands, selects a typed function name such as `_idtr_copy_permute_i64`, and replaces the operation with the runtime handle and output tensor.

The pass inserts declarations for several runtime entry points, including `_idtr_nprocs`, `_idtr_prank`, typed `_idtr_reduce_all_*` declarations, typed `_idtr_copy_reshape_*` declarations, `_idtr_update_halo_*` declarations, `_idtr_wait`, and typed `_idtr_copy_permute_*` declarations. Some of those declarations support the broader runtime interface even if the dialect only lowers reshape, permute, and wait.

## Inspect two different outcomes

Run both commands **on the original input**. They answer
different questions.

```bash
imex-opt examples/ecosystem/transpose-shard.mlir --canonicalize
imex-opt examples/ecosystem/transpose-shard.mlir \
  --lower-distruntime-to-idtr -o calls.mlir
```

**What is known at compile time?** In the first output,
`n_shape` has become `tensor<1x4xi64>` on the copy result.
A `tensor.cast` keeps the dynamic return type of the function.
The cast changes the type information, not the availability
of 5 and 7. The wait still matters.

**What must run?** In `calls.mlir` skip the private declarations
and find `@row0`. Follow the operand of `call @_idtr_wait`
back to `call @_idtr_copy_permute_i64`. It is an `i64` handle.
The data itself goes through a separate output descriptor.
The function returns the tensor associated with that storage,
not the integer returned by the runtime call.

On the pinned build, running canonicalization **before** this
IDTR lowering produces a verifier diagnostic: `tensor.empty`
receives two dynamic sizes for a now-static shape. This is
a limitation of that lowering, not evidence that the transpose
requires a different local shape. Keep the two experiments
separate. Neither command starts a second rank or supplies a
runtime. The rows above are the expected ownership calculation.

Finally, change the *output partition* on paper. Give rank 0
both rows of the first two columns, and rank 1 both rows of
the last two columns. Each rank can now transpose just its
own square. This is why a compiler choosing the next layout
can save more communication than one optimizing the local
transpose alone.

## Sources and tests

- [Dialect definitions](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/include/imex/Dialect/DistRuntime/IR/DistRuntimeOps.td)
- [Shape refinement and folding](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Dialect/DistRuntime/IR/CopyPermuteOp.cpp)
- [Reshape and permutation call signatures](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/test/Dialect/DistRuntime/Transforms/DistRuntimeToIDTR.mlir)
- [Output descriptors and runtime declarations](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/lib/Dialect/DistRuntime/Transforms/DistRuntimeToIDTR.cpp)
- [Broader proposal](https://github.com/intel/mlir-extensions/blob/5ffe22e0705cea0024c6040395df276b25c3f60e/docs/rfcs/DistRuntimeDialect.md) The RFC discusses further collectives; a runtime declaration alone does not define a dialect operation.
