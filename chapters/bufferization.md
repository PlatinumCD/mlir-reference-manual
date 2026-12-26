# `bufferization` Dialect

A caller hands us space for eight output pixels. Our job is to fill
them all with the same value. After lowering we find a second
eight-pixel buffer, a fill, and a copy back to the caller. The
answer is right, but why did we write every pixel twice?

[Bufferization as a compiler process](terminology/bufferization.md)
is about finding storage for tensor values. The `bufferization`
**dialect** gives the program ways to express where that storage
can come from, where a result must end up and what aliases the
compiler is allowed to assume. The order in which we supply those
facts can determine whether we pay for a temporary.

## Read the output requirement backward

Open [paint.mlir](../examples/paint.mlir).

```mlir
func.func @paint(%dst: memref<8xf32>, %v: f32) {
  %empty = tensor.empty() : tensor<8xf32>
  %painted = linalg.fill ins(%v : f32) outs(%empty : tensor<8xf32>) -> tensor<8xf32>
  bufferization.materialize_in_destination %painted in restrict writable %dst
      : (tensor<8xf32>, memref<8xf32>) -> ()
  return
}
```

Read the last operation before the return first. Whatever strategy
we choose, the result must be in `%dst` when we finish.
`bufferization.materialize_in_destination` states that requirement.
The caller has already allocated the buffer.

The fill uses `%empty` as a destination with the right shape.
`tensor.empty` provides no useful initial pixel values. That is
safe here because `linalg.fill` overwrites every position. A
reduction that adds into its destination would need actual initial
values instead.

## Compare three stopping points

First, ask One-Shot Bufferize to work with the chain as written.

```bash
mlir-opt examples/paint.mlir --one-shot-bufferize
```

The pass finds the fill's immediate destination, allocates storage
for it, fills that allocation, and emits a copy into `%dst`. There
is no proof in the final copy alone that we wanted an *independent*
intermediate value. We might be able to arrange a more useful
destination earlier.

```bash
mlir-opt examples/paint.mlir --eliminate-empty-tensors
```

Look at the new input to `linalg.fill`. The compiler has worked
backward from the required destination. It introduces a tensor
view of the caller's buffer.

```mlir
%t = bufferization.to_tensor %dst restrict writable
    : memref<8xf32> to tensor<8xf32>
```

The old empty operation can still appear before cleanup. Check its
**users**. The fill now targets `%t`, giving bufferization a concrete
storage candidate. Finish the experiment.

```bash
mlir-opt examples/paint.mlir --eliminate-empty-tensors \
  --one-shot-bufferize --canonicalize
```

```mlir
func.func @paint(%dst: memref<8xf32>, %v: f32) {
  linalg.fill ins(%v : f32) outs(%dst : memref<8xf32>)
  return
}
```

The output has no extra allocation and no copy. Without the final
cleanup you may see a copy from `%dst` to itself. That is a good
reason to inspect intermediate IR: the pass that allowed storage
reuse and the pass that removed the redundant operation are
different passes.

## What the two keywords promise

`writable` tells the compiler the buffer may be written. It is
required for the buffer destination in this operation.
`restrict` rules out competing restricted tensor boundaries for the
same buffer or its aliases under the operation's contract. That
lets empty-tensor elimination transfer the restriction to a newly
created `to_tensor`. It does not make two overlapping subviews
physically independent.

Remove only `restrict` and run the full experiment again. This
build retains the allocation and copy. The compiler has less
evidence. Do not add the keyword just to get the faster output.
Check the other ways that storage enters tensor IR, including
[aliased views](memref.md), before making the promise.

## Who frees the temporary?

Run a version that deliberately keeps the first allocation.

```bash
mlir-opt examples/paint.mlir --one-shot-bufferize \
  --buffer-deallocation-pipeline --canonicalize
```

Find `memref.dealloc` after the copy. It frees the temporary,
not the caller's buffer. Eliminating a temporary and managing its
lifetime are independent ways to improve a lowering. When a buffer
escapes through a return or has aliases, lifetime decisions can be
considerably more involved than this local example.

## Core concepts

### Tensor Values versus Buffers

A tensor SSA value represents a value. A memref represents storage. Bufferization
asks: which tensor values can share the same storage, and where must the
compiler allocate or copy?

For example, an operation in destination-passing style already receives a
destination tensor. If analysis proves it is safe, the result can reuse the
destination buffer. Otherwise, the compiler may need a new allocation. Whether it must copy
old contents depends on what the operation reads and overwrites.

### One-Shot Bufferize

One-Shot Bufferize is the main analysis and rewrite pass. It analyzes SSA
use-def chains of tensor values, decides which operands can bufferize in place,
and rewrites tensor IR to buffer IR.

Read the in-place decision on the destination operand:

- In-place means a tensor result reuses an existing destination buffer.
- Out-of-place means the result uses different storage. A complete
  overwrite can avoid copying initial values.

Read-after-write conflicts are the classic reason an operand cannot bufferize
in place.

### Destination-Passing Style

One-Shot Bufferize is designed around ops that carry their destination as an
operand. `tensor.insert` is the simplest example: the inserted element updates a
destination tensor and returns an updated tensor value. Many `linalg` ops also
have `outs` operands and fit this model well.

### Bufferization Boundaries

`bufferization.to_tensor` and `bufferization.to_buffer` are boundary ops. They
keep IR valid while part of a program is still tensor-based and another part is
buffer-based.

They are usually temporary. A complete bufferization pipeline should fold or
lower them away unless partial bufferization is intentionally being used.

### Ownership and Deallocation

Allocating buffers is only half the problem. A compiler also needs to deallocate
them exactly once and not before their last use.

The ownership-based deallocation pipeline inserts ownership information and
`bufferization.dealloc` ops. Later passes simplify those ops and lower them to
`memref.dealloc`, `scf.if`, helper functions, and related IR.

### Interfaces

The bufferization infrastructure is interface-driven:

- `BufferizableOpInterface` tells One-Shot Bufferize how an op reads, writes,
  aliases, and bufferizes tensor operands/results.
- `AllocationOpInterface` lets allocation-like ops build compatible dealloc and
  clone operations.
- `BufferDeallocationOpInterface` and `BufferViewFlowOpInterface` support
  ownership and alias reasoning.
- `TensorLikeType` and `BufferLikeType` type interfaces allow custom tensor-like
  and buffer-like types to participate in the machinery.

This is why many dialects can participate in bufferization without being in the
`bufferization` dialect.

## Operations

::: {.op-index dialect="bufferization"}
:::

The six operations separate allocation, ownership and changes of representation.

| Operation | Purpose |
| --- | --- |
| `bufferization.alloc_tensor` | Creates a tensor value that bufferizes to a fresh buffer allocation. |
| `bufferization.dealloc` | Ownership-aware deallocation of memrefs with retained-alias checks. |
| `bufferization.dealloc_tensor` | Tensor-level deallocation marker, especially relevant for sparse storage. |
| `bufferization.materialize_in_destination` | Requires a source tensor to materialize in a destination tensor or memref. |
| `bufferization.to_buffer` | Returns the future buffer of a tensor-like value. |
| `bufferization.to_tensor` | Wraps a buffer-like value as a tensor-like value. |

### `bufferization.alloc_tensor`

`alloc_tensor` creates a tensor value that always bufferizes to a new buffer
allocation. It is not a normal tensor compute op; it is a bufferization anchor.

It is useful when you need to force a fresh use-def chain so One-Shot Bufferize
does not try to reuse some other buffer.

Important details:

- Dynamic sizes are listed as operands.
- A `copy(...)` operand can initialize the new allocation from an existing
  tensor.
- `memory_space` can control the memory space of the eventual buffer.
- `size_hint` is used for sparse tensors.
- If there is no `copy`, reading the result before writing to it observes
  undefined contents.

### `bufferization.dealloc`

`dealloc` is not just `memref.dealloc` with a different name. It can take:

- Memrefs to deallocate.
- Boolean ownership conditions.
- Retained memrefs that must stay alive.

It returns updated ownership conditions for retained memrefs. This lets the
deallocation pipeline model aliasing and avoid both leaks and double frees.

### `bufferization.dealloc_tensor`

`dealloc_tensor` is a tensor-world deallocation marker. In dense cases it lowers
toward `memref.dealloc` during bufferization. For sparse tensors it releases
the underlying sparse storage format.

Most users do not need to insert it when using One-Shot Bufferize plus the
deallocation pipeline.

### `bufferization.materialize_in_destination`

This op says that the data of a source tensor must materialize in a particular
destination. The destination can be another tensor or a memref.

With a tensor destination, the op returns an updated destination tensor. With a
memref destination, it has no result and writes into the buffer.

This op is useful when a transformation knows where a result should go and wants
to preserve that placement through bufferization.

### `bufferization.to_tensor`

`to_tensor` creates a tensor-like value from a buffer-like value. It is often
used at a boundary where buffer IR is made visible to tensor IR.

Important attributes:

- `restrict` promises that this is the only tensor access path to that buffer or
  an alias of it. One-Shot Bufferize requires `restrict` for supported
  `to_tensor` uses.
- `writable` marks the resulting tensor as writable. Without it, writes through
  that tensor generally bufferize out of place.

Incorrect `restrict` usage can lead to incorrect bufferization.

### `bufferization.to_buffer`

`to_buffer` returns the future buffer of a tensor-like value. It is a specialized
materialization boundary, similar in spirit to an `unrealized_conversion_cast`
but with bufferization-specific meaning.

The optional `read_only` attribute tells bufferization that aliases of the
returned buffer will not be written.

## Transformations

### Main Bufferization Passes

| Pass | Purpose |
| --- | --- |
| `-one-shot-bufferize` | Analyze tensor SSA use-def chains and rewrite bufferizable tensor IR to buffer IR. |
| `-empty-tensor-to-alloc-tensor` | Replace `tensor.empty` with `bufferization.alloc_tensor`. |
| `-eliminate-empty-tensors` | Try to remove `tensor.empty` by reusing destination subsets. |
| `-ownership-based-buffer-deallocation` | Insert ownership-aware deallocation operations for allocated buffers. |
| `-buffer-deallocation-simplification` | Use static alias information to simplify `bufferization.dealloc`. |
| `-bufferization-lower-deallocations` | Lower `bufferization.dealloc` to `memref.dealloc` plus control flow/helper code. |
| `-optimize-allocation-liveness` | Move deallocations closer to the last use of an allocation. |

### Allocation Placement and Calling Convention Passes

| Pass | Purpose |
| --- | --- |
| `-buffer-hoisting` | Move allocations upward into common dominators and out of nested regions. |
| `-buffer-loop-hoisting` | Move allocations out of loop nests. |
| `-promote-buffers-to-stack` | Convert selected heap allocations to stack allocations. |
| `-buffer-results-to-out-params` | Convert memref function results to output parameters. |
| `-drop-equivalent-buffer-results` | Remove memref results that are equivalent to function block arguments. |

### Deallocation Pipeline

The registered pipeline is:

```text
-buffer-deallocation-pipeline
```

The default pipeline expands reallocs, canonicalizes, runs ownership-based
buffer deallocation, canonicalizes again, simplifies deallocations, lowers
deallocations, runs CSE, and canonicalizes again.

Conceptually:

```text
bufferized memref IR
  -> ownership-based-buffer-deallocation
  -> buffer-deallocation-simplification
  -> bufferization-lower-deallocations
  -> memref.dealloc and helper control flow
```

One-Shot Bufferize does not deallocate the buffers it allocates. A realistic
pipeline usually runs deallocation after One-Shot Bufferize.

### Transform Dialect Operations

The bufferization extension to the Transform dialect provides:

| Transform op | Purpose |
| --- | --- |
| `transform.bufferization.buffer_loop_hoisting` | Apply buffer loop hoisting to targeted payload IR. |
| `transform.bufferization.eliminate_empty_tensors` | Apply empty tensor elimination to targeted payload IR. |
| `transform.bufferization.empty_tensor_to_alloc_tensor` | Rewrite targeted `tensor.empty` ops to `bufferization.alloc_tensor`. |
| `transform.bufferization.one_shot_bufferize` | Run configurable One-Shot Bufferize from a transform script. |

These are not operations in the `bufferization` dialect. They are Transform
dialect operations that control bufferization passes.

## Conversions and lowering

### Tensor IR to Buffer IR

The main path is:

```text
tensor/linalg/vector/etc.
  -> -one-shot-bufferize
  -> memref operations plus temporary bufferization boundaries
```

Only operations that implement `BufferizableOpInterface` are bufferized. If
`allow-unknown-ops` is enabled, unknown operations are wrapped with
`bufferization.to_buffer` and `bufferization.to_tensor` at boundaries.

### Bufferization Dialect to MemRef

The cleanup conversion is:

```text
-convert-bufferization-to-memref
```

At this [revision of the pass](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td#L298)
the conversion lowers **only** `bufferization.dealloc`. Despite
its broad name it does not bufferize a tensor program, analyze
ownership or repair a leak. A surviving `bufferization.to_tensor`
needs attention earlier in the pipeline. Check whether all its
users were bufferized and both sides of a conversion agree.

### Deallocation Lowering

The deallocation path is:

```text
bufferization.dealloc
  -> -buffer-deallocation-simplification
  -> -bufferization-lower-deallocations
  -> memref.dealloc, scf.if, arith checks, and helper functions
```

The key idea is that `bufferization.dealloc` can express alias-aware ownership
logic. `memref.dealloc` is the final primitive deallocation operation.

## More examples

### Tensor and Buffer Boundary

```mlir
func.func @tensor_buffer_boundary(%m: memref<4xf32>,
                                  %f: f32,
                                  %i: index) -> tensor<4xf32> {
  %t = bufferization.to_tensor %m restrict writable
    : memref<4xf32> to tensor<4xf32>
  %updated = tensor.insert %f into %t[%i] : tensor<4xf32>
  return %updated : tensor<4xf32>
}
```

The `restrict writable` boundary tells One-Shot Bufferize that `%t` is the
tensor view of `%m` and can be written through.

### Forcing a Fresh Tensor Allocation

```mlir
func.func @allocate_tensor(%d0: index,
                           %src: tensor<?xf32>) -> tensor<?xf32> {
  %scratch = bufferization.alloc_tensor(%d0) : tensor<?xf32>
  %copy = bufferization.alloc_tensor() copy(%src) : tensor<?xf32>
  return %scratch : tensor<?xf32>
}
```

`%scratch` bufferizes to a new uninitialized buffer. `%copy` bufferizes to a new
buffer initialized from `%src`.

### Materializing into a Destination Buffer

```mlir
func.func @materialize(%src: tensor<?xf32>, %dest: memref<?xf32>) {
  bufferization.materialize_in_destination %src in restrict writable %dest
    : (tensor<?xf32>, memref<?xf32>) -> ()
  return
}
```

This says that `%src` must be materialized in `%dest`.

### Ownership-Aware Deallocation

```mlir
func.func @dealloc_example(%a: memref<4xf32>,
                           %retain: memref<4xf32>,
                           %own: i1) -> i1 {
  %new_own = bufferization.dealloc (%a : memref<4xf32>) if (%own)
    retain (%retain : memref<4xf32>)
  return %new_own : i1
}
```

The deallocation happens only if `%own` is true and `%a` is not retained through
an alias. The returned value is the updated ownership condition for `%retain`.

### Request an independent copy

Older dumps can contain `bufferization.clone`. That operation
is absent from the source revision used here. If you need a
second, **independently writable** array after bufferization,
express that stronger requirement with an allocation and copy:

```mlir
func.func @independent(%m: memref<?xf32>) -> memref<?xf32> {
  %c0 = arith.constant 0 : index
  %n = memref.dim %m, %c0 : memref<?xf32>
  %copy = memref.alloc(%n) : memref<?xf32>
  memref.copy %m, %copy : memref<?xf32> to memref<?xf32>
  return %copy : memref<?xf32>
}
```

The load of the length is necessary because `?` is a property
of the type, not a runtime allocation size. Changing the first
element through the new reference cannot update the source.
This function transfers responsibility for releasing the new
allocation to its caller. In tensor IR, a fresh
`bufferization.alloc_tensor` with a copy operand lets the
bufferizer handle the transition. Don't add a copy just to
change how the same storage is viewed.

## A practical pipeline

A typical tensor-to-buffer pipeline has this shape:

```text
canonicalize/cse
empty-tensor elimination or empty-tensor-to-alloc-tensor
one-shot-bufferize
canonicalize/cse
buffer-deallocation-pipeline
convert-bufferization-to-memref
canonicalize/cse
lower memref/control-flow/etc. toward the target
```

The exact order varies by project, but two rules are stable:

- Run the main bufferization step before expecting tensor IR to become memref
  IR.
- Run deallocation after bufferization if One-Shot Bufferize introduced
  allocations.

## Compare a fill with a partial update

Replace the thought experiment with one corrected pixel out of eight.
If the other seven must keep their previous values, filling a fresh
allocation at one position is insufficient. You must start with the
previous contents or arrange for safe in-place reuse. If the old image
is still needed, reusing its only storage may be wrong as well.

Use the [two-version experiment](terminology/bufferization.md) to
inspect that conflict. When investigating a copy, distinguish a
missing destination from a real need to preserve old data. They
look alike in the lowered IR but call for different fixes.

## Common mistakes

- One-Shot Bufferize does not insert final deallocations. Use the deallocation
  pipeline after it.
- `tensor.empty` has unspecified contents. It may bufferize directly
  to an allocation here. Eliminating it first can avoid that allocation;
  `empty-tensor-to-alloc-tensor` instead makes the allocation explicit.
- `to_tensor restrict` is a promise. If the same buffer is exposed through
  another aliasing `to_tensor restrict`, bufferization can be wrong.
- `writable` affects in-place decisions. Without it, writes through a tensor
  boundary may be forced out of place.
- `bufferization.dealloc` can be expensive before simplification because it may
  encode runtime alias checks.
- Bufferization is interface-driven. If a dialect op does not implement
  `BufferizableOpInterface`, One-Shot Bufferize either fails or leaves boundary
  ops when `allow-unknown-ops` is enabled.
- Function boundary bufferization is useful but constrained. Recursive call
  graphs, external tensor-returning functions, and complex multi-block cases
  are not generally supported by the experimental path.

## Source references

Important source files in the LLVM tree:

- [`mlir/include/mlir/Dialect/Bufferization/IR/BufferizationBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/IR/BufferizationBase.td) defines the
  dialect and dialect-level attributes.
- [`mlir/include/mlir/Dialect/Bufferization/IR/BufferizationOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/IR/BufferizationOps.td) defines the
  seven core operations.
- [`mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td)
  defines the core One-Shot Bufferize interface.
- [`mlir/include/mlir/Dialect/Bufferization/IR/AllocationOpInterface.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/IR/AllocationOpInterface.td)
  defines allocation-related hooks used by deallocation and hoisting.
- [`mlir/include/mlir/Dialect/Bufferization/IR/BufferizationTypeInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/IR/BufferizationTypeInterfaces.td)
  defines tensor-like and buffer-like type interfaces.
- [`mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.td) declares the
  bufferization and deallocation passes.
- [`mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp) implements
  One-Shot analysis.
- [`mlir/lib/Dialect/Bufferization/Transforms/Bufferize.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Bufferization/Transforms/Bufferize.cpp) implements common
  bufferization rewriting support.
- [`mlir/lib/Dialect/Bufferization/Transforms/OwnershipBasedBufferDeallocation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Bufferization/Transforms/OwnershipBasedBufferDeallocation.cpp)
  implements ownership-based deallocation.
- [`mlir/lib/Dialect/Bufferization/Pipelines/BufferizationPipelines.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Bufferization/Pipelines/BufferizationPipelines.cpp)
  registers `buffer-deallocation-pipeline`.
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td) declares
  `convert-bufferization-to-memref`.
- [`mlir/include/mlir/Dialect/Bufferization/TransformOps/BufferizationTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Bufferization/TransformOps/BufferizationTransformOps.td)
  defines the Transform dialect operations for bufferization.
- [`mlir/test/Dialect/Bufferization/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Bufferization) contains operation and pass tests.
