# `nvgpu` Dialect

A warp is going to multiply a `16 x 16` matrix by a `16 x 8`
matrix. The first operand you see in the IR is a vector with only
**eight** elements. Did an optimization lose the rest of the
matrix?

No. You are reading the *piece held by one thread* of a cooperative
instruction. NVGPU lets a compiler express decisions such as
“use this NVIDIA matrix instruction” or “stage this tile through
shared memory” while still working with MLIR vectors, memrefs
and explicit dependency tokens. A [Linalg contraction](linalg.md)
can describe the mathematics without committing to any of that.
[NVVM](nvvm.md) will go further and name the low-level operand
groups, registers and intrinsics.

## Account for every element before reading the layout

Open [mma.mlir](../examples/mma.mlir). Its function is an
instruction-level test, not a stand-alone kernel. A participating
warp of 32 threads needs to supply the fragments in the layout
required by this particular form of `mma.sync`.

```mlir
func.func @mma_sync(%arg0: vector<4x2xf16>,
                    %arg1: vector<2x2xf16>,
                    %arg2: vector<2x2xf16>) -> vector<2x2xf16> {
  %d = nvgpu.mma.sync(%arg0, %arg1, %arg2) mmaShape = [16, 8, 16] :
    (vector<4x2xf16>, vector<2x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  return %d : vector<2x2xf16>
}
```

The operation computes `D = A * B + C`. Read `mmaShape` as
`[M, N, K]`, **not** as the three dimensions of one tensor. The
inner dimension `K` is reduced. For a fixed row and column of D,
multiply 16 corresponding pairs, accumulate and include the
original C entry. If every element of A is 1, every element of B
is 2, and C starts at 3, each resulting entry should be 35.

| Matrix | Logical shape | Values in a lane's fragment | Across 32 lanes |
|---|---|---|---|
| A | 16 by 16 | `4 * 2 = 8` | 256 |
| B | 16 by 8 | `2 * 2 = 4` | 128 |
| C or D | 16 by 8 | `2 * 2 = 4` | 128 |

This accounting catches a wrong shape, but it **cannot** catch
all wrong layouts. An arbitrary eight values per lane still adds
up to 256. If two rows are exchanged, the constant-valued test
also passes. A second test can use an identity matrix for A, a
different small value at each position of B, and zero C. The
expected D now reproduces B, so misplaced values become visible.
Use small exactly representable values when debugging layout;
save rounding tests for a separate experiment.

## Watch the fragment become operands

```bash
mlir-opt examples/mma.mlir --convert-nvgpu-to-nvvm
```

Find the one `nvvm.mma.sync`. In this lowering, A becomes four
two-half vectors, B becomes two, and C becomes two. The output
also gives the row and column layouts. Trace an `llvm.extractvalue`
on each side of the instruction. On the way in, it separates a
fragment into arguments. On the way out, it unpacks the returned
structure to rebuild a result with the expected type.

The casts next to the function signature are useful evidence:
this pass changed the instruction before converting the enclosing
function. Finish the boundary conversion in this example with:

```bash
mlir-opt examples/mma.mlir --convert-nvgpu-to-nvvm --convert-to-llvm \
  --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir
```

Look for `llvm.nvvm.mma.m16n8k16.row.col.f16.f16`. Translation
establishes a path to an intrinsic. It has not checked that a
particular device supports it or that the calling kernel supplies
the right values in all participating lanes.

## Core concepts

### NVGPU is Not NVVM

`nvgpu` is NVIDIA-specific, but it is still higher-level than `nvvm`.

The `nvvm` dialect is closer to NVVM IR, LLVM intrinsics, and PTX instructions.
The `nvgpu` dialect keeps operations closer to MLIR's structured world. For
example, `nvgpu.ldmatrix` still reads from a `memref` and returns a `vector`,
while the corresponding lower-level operation is tied more directly to NVVM/PTX
instruction forms.

This makes `nvgpu` a useful compiler staging point.

### Memory Spaces Matter

Many `nvgpu` operations care deeply about memory space.

Shared memory is represented either by the numeric NVVM shared memory space
`3` or by `#gpu.address_space<workgroup>`. Global memory commonly uses numeric
space `1`. Async copies usually move from global memory to shared memory. TMA
loads also move data into shared memory, and mbarriers live in shared memory.

If a memref is in the wrong memory space, the IR may parse but fail verification
or fail to lower into the intended NVIDIA instruction.

### Async Copy Tokens and Groups

`nvgpu.device_async_copy` starts a device-side asynchronous copy and returns a
`!nvgpu.device.async.token`.

`nvgpu.device_async_create_group` groups one or more copy tokens. The group
token is then passed to `nvgpu.device_async_wait`. This token chain makes the
ordering explicit in SSA form.

The important beginner idea is that the copy does not block immediately. You
must group it and wait at a point where the copied data is required.

### Matrix Fragments

`nvgpu.ldmatrix`, `nvgpu.mma.sync`, and `nvgpu.mma.sp.sync` represent
warp-level matrix operations. Their operands are not whole logical matrices in
the high-level sense. They are per-thread fragments that collectively represent
a warp-level operation.

This is why the vector shapes can look small. A type such as `vector<4x2xf16>`
is the fragment owned by one thread, not the full matrix tile handled by the
warp.

### Mbarriers

An mbarrier is a shared-memory synchronization object used by newer NVIDIA
asynchronous mechanisms. The dialect models groups of mbarriers with
`!nvgpu.mbarrier.group<memorySpace = ...>`, individual barrier actions, and
tokens such as `!nvgpu.mbarrier.token`.

You create the group, initialize a barrier with an expected thread count,
arrive at it, and test or wait for phase completion.

### Tensor Memory Accelerator

TMA uses a tensor map descriptor to describe tiled memory movement. In MLIR this
is represented by `!nvgpu.tensormap.descriptor<...>`.

The descriptor carries the tensor memref type and layout controls:

- `swizzle`: `none`, `swizzle_32b`, `swizzle_64b`, or `swizzle_128b`.
- `l2promo`: `none`, `l2promo_64b`, `l2promo_128b`, or `l2promo_256b`.
- `oob`: `zero` or `nan` for out-of-bounds fill behavior.
- `interleave`: `none`, `interleave_16b`, or `interleave_32b`.

TMA loads use mbarriers for completion tracking.

### Warpgroup MMA

Warpgroup MMA, or WGMMA, is larger than normal warp-level MMA. It represents a
cooperative matrix multiply across a warpgroup.

The dialect models WGMMA with:

- `!nvgpu.warpgroup.descriptor<tensor = ...>` for shared-memory matrix
  descriptors.
- `!nvgpu.warpgroup.accumulator<fragmented = vector<...>>` for distributed
  accumulator fragments.
- Operations that initialize, execute, and store the accumulator.

## Operations

::: {.op-index dialect="nvgpu"}
:::

### Device Async Copy Operations

- `nvgpu.device_async_copy` starts an asynchronous device-side copy from source
  memory to destination memory, usually global to shared. It returns a
  `!nvgpu.device.async.token`.
- `nvgpu.device_async_create_group` groups one or more async copy tokens into a
  group token.
- `nvgpu.device_async_wait` waits for one or more async groups. Its optional
  `numGroups` attribute can express a wait that allows a bounded number of
  groups to remain in flight.

These operations usually appear after vector transfers have been mapped to a
GPU memory movement pattern.

### Matrix Fragment and MMA Operations

- `nvgpu.ldmatrix` loads a matrix fragment from shared memory into vector
  registers. It is the structured NVGPU counterpart to NVIDIA `ldmatrix`.
- `nvgpu.mma.sync` represents warp-level dense matrix multiply-accumulate.
- `nvgpu.mma.sp.sync` represents warp-level sparse matrix multiply-accumulate
  with structured sparse metadata.

- `nvgpu.mma.block_scale` includes scale information for blocks
  of input elements. Inspect the scales as well as the packed
  data when two products disagree.

For the dense and sparse synchronous forms, the `mmaShape`
attributes describe the warp-level MMA shape, while their vector operands
describe per-thread fragments.

### Mbarrier Operations

- `nvgpu.mbarrier.create` creates one or more shared-memory mbarrier objects.
- `nvgpu.mbarrier.get` gets a pointer-like value for a specific barrier in a
  barrier group.
- `nvgpu.mbarrier.init` initializes a barrier with an expected participant
  count.
- `nvgpu.mbarrier.arrive` records arrival and returns an
  `!nvgpu.mbarrier.token`.
- `nvgpu.mbarrier.arrive.nocomplete` records arrival without completing the
  current phase.
- `nvgpu.mbarrier.arrive.expect_tx` increases the transaction count expected by
  a barrier.
- `nvgpu.mbarrier.test.wait` tests whether the current barrier phase has
  completed.
- `nvgpu.mbarrier.try_wait.parity` waits for a phase parity with a tick limit.

Mbarriers are low-level synchronization objects. They are easy to misuse if the
program does not maintain the expected phase and transaction discipline.

### Tensor Memory Accelerator Operations

- `nvgpu.tma.create.descriptor` creates a tensor map descriptor for a tiled
  memory region.
- `nvgpu.tma.fence.descriptor` fences a tensor map descriptor before use.
- `nvgpu.tma.prefetch.descriptor` prefetches the descriptor cache line.
- `nvgpu.tma.async.load` performs a TMA asynchronous load into shared memory and
  uses an mbarrier for completion.
- `nvgpu.tma.async.store` performs a TMA asynchronous store through a tensor map
  descriptor.

TMA is useful for large structured memory transfers that the hardware can
perform efficiently.

### Warpgroup Operations

- `nvgpu.warpgroup.generate.descriptor` builds a WGMMA matrix descriptor from a
  shared-memory tensor and tensor map.
- `nvgpu.warpgroup.mma.init.accumulator` initializes a distributed accumulator.
- `nvgpu.warpgroup.mma` performs warpgroup-level matrix multiply-accumulate.
- `nvgpu.warpgroup.mma.store` stores a fragmented warpgroup accumulator to a
  memref.

These operations are target-specific and require shapes and memory layouts that
match NVIDIA WGMMA constraints.

### Floating-point fragments

`nvgpu.addf` and `nvgpu.subf` expose elementwise arithmetic
to target-specific lowering. A vector operand need not map to
one instruction: pairs can be processed together and an odd
trailing element can require separate work. `nvgpu.extf` and
`nvgpu.truncf` change precision. In a low-precision kernel,
trace whether narrowing happens before accumulation or after
it. Rounding every partial sum is different from rounding the
final result once.

### Reciprocal Operation

- `nvgpu.rcp` represents reciprocal calculation for `vector` values of `f32`.
  It supports attributes such as `approx`, `ftz`, and the rounding mode used by
  lowering.

This operation gives the lowering pipeline an NVIDIA-aware reciprocal operation
instead of leaving the choice entirely to generic math lowering.

## Transformations

The native NVGPU pass is:

- `nvgpu-optimize-shared-memory`: optimizes accesses to shared-memory memrefs to
  reduce bank conflicts. It depends on the `memref` and `vector` dialects.

The NVGPU transform dialect operations are:

- `transform.nvgpu.create_async_groups`: looks for global-to-shared vector
  transfer patterns, converts them to `nvgpu.device_async_copy`, groups
  consecutive copies, and inserts waits. It can add the `bypassL1` hint through
  its `bypass_l1` attribute when the transfer size allows it.
- `transform.nvgpu.pipeline_shared_memory_copies`: software-pipelines an
  `scf.for` loop to overlap shared-memory copies with the rest of the loop. It
  uses attributes such as `depth`, `peel_epilogue`, and
  `failure_propagation_mode`.
- `transform.nvgpu.rewrite_matmul_as_mma_sync`: rewrites suitable memref-based
  `linalg` matmul operations to `nvgpu.mma.sync` operations, inserting required
  memory copies where possible.
- `transform.nvgpu.rewrite_copy_as_tma`: rewrites suitable memref copy
  operations into TMA operations that move data through shared memory.
- `transform.apply_conversion_patterns.nvgpu.nvgpu_to_nvvm`: collects
  conversion patterns that lower NVGPU operations to NVVM operations. These
  patterns require an LLVM type converter.

These transformations are structural. They work only when the surrounding IR has
the expected loops, memory spaces, vector transfer shapes, and matmul forms.

## Conversions and lowering

The main conversion pass is:

- `convert-nvgpu-to-nvvm`: converts supported `nvgpu` operations to `nvvm`
  dialect intrinsics and related LLVM dialect operations.

There is also an important path into `nvgpu`:

- `convert-vector-to-gpu` has a `use-nvgpu` option. When enabled, eligible
  vector operations can lower toward NVGPU operations instead of only generic
  GPU operations.

Typical lowering relationships:

```text
vector.transfer_read from shared memory
  -> nvgpu.ldmatrix
  -> nvvm.ldmatrix-style operation
  -> LLVM/NVPTX/PTX

vector.contract or linalg.matmul after GPU tiling
  -> nvgpu.mma.sync or nvgpu.mma.sp.sync
  -> nvvm.mma.sync-style operation
  -> LLVM/NVPTX/PTX

global-to-shared vector transfers
  -> nvgpu.device_async_copy/group/wait
  -> nvvm cp.async-style operations
  -> LLVM/NVPTX/PTX

structured tile copies for supported NVIDIA targets
  -> nvgpu.tma.* and nvgpu.mbarrier.*
  -> nvvm TMA and mbarrier operations
  -> LLVM/NVPTX/PTX

warpgroup matrix multiply
  -> nvgpu.warpgroup.*
  -> nvvm.wgmma.* operations
  -> LLVM/NVPTX/PTX
```

The implication is that `nvgpu` is not usually the end of the pipeline. It is a
target-aware staging dialect that lets the compiler express NVIDIA GPU choices
before final lowering.

## More examples

### Loading a Matrix Fragment

```mlir
func.func @ldmatrix(%arg0: memref<?x?xf16, 3>, %x: index, %y: index) {
  %l = nvgpu.ldmatrix %arg0[%x, %y] numTiles = 4 transpose = false :
    memref<?x?xf16, 3> -> vector<4x2xf16>
  return
}
```

This example loads a matrix fragment from shared memory address space `3`.

### Sparse MMA

```mlir
func.func @mma_sp_sync(%a: vector<4x2xf16>,
                       %b: vector<4x2xf16>,
                       %c: vector<2x2xf16>,
                       %meta: vector<2xi16>) -> vector<2x2xf16> {
  %d = nvgpu.mma.sp.sync(%a, %b, %c) metadata(%meta) mmaShape = [16, 8, 32] :
    (vector<4x2xf16>, vector<4x2xf16>, vector<2x2xf16>) -> vector<2x2xf16>
  return %d : vector<2x2xf16>
}
```

Sparse MMA adds metadata that describes the structured sparse layout.

### Async Copy Group

```mlir
func.func @async_copy(%dst : memref<2x7x5xf32, 3>, %src : memref<4x5xf32>) {
  %c0 = arith.constant 0 : index
  %copy = nvgpu.device_async_copy %src[%c0, %c0], %dst[%c0, %c0, %c0], 4
    : memref<4x5xf32> to memref<2x7x5xf32, 3>
  %group = nvgpu.device_async_create_group %copy
  nvgpu.device_async_wait %group numGroups = 0
  return
}
```

The copy is started and committed. Zero pending groups are allowed
when the wait returns. The final exercise follows this dependency into NVVM.

### Mbarrier Lifecycle

```mlir
!barrierType = !nvgpu.mbarrier.group<memorySpace = #gpu.address_space<workgroup>>
!tokenType = !nvgpu.mbarrier.token

func.func @mbarrier_example() {
  %threads = arith.constant 128 : index
  %c0 = arith.constant 0 : index
  %barrier = nvgpu.mbarrier.create -> !barrierType
  nvgpu.mbarrier.init %barrier[%c0], %threads : !barrierType
  %token = nvgpu.mbarrier.arrive %barrier[%c0] : !barrierType -> !tokenType
  %done = nvgpu.mbarrier.test.wait %barrier[%c0], %token : !barrierType, !tokenType
  return
}
```

This shows the basic pattern: create, initialize, arrive, and test completion.

### TMA Load

```mlir
!tensorMap1d = !nvgpu.tensormap.descriptor<tensor = memref<128xf32,3>, swizzle=none, l2promo = none, oob = nan, interleave = none>
!mbarrier = !nvgpu.mbarrier.group<memorySpace = #gpu.address_space<workgroup>>

func.func @tma_load(%tensorMap: !tensorMap1d, %buffer: memref<128xf32,3>, %mbarrier: !mbarrier) {
  %c0 = arith.constant 0 : index
  nvgpu.tma.async.load %tensorMap[%c0], %mbarrier[%c0] to %buffer
    : !tensorMap1d, !mbarrier -> memref<128xf32,3>
  return
}
```

The TMA load uses a tensor map descriptor and an mbarrier for asynchronous
completion tracking.

### Warpgroup MMA

```mlir
func.func @warpgroup_mma(%descA: !nvgpu.warpgroup.descriptor<tensor = memref<128x64xf16, 3>>,
                         %descB: !nvgpu.warpgroup.descriptor<tensor = memref<64x128xf16, 3>>,
                         %dst: memref<128x128xf32, 3>) {
  %acc = nvgpu.warpgroup.mma.init.accumulator
    -> !nvgpu.warpgroup.accumulator<fragmented = vector<128x128xf32>>
  %out = nvgpu.warpgroup.mma %descA, %descB, %acc transposeB :
    !nvgpu.warpgroup.descriptor<tensor = memref<128x64xf16, 3>>,
    !nvgpu.warpgroup.descriptor<tensor = memref<64x128xf16, 3>>,
    !nvgpu.warpgroup.accumulator<fragmented = vector<128x128xf32>>
    -> !nvgpu.warpgroup.accumulator<fragmented = vector<128x128xf32>>
  nvgpu.warpgroup.mma.store %out, %dst :
    !nvgpu.warpgroup.accumulator<fragmented = vector<128x128xf32>>
    to memref<128x128xf32, 3>
  return
}
```

The accumulator is a fragmented value collectively owned by the warpgroup.

### Reciprocal

```mlir
func.func @rcp(%in: vector<32x16xf32>) -> vector<32x16xf32> {
  %out = nvgpu.rcp %in <{approx = true, ftz = true}> : vector<32x16xf32>
  return %out : vector<32x16xf32>
}
```

The reciprocal operation is specialized for NVIDIA lowering and currently
targets `f32` vector values.

## A second dependency: when is shared memory ready?

[stage.mlir](../examples/stage.mlir) is the copy-group example
above. Inspect it after conversion:

```bash
mlir-opt examples/stage.mlir --convert-nvgpu-to-nvvm
```

Four `f32` elements become a **16-byte** transfer. Find the copy,
`nvvm.cp.async.commit.group` and `nvvm.cp.async.wait.group 0`.
The immediate is the number of most recent groups that may remain
pending, not the number to complete. With only a single group
issued, permitting one outstanding group would not establish that
its destination was ready.

Separate three decisions when scheduling a tiled multiply:

1. Which thread issues each copy, and which shared addresses does
   it own? The small test shows one issue, not an address mapping
   for a whole block.
2. What independent work fits between issuing the copy and waiting?
   Waiting immediately is easy to reason about but exposes little
   overlap.
3. Which threads consume the destination? Completing a thread's own
   outstanding copies is not in general the same as synchronizing
   the whole block. Arrange the appropriate cross-thread ordering
   before using other threads' data or recycling the buffer.

A faster schedule must preserve all three facts. A token lets you
represent the dependency. It cannot decide the mapping for you.

## Common mistakes

- `nvgpu` is NVIDIA-specific. Do not expect it to lower to non-NVIDIA GPU
  backends.
- `nvgpu` is not as low-level as `nvvm`. If you are looking for final PTX-like
  operations, inspect the IR after `convert-nvgpu-to-nvvm`.
- Memory spaces are part of the contract. Shared-memory operations need shared
  memory memrefs.
- Matrix operations use per-thread fragments. The vector shape is not the full
  logical matrix tile.
- `mmaShape`, TMA descriptor parameters, and WGMMA descriptor types must match
  hardware-supported forms.
- Async copies require correct grouping and waiting. Starting a copy is not the
  same as making the data available.
- Mbarriers require correct phase, count, and transaction handling.
- TMA operations require descriptor setup and target support.
- Transform ops are pattern-based. If the IR shape does not match their
  preconditions, they may leave operations unchanged or report a failure.
- Shared-memory bank conflicts are performance bugs, not type errors. The
  `nvgpu-optimize-shared-memory` pass exists because valid shared-memory IR can
  still be slow.

## Source references

- [`mlir/include/mlir/Dialect/NVGPU/IR/NVGPU.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/NVGPU/IR/NVGPU.td)
- [`mlir/include/mlir/Dialect/NVGPU/IR/NVGPUOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/NVGPU/IR/NVGPUOps.td)
- [`mlir/include/mlir/Dialect/NVGPU/IR/NVGPUTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/NVGPU/IR/NVGPUTypes.td)
- [`mlir/include/mlir/Dialect/NVGPU/TransformOps/NVGPUTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/NVGPU/TransformOps/NVGPUTransformOps.td)
- [`mlir/include/mlir/Dialect/NVGPU/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/NVGPU/Transforms/Passes.td)
- [`mlir/lib/Dialect/NVGPU/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/NVGPU/Transforms)
- [`mlir/lib/Dialect/NVGPU/TransformOps/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/NVGPU/TransformOps)
- [`mlir/lib/Conversion/NVGPUToNVVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/NVGPUToNVVM)
- [`mlir/lib/Conversion/VectorToGPU/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToGPU)

Useful tests:

- [`mlir/test/Dialect/NVGPU/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/NVGPU)
- [`mlir/test/Conversion/NVGPUToNVVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/NVGPUToNVVM)
