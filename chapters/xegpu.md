# `xegpu` Dialect

You need to copy an eight-row, sixteen-column rectangle out of a
larger image. There are **three shapes** in the resulting code:
the image is `24 x 32`, the rectangle is `8 x 16`, and each
participating lane sees a vector of length 8. Which shape should
the compiler use to find the start of the next row?

The image shape, for a tightly packed image. Taking a rectangle
out of the middle of a row doesn't make that row shorter. This
difference between a tile and its backing storage is a central
reason to have the Intel XeGPU dialect. Descriptors can describe
a hardware access pattern without making the compiler forget the
source layout. Other operations describe how a group distributes
the work and how a matrix instruction consumes the pieces.

## Copy a rectangle that doesn't start at zero

The [tile.mlir](../examples/tile.mlir) example is at a stage where
the result of the load is already a per-lane fragment. Think of
one participating subgroup of 16 lanes, distinct source and
destination buffers, and an untransposed copy. This conversion test
does not provide a launch or enforce the subgroup size for you.

```mlir
gpu.module @tiles {
  gpu.func @copy(%src: memref<24x32xf32, 1>, %dst: memref<8x16xf32, 1>) kernel {
    %s = memref.memory_space_cast %src :
        memref<24x32xf32, 1> to memref<24x32xf32>
    %d = memref.memory_space_cast %dst :
        memref<8x16xf32, 1> to memref<8x16xf32>
    %sd = xegpu.create_nd_tdesc %s :
        memref<24x32xf32> -> !xegpu.tensor_desc<8x16xf32>
    %dd = xegpu.create_nd_tdesc %d :
        memref<8x16xf32> -> !xegpu.tensor_desc<8x16xf32>
    %v = xegpu.load_nd %sd[8, 16] :
        !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>
    xegpu.store_nd %v, %dd[0, 0] :
        vector<8xf32>, !xegpu.tensor_desc<8x16xf32>
    gpu.return
  }
}
```

The memory-space casts present the same storage to a different
type interface. They don't copy data. The next two operations
create access descriptors. They don't copy the rectangle either.
The `load_nd` reads, and `store_nd` writes. Losing this distinction
leads to a subtle bug in scheduling: moving the creation of a
descriptor earlier doesn't mean the data has already been fetched.

Here is the source rectangle in ordinary array notation. The upper
ends are exclusive:

```text
dst[0:8, 0:16] = src[8:16, 16:32]
```

Let's fill the source with its linear index, `src[r, c] = 32*r + c`.
Then we can predict the output without knowing the physical
register for a single lane:

| Destination | Source | Expected value |
|---|---|---:|
| `[0, 0]` | `[8, 16]` | 272 |
| `[0, 15]` | `[8, 31]` | 287 |
| `[1, 0]` | `[9, 16]` | 304 |
| `[7, 15]` | `[15, 31]` | 511 |

The first destination row ends at 287, but the second starts at
304. The missing 16 elements are the left half of the next
source row. A single contiguous copy of 128 elements starting at
272 would wrap around to the left edge instead. Testing only
row zero would miss the error.

### Where did the full tile go?

The operation reads `8 * 16 = 128` values collectively.
`vector<8xf32>` accounts for eight per lane; 16 lanes supply the
total. This **count** does not specify a permutation. Two layouts
can give each lane eight values and assign them to different
coordinates. If a producer and consumer disagree about that
assignment, an explicit layout conversion or a different
distribution is needed. A bitcast alone cannot exchange data
between lanes.

If you encounter a full `vector<8x16xf32>` instead, check which
stage you are reading. A logical tile before distribution and an
instruction fragment after distribution are not interchangeable
inputs to every pass.

## Core concepts

### XeGPU is Tile-Oriented

The dialect is designed around tile-level code generation. A GEMM kernel is
decomposed into blocks that map onto Xe GPU hardware instructions and register
tiles.

For matrix products, start with the DPAS family:

```text
xegpu.dpas
xegpu.dpas_mx
```

These are matrix multiply-accumulate operations for Intel GPU hardware, not
generic linear algebra operations.

### Tensor Descriptors Describe Memory Regions

`!xegpu.tensor_desc<...>` describes a region of memory and how hardware should
access it. It is metadata for block load/store/prefetch operations; it does not
own the data.

Typical flow:

```text
memref or pointer
  -> xegpu.create_nd_tdesc
!xegpu.tensor_desc<...>
  -> xegpu.load_nd / xegpu.store_nd / xegpu.prefetch_nd
```

### Mem Descriptors Describe Shared Local Memory

`!xegpu.mem_desc<...>` describes data in shared local memory. It is used by
matrix load/store forms and can carry a memory layout attribute:

```text
!xegpu.mem_desc<16x64xf16>
!xegpu.mem_desc<16x64xf16, #xegpu.mem_layout<stride = [1, 16]>>
!xegpu.mem_desc<64xf16, #xegpu.mem_layout<block = [16]>>
```

### Layout Attributes Drive Distribution

`#xegpu.layout<...>` carries information about workgroup, subgroup,
instruction, and lane distribution. The layout passes propagate and refine this
information so operations can be mapped to the right execution granularity.

Common levels:

| Level | Meaning |
| --- | --- |
| Workgroup | A larger tile distributed across subgroups. |
| Subgroup | A tile distributed across lanes or instructions. |
| Instruction | How much data one instruction covers. |
| Lane | How each lane participates in the operation. |

### XeGPU Lowers to XeVM

The target-specific path is not directly "XeGPU to LLVM" in one step. The
important conversion is:

```text
xegpu
  -> xevm
  -> llvm or target binary pipeline
```

`xevm` is another target dialect in this revision and represents the lower
level Intel GPU target boundary.

## Types

This revision defines three XeGPU types.

| Type | Syntax | Meaning |
| --- | --- | --- |
| `TensorDescType` | `!xegpu.tensor_desc<8x16xf16>` | Descriptor for an interested data region, used by N-D block memory ops. |
| `MemDescType` | `!xegpu.mem_desc<16x64xf16>` | Descriptor for data in shared local memory. |
| `NbarrierType` | `!xegpu.nbarrier` | Named barrier value used by XeGPU barrier operations. |

### `TensorDescType`

A tensor descriptor carries shape, element type, optional block descriptor
encoding, and optional layout information.

Examples:

```text
!xegpu.tensor_desc<8x16xf32>
!xegpu.tensor_desc<16x16xf16, #xegpu.block_tdesc_attr<array_length = 2>>
!xegpu.tensor_desc<32xf32, #xegpu.layout<lane_layout = [16], lane_data = [2]>>
```

### `MemDescType`

A mem descriptor describes data in shared local memory and can carry layout:

```text
!xegpu.mem_desc<16x64xf16>
!xegpu.mem_desc<16x64xf16, #xegpu.mem_layout<stride = [1, 16]>>
!xegpu.mem_desc<64xf16, #xegpu.mem_layout<block = [16]>>
```

### `NbarrierType`

`!xegpu.nbarrier` represents a named barrier. It is produced by
`xegpu.init_nbarrier` and consumed by `xegpu.nbarrier_arrive` and
`xegpu.nbarrier_wait`.

## Attributes

This revision defines eight XeGPU attributes.

| Attribute | Meaning |
| --- | --- |
| `BlockTensorDescAttr` | Encoding for `TensorDescType`; records memory space, array length, and boundary-check behavior. |
| `MemorySpaceAttr` | Memory space enum, currently global device memory or SLM shared local memory. |
| `CachePolicyAttr` | Cache hint for load, store, and prefetch operations. |
| `FenceScopeAttr` | Fence scope, either workgroup or GPU. |
| `LayoutAttr` | Distribution layout across subgroup, instruction, and lane levels. |
| `SliceAttr` | Layout wrapper that applies a parent layout to selected dimensions. |
| `RangeAttr` | Half-open range attribute. |
| `MemLayoutAttr` | Memory layout metadata such as stride and block layout for `MemDescType`. |

Important enum values:

```text
memory_space: global, slm
cache_hint: cached, uncached, streaming, read_invalidate, write_back, write_through
fence_scope: workgroup, gpu
```

## Operations

::: {.op-index dialect="xegpu"}
:::

This revision defines 21 `xegpu` operations.

### Tensor Descriptor and N-D Block Memory

| Operation | What it does |
| --- | --- |
| `xegpu.create_nd_tdesc` | Creates an N-D tensor descriptor from a memref or pointer-like base. |
| `xegpu.prefetch_nd` | Prefetches an N-D block described by a tensor descriptor. |
| `xegpu.load_nd` | Loads an N-D block from memory through a tensor descriptor. |
| `xegpu.store_nd` | Stores an N-D block back through a tensor descriptor. |

These operations are the main block-memory path. They are used for dense tiles
and multidimensional blocks.

### Scatter/Gather Memory

| Operation | What it does |
| --- | --- |
| `xegpu.prefetch` | Prefetches scattered data points to cache. |
| `xegpu.load` | Loads scattered data points from memory. |
| `xegpu.store` | Stores scattered data points to memory. |
| `xegpu.atomic_rmw` | Performs atomic read-modify-write through a tensor descriptor. |

Scatter/gather forms work with offset vectors or scalar offsets and masks.

### Matrix and DPAS Operations

| Operation | What it does |
| --- | --- |
| `xegpu.dpas` | Matrix multiply-accumulate using Intel Xe DPAS behavior. |
| `xegpu.dpas_mx` | Scaled DPAS for MX-style low-precision formats with scale operands. |
| `xegpu.truncf` | Floating-point truncation to lower precision. |

These operations are central to ML and GEMM kernels on Intel GPUs.

### Named Barriers and Fences

| Operation | What it does |
| --- | --- |
| `xegpu.alloc_nbarrier` | Allocates a set of named barriers. |
| `xegpu.init_nbarrier` | Assigns a named barrier to the current thread. |
| `xegpu.nbarrier_arrive` | Signals arrival at a named barrier. |
| `xegpu.nbarrier_wait` | Waits for a named barrier. |
| `xegpu.fence` | Synchronizes memory accesses with a selected memory kind and scope. |

These operations coordinate memory and execution around Xe GPU hardware
features.

### Layout and Shared-Memory Matrix Operations

| Operation | What it does |
| --- | --- |
| `xegpu.lane_shuffle` | Redistributes a subgroup's elements among lanes. The fragment type can stay the same even though different lanes now hold its elements. |
| `xegpu.convert_layout` | Converts the layout of a vector value. |
| `xegpu.create_mem_desc` | Creates a shared-local-memory descriptor. |
| `xegpu.load_matrix` | Loads matrix data through a `!xegpu.mem_desc`. |
| `xegpu.store_matrix` | Stores matrix data through a `!xegpu.mem_desc`. |

These operations are useful after data has been staged into shared local
memory.

## Transformations

XeGPU has several public transformation passes in this revision.

| Pass | Purpose |
| --- | --- |
| `xegpu-propagate-layout` | Propagates and assigns layout information across XeGPU ops. |
| `xegpu-wg-to-sg-distribute` | Distributes workgroup-level XeGPU code to subgroup-level code. |
| `xegpu-blocking` | Partitions large-shape XeGPU ops into smaller hardware-friendly operations using layout `inst_data`. |
| `xegpu-vector-linearize` | Linearizes N-D vectors to 1-D vectors for XeVM lowering. |
| `xegpu-optimize-peephole` | Rewrites XeGPU block-load operations into more optimal forms, including transpose load improvements. |
| `xegpu-sg-to-lane-distribute` | Distributes subgroup-level XeGPU ops to lane-level code. |

The most important beginner point is that layout propagation and distribution
are part of the meaning of the lowering pipeline. The same high-level tile
shape can be transformed through workgroup, subgroup, instruction, and lane
levels before final target lowering.

### Layout Propagation Options

`xegpu-propagate-layout` has a `layout-kind` option:

| Value | Meaning |
| --- | --- |
| `inst` | Propagate instruction-level data layout. |
| `lane` | Propagate lane layout and lane data. |
| `subgroup` | Propagate subgroup layout and subgroup data. |

It also has `print-analysis-only` and `index-bitwidth` options.

## Transform Dialect Operations

The XeGPU Transform dialect extension defines five operations.

| Transform op | Purpose |
| --- | --- |
| `transform.xegpu.get_load_op` | Finds an `xegpu.load_nd` or `xegpu.load` in the producer chain of a value. |
| `transform.xegpu.set_anchor_layout` | Sets an `xegpu.layout` anchor layout on an operation. |
| `transform.xegpu.set_gpu_launch_threads` | Overrides x/y/z thread operands of a `gpu.launch`. |
| `transform.xegpu.insert_prefetch` | Inserts `xegpu.prefetch_nd` operations for an `xegpu.load_nd` inside a loop. |
| `transform.xegpu.convert_layout` | Inserts an `xegpu.convert_layout` operation before first use of a value. |

These are useful when a transform script controls XeGPU layout and prefetch
decisions explicitly.

## Conversions and lowering

### `convert-vector-to-xegpu`

This pass lowers selected `vector` operations into the XeGPU dialect. It is the
main bridge from portable vector IR to Intel GPU-specific IR.

Typical direction:

```text
vector.transfer_read
vector.transfer_write
vector.contract
  -> xegpu.create_nd_tdesc
  -> xegpu.load_nd / xegpu.store_nd
  -> xegpu.dpas
```

### `convert-xegpu-to-xevm`

This pass lowers XeGPU operations to the XeVM dialect. It depends on `xevm`,
`vector`, `memref`, `arith`, `llvm`, `index`, `gpu`, and `scf`.

It has a `use-64bit-index` option, defaulting to true, to control how index
types are converted.

### `convert-xevm-to-llvm`

After XeGPU has been lowered to XeVM, XeVM can be lowered to LLVM dialect using
`convert-xevm-to-llvm`.

### GPU Pipeline

The help output also exposes `gpu-lower-to-xevm-pipeline`. This is a broader
GPU pipeline that can attach XeVM targets and lower GPU modules. It has an
`xegpu-op-level` option that selects the intended XeGPU operation granularity:

```text
workgroup
subgroup
lane
```

## More examples

### Tensor Descriptor and Block Load

```mlir
gpu.module @book {
  gpu.func @load_block(%src: memref<24x32xf16>) {
    %tdesc = xegpu.create_nd_tdesc %src
        : memref<24x32xf16> -> !xegpu.tensor_desc<8x16xf16>
    %tile = xegpu.load_nd %tdesc[0, 0]
        <{l1_hint = #xegpu.cache_hint<cached>,
          l2_hint = #xegpu.cache_hint<uncached>}>
        : !xegpu.tensor_desc<8x16xf16> -> vector<8x16xf16>
    gpu.return
  }
}
```

This version shows a logical, undistributed block. Compare the full
two-dimensional result with the per-lane vector in `tile.mlir`.
The hints affect caching, not the rectangle's logical coordinates.

### Block Store

```mlir
gpu.module @book {
  gpu.func @store_block(%dst: memref<24x32xf16>, %value: vector<8x16xf16>) {
    %tdesc = xegpu.create_nd_tdesc %dst
        : memref<24x32xf16> -> !xegpu.tensor_desc<8x16xf16>
    xegpu.store_nd %value, %tdesc[0, 0]
        <{l1_hint = #xegpu.cache_hint<write_back>,
          l2_hint = #xegpu.cache_hint<uncached>}>
        : vector<8x16xf16>, !xegpu.tensor_desc<8x16xf16>
    gpu.return
  }
}
```

### DPAS

```mlir
gpu.module @book {
  gpu.func @dpas(%a: vector<8x16xf16>, %b: vector<16x16xf16>) {
    %0 = xegpu.dpas %a, %b
        : vector<8x16xf16>, vector<16x16xf16> -> vector<8x16xf32>
    gpu.return
  }
}
```

The inner extent 16 is the reduction. An 8-by-16 left input and a
16-by-16 right input produce an 8-by-16 result. Notice the change
from half inputs to single-precision results.

### Scaled DPAS

```mlir
gpu.module @book {
  gpu.func @dpas_mx(
      %a: vector<8x32xf8E5M2>,
      %b: vector<32x16xf8E5M2>,
      %acc: vector<8x16xbf16>,
      %a_scale: vector<8x1xf8E8M0FNU>,
      %b_scale: vector<1x16xf8E8M0FNU>) {
    %0 = xegpu.dpas_mx %a, %b, %acc scale_a = %a_scale scale_b = %b_scale
        : (vector<8x32xf8E5M2>, vector<32x16xf8E5M2>,
           vector<8x16xbf16>, vector<8x1xf8E8M0FNU>,
           vector<1x16xf8E8M0FNU>) -> vector<8x16xbf16>
    gpu.return
  }
}
```

Scaled DPAS is used for MX-style low-precision computation.

### Named Barrier and Fence

```mlir
gpu.module @book {
  gpu.func @barrier_and_fence() {
    xegpu.alloc_nbarrier 8
    %id = arith.constant 1 : i8
    %threads = arith.constant 16 : i8
    %barrier = xegpu.init_nbarrier %id, %threads : i8, i8 -> !xegpu.nbarrier
    xegpu.nbarrier_arrive %barrier : !xegpu.nbarrier
    xegpu.nbarrier_wait %barrier : !xegpu.nbarrier
    xegpu.fence memory_kind = global, fence_scope = workgroup
    gpu.return
  }
}
```

### Shared Memory Descriptor and Matrix Load

```mlir
gpu.module @book {
  gpu.func @load_matrix(%mem: !xegpu.mem_desc<16x64xf16>) {
    %data = xegpu.load_matrix %mem[8, 8]
        : !xegpu.mem_desc<16x64xf16> -> vector<8x16xf16>
    gpu.return
  }
}
```

`!xegpu.mem_desc` describes shared local memory rather than global memory.

## How to Read XeGPU IR

When reading `xegpu`, ask:

1. Is this global-memory block access, shared-memory access, scatter/gather, or
   matrix compute?
2. What descriptor type is being used: `tensor_desc`, `mem_desc`, or
   `nbarrier`?
3. Which layout level is represented: workgroup, subgroup, instruction, or
   lane?
4. Which conversion stage produced this IR?
5. Is the next lowering stage XeVM?

Examples:

| If you see | Read it as |
| --- | --- |
| `xegpu.create_nd_tdesc` | A memory region is being packaged as a tensor descriptor for block access. |
| `xegpu.load_nd` | A block is loaded from descriptor-backed memory. |
| `xegpu.store_nd` | A vector block is stored through a tensor descriptor. |
| `xegpu.dpas` | Intel Xe matrix instruction semantics have been selected. |
| `xegpu.dpas_mx` | Scaled low-precision matrix instruction semantics have been selected. |
| `xegpu.convert_layout` | A value is being adapted between distribution layouts. |
| `xegpu.nbarrier_wait` | The kernel is synchronizing with a named barrier. |

## Verify the rectangle after lowering

```bash
mlir-opt examples/tile.mlir --convert-xegpu-to-xevm --canonicalize
```

Look first for `xevm.blockload2d` and `xevm.blockstore2d`, then
trace their integer operands back to constants. You can ignore
most of the descriptor assembly on a first reading.

| Operation | Base width | Rows | Pitch | Origin `(x, y)` |
|---|---:|---:|---:|---|
| Load | 128 bytes | 24 | 128 bytes | `(16, 8)` |
| Store | 64 bytes | 8 | 64 bytes | `(0, 0)` |

The shape of the **instruction** is still eight rows by sixteen
columns for both operations. Notice the reversed coordinate
order: row then column has become x then y. The [XeVM
chapter](xevm.md) explains why some operands count bytes while
others count elements.

Change the load origin to `[0, 0]` and repeat. The offsets change,
but the source width and pitch should still be 128 bytes. A test
with this origin alone could not catch a coordinate swap. An
equally useful second change is to widen the base image while
keeping the same rectangle. Only the stride between source rows
should change for the corresponding coordinates; the tile shape
and destination dimensions stay put.

## Common mistakes

- `xegpu` is Intel GPU-specific. It is not portable GPU IR.
- Descriptor types are not data containers. They describe how memory is
  accessed.
- Layout attributes are part of the lowering strategy. Missing or conflicting
  layouts can block later passes.
- Workgroup, subgroup, and lane are different levels of distribution. Do not
  treat them as interchangeable.
- DPAS is not a generic matrix multiply. It is a hardware instruction family.
- Cache hints and memory spaces are target-specific.
- `convert-xegpu-to-xevm` is the main target conversion. If you expect direct
  LLVM lowering, you are skipping a major stage of the Intel GPU path.
- `xegpu.load` and `xegpu.load_nd` are different: one is scatter/gather-like,
  the other is block descriptor based.

## Pipeline decisions

Introducing `xegpu` means the compiler has committed to an Intel Xe GPU path.

That implies:

- The pipeline should know whether it is targeting workgroup, subgroup, or lane
  XeGPU granularity.
- Layout propagation and distribution passes become important, not optional
  cleanup.
- Further lowering should include `convert-xegpu-to-xevm`.
- Block memory operations should be matched with descriptor creation and layout
  information.
- DPAS operations should eventually lower to target instructions through XeVM.

For beginners, the mental model is: `xegpu` is where portable vector/GPU code
turns into Intel Xe GPU tile, memory, and matrix instructions while still
remaining in MLIR.

## Source references

| File | What to look for |
| --- | --- |
| [`mlir/include/mlir/Dialect/XeGPU/IR/XeGPUDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUDialect.td) | Dialect purpose and dependent dialects. |
| [`mlir/include/mlir/Dialect/XeGPU/IR/XeGPUOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUOps.td) | XeGPU operation definitions and examples. |
| [`mlir/include/mlir/Dialect/XeGPU/IR/XeGPUTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUTypes.td) | `TensorDescType`, `MemDescType`, and `NbarrierType`. |
| [`mlir/include/mlir/Dialect/XeGPU/IR/XeGPUAttrs.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/XeGPU/IR/XeGPUAttrs.td) | Layout, memory, cache, fence, range, slice, and descriptor attributes. |
| [`mlir/include/mlir/Dialect/XeGPU/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/XeGPU/Transforms/Passes.td) | XeGPU transformation pass declarations. |
| [`mlir/include/mlir/Dialect/XeGPU/TransformOps/XeGPUTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/XeGPU/TransformOps/XeGPUTransformOps.td) | Transform dialect operations for XeGPU layout and prefetch control. |
| [`mlir/lib/Dialect/XeGPU/IR/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/XeGPU/IR) | Operation, type, attribute, parser, printer, verifier, and layout behavior. |
| [`mlir/lib/Dialect/XeGPU/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/XeGPU/Transforms) | Layout propagation, blocking, distribution, linearization, and peephole passes. |
| [`mlir/lib/Conversion/VectorToXeGPU/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToXeGPU) | Lowering from vector operations to XeGPU. |
| [`mlir/lib/Conversion/XeGPUToXeVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/XeGPUToXeVM) | Lowering from XeGPU to XeVM. |
| [`mlir/test/Dialect/XeGPU/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/XeGPU) | Parser, verifier, transform, and pass tests. |
| [`mlir/test/Conversion/VectorToXeGPU/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/VectorToXeGPU) | Vector-to-XeGPU conversion tests. |
| [`mlir/test/Conversion/XeGPUToXeVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/XeGPUToXeVM) | XeGPU-to-XeVM conversion tests. |
| [`mlir/test/Integration/Dialect/XeGPU/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Integration/Dialect/XeGPU) | Integration tests for workgroup, subgroup, and lane XeGPU flows. |
