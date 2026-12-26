# `memref` Dialect

An image editor selects alternate columns of a small rectangle. A
filter writes one pixel in this selection. When the editor reads
the original image, should it see the update?

For a `memref.subview` the answer is yes. The selection has its own
shape and indexing rules but refers to the same storage. A
**memory reference** describes how to find elements and what kind
of storage they occupy. It is a value you can pass to a function;
the memory it describes can change while that SSA value stays the
same.

## Find one address two ways

In [window.mlir](../examples/window.mlir), the image has four rows
of six integers each. The first selected pixel is at row 1, column
1. The selection has two rows and three columns. We keep every row
and every second column.

```mlir
func.func @in_window(%pixels: memref<4x6xi32>, %x: i32) -> i32 {
  %tile = memref.subview %pixels[1, 1][2, 3][1, 2]
      : memref<4x6xi32> to memref<2x3xi32, strided<[6, 2], offset: 7>>
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  %five = arith.constant 5 : index
  memref.store %x, %tile[%one, %two] : memref<2x3xi32, strided<[6, 2], offset: 7>>
  %v = memref.load %pixels[%two, %five] : memref<4x6xi32>
  return %v : i32
}
```

Start with the three groups after `%pixels`: source offsets `[1, 1]`,
view sizes `[2, 3]` and steps through the source axes `[1, 2]`.
The six visible coordinates in the original image are:

| Tile row | Column 0 | Column 1 | Column 2 |
|---|---|---|---|
| 0 | (1, 1) | (1, 3) | (1, 5) |
| 1 | (2, 1) | (2, 3) | (2, 5) |

The store targets tile position (1, 2). The load reads image position
(2, 5). They reach the same pixel. Barring outside interference, the
function returns `%x` whatever value the pixel held on entry.

Now read the result *type* of the subview. The source has strides
`[6, 1]` in elements. Its first selected element is `1 × 6 + 1 = 7`
elements from the beginning. The first view axis steps by 6 elements
and the second steps by 2. That gives `strided<[6, 2], offset: 7>`.
Calculate the position in either system:

```text
view:   7 + 1 * 6 + 2 * 2 = 17
source:     2 * 6 + 5 * 1 = 17
```

The units are elements, not bytes. On a target with four-byte `i32`
storage, that is 68 bytes from the aligned start of this identity
layout. The view holds six logical elements. It does not describe
six consecutive elements of memory.

## Let a pass expose the alias

```bash
mlir-opt examples/window.mlir --fold-memref-alias-ops --canonicalize
mlir-opt examples/window.mlir --expand-strided-metadata --canonicalize
```

The first command rewrites the store to refer directly to `%pixels`
at (2, 5). That makes the dependence on the following load obvious.
In this build both instructions remain. The pass made the addresses
explicit; forwarding a stored value to a reader is another decision.

The second command takes a different route. It expresses the view
using `memref.reinterpret_cast` with offset 7, sizes 2 and 3, and
strides 6 and 2. A subview's coordinates are relative to its
**input view**. A reinterpret cast describes metadata relative to
the underlying storage. If you build a second view starting from
the tile, confusing those origins can silently point back into the
wrong row.

## Choose a view or an independent copy

Use a view for a filter that should modify the original image.
For an undo history you need an independent snapshot or a scheme
that preserves previous versions. Creating another subview with
the same metadata does not preserve a single pixel. You can
allocate a separate buffer with a compatible shape and copy the
logical elements into it. It may use a different layout.

This is the point where a decision about performance becomes a
decision about correctness. A [tensor](tensor.md) describes which
result you want. Once you choose overlapping views, the order of
[reads and writes](terminology/memory-effects.md) is part of the
answer.

## Core concepts

### MemRef Types

A memref type is a shaped memory reference:

```mlir
memref<4xf32>
memref<?x?xf32>
memref<8x8xi32, strided<[8, 1]>>
memref<16xf32, affine_map<(i) -> (i floordiv 4, i mod 4)>>
```

The `?` dimensions are dynamic. Their concrete sizes are carried at runtime.

The layout can be identity, strided, or an affine map. The memory space can
identify target-specific storage such as GPU workgroup memory, SPIR-V storage
classes, or custom backend spaces.

### MemRef Values are References

A memref SSA value is not the contents of the buffer. It is a reference to a
buffer plus metadata.

That means two memref values can refer to overlapping storage. For example,
`memref.subview` creates a new memref value that aliases the original buffer.

This is one of the biggest differences from tensor IR:

```text
tensor value: immutable shaped value
memref value: mutable reference to storage
```

### Ownership and Lifetime

`memref.alloc` allocates heap-like memory that must normally be paired with
`memref.dealloc`.

`memref.alloca` allocates stack-like memory that is automatically released when
control exits the nearest automatic allocation scope. `memref.alloca_scope`
makes that scope explicit.

`memref.realloc` may allocate a new buffer, copy from the old buffer, and free
the old storage depending on the requested size and lowering choices.

### Views and Metadata

Many MemRef ops do not move data. They only create a new view:

- `memref.subview`
- `memref.cast`
- `memref.reshape`
- `memref.reinterpret_cast`
- `memref.transpose`
- `memref.collapse_shape`
- `memref.expand_shape`
- `memref.view`
- `memref.memory_space_cast`

These operations are important because they let high-level transformations
change how memory is addressed without immediately materializing pointer
arithmetic.

### Metadata Lowering

Low-level backends eventually need explicit pointer, offset, size, and stride
values. `memref.extract_strided_metadata` exposes that metadata. The
`expand-strided-metadata` pass rewrites metadata-changing MemRef ops into
explicit pieces that later passes can analyze and lower more easily.

## Operations

::: {.op-index dialect="memref"}
:::

The MemRef dialect defines 32 generated
operations.

### Allocation and Lifetime

`memref.alloc`
: Allocates a heap-like memory region described by a memref type. Dynamic
  dimensions are operands.

`memref.dealloc`
: Frees memory that was allocated by `memref.alloc`.

`memref.alloca`
: Allocates stack-like memory that is automatically released at scope exit.

`memref.alloca_scope`
: Creates an explicit scope for stack allocations.

`memref.alloca_scope.return`
: Returns values from a `memref.alloca_scope` region.

`memref.realloc`
: Changes the size of a memory region, possibly allocating, copying, and
  deallocating.

### Basic Memory Access

`memref.load`
: Reads one element from a memref at the given indices.

`memref.store`
: Writes one element to a memref at the given indices.

`memref.copy`
: Copies data from one memref to another compatible memref.

`memref.prefetch`
: Emits a prefetch hint for a memory location, with read/write, locality, and
  cache attributes.

### Atomics

`memref.atomic_rmw`
: Performs a built-in atomic read-modify-write operation at one memref element.

`memref.generic_atomic_rmw`
: Performs a custom atomic read-modify-write using a region.

`memref.atomic_yield`
: Yields the computed value from a `memref.generic_atomic_rmw` region.

### DMA

`memref.dma_start`
: Starts a non-blocking DMA transfer between source and destination memrefs
  using a tag memref.

`memref.dma_wait`
: Waits for a DMA transfer associated with a tag element to complete.

These operations are older but still part of the dialect surface. They matter
when a pipeline models explicit asynchronous memory transfers.

### Shape and Queries

`memref.dim`
: Returns the size of one dimension of a ranked memref.

`memref.rank`
: Returns the rank of a memref.

### Globals

`memref.global`
: Declares or defines a named global memref.

`memref.get_global`
: Produces the memref value for a named global.

### Views, Casts, and Metadata

`memref.cast`
: Casts between compatible memref types, often static and dynamic forms of the
  same storage.

`memref.subview`
: Creates a view into a source memref using offsets, sizes, and strides.

`memref.view`
: Creates an N-D contiguous memref view from a one-dimensional byte buffer.

`memref.reshape`
: Reinterprets a memref with a runtime shape memref. It does not copy data.

`memref.reinterpret_cast`
: Creates a memref view with explicitly provided offset, sizes, and strides.

`memref.transpose`
: Creates a metadata-only transposed strided memref.

`memref.collapse_shape`
: Produces a lower-rank view by reassociating dimensions.

`memref.expand_shape`
: Produces a higher-rank view by reassociating dimensions and output sizes.

`memref.extract_strided_metadata`
: Splits a strided memref into base buffer, offset, sizes, and strides.

`memref.extract_aligned_pointer_as_index`
: Extracts the underlying aligned pointer as an `index` value for low-level
  lowering paths.

`memref.memory_space_cast`
: Casts a memref between memory spaces while preserving shape and element type.

### Assumptions

`memref.assume_alignment`
: Attaches alignment information to a memref SSA value.

`memref.distinct_objects`
: States that a list of memrefs never alias each other and returns equivalent
  memref values carrying that assumption.

## Transformations

MemRef transformations usually simplify ownership, aliasing, shape metadata, or
layout before conversion.

### Native MemRef Passes

`memref-elide-reinterpret-cast`
: Rewrites redundant `memref.reinterpret_cast` users so the IR is easier to
  convert to EmitC.

`memref-expand`
: Legalizes selected MemRef operations into forms that are easier to convert to
  LLVM. It includes rewrites such as expanding some atomic RMW cases and
  replacing statically shaped `memref.reshape` with `memref.reinterpret_cast`.

`fold-memref-alias-ops`
: Folds aliasing view ops, such as `memref.subview`, into consumer load/store
  style operations.

`memref-emulate-wide-int`
: Emulates memory operations on too-wide integer element types by splitting
  values into supported narrower integer pieces.

`normalize-memrefs`
: Normalizes memref types with non-identity layout maps into identity-layout
  memrefs, updating function signatures, call sites, and normalizable users.

`resolve-ranked-shaped-type-result-dims`
: Resolves `memref.dim` of ranked-shaped operation results by reifying result
  dimensions from operands.

`resolve-shaped-type-result-dims`
: Similar to the ranked pass, but works with operations implementing shaped type
  inference or reification interfaces.

`reify-result-shapes`
: Reifies selected tensor result shapes, currently for tensor pad and concat
  cases, inserting casts when result types become more static.

`expand-strided-metadata`
: Expands metadata-changing MemRef ops into explicit base, offset, size, and
  stride computations. Supported ops include `memref.collapse_shape`,
  `memref.expand_shape`, `memref.extract_aligned_pointer_as_index`,
  `memref.extract_strided_metadata`, and `memref.subview`.

`expand-realloc`
: Expands `memref.realloc` into simpler allocation, copy, deallocation, and
  conditional control-flow pieces. It has an `emit-deallocs` option.

`flatten-memref`
: Flattens multi-dimensional memrefs to one-dimensional memrefs.

### Transform Dialect Hooks

The MemRef dialect exposes transform-dialect hooks for conversion and rewrite
pattern control.

Conversion type-converter hook:

- `apply_conversion_patterns.memref.memref_to_llvm_type_converter`

Rewrite pattern hooks:

- `apply_patterns.memref.alloc_to_alloca`
- `apply_patterns.memref.expand_ops`
- `apply_patterns.memref.expand_strided_metadata`
- `apply_patterns.memref.extract_address_computations`
- `apply_patterns.memref.fold_memref_alias_ops`
- `apply_patterns.memref.resolve_ranked_shaped_type_result_dims`

Concrete transform operations:

- `memref.alloca_to_global`
- `memref.multibuffer`
- `memref.erase_dead_alloc_and_stores`
- `memref.make_loop_independent`

These are useful when a transform script wants to control memory optimization
explicitly. For example, `memref.multibuffer` expands an allocation by a factor
to break loop-carried dependencies through a temporary buffer, while
`memref.alloca_to_global` can move stack allocations into a module-level global.

## Conversions and lowering

### From Bufferization

`convert-bufferization-to-memref` converts bufferization dialect operations into
MemRef operations.

For example, it can lower allocation-like bufferization operations into
`memref.alloc` and `memref.copy` forms. This is one bridge from bufferization
IR into ordinary MemRef IR.

### To LLVM

`finalize-memref-to-llvm` finalizes conversion from MemRef to the LLVM dialect.

The conversion contains direct patterns for:

- `memref.alloc`
- `memref.alloca`
- `memref.alloca_scope`
- `memref.assume_alignment`
- `memref.atomic_rmw`
- `memref.cast`
- `memref.collapse_shape`
- `memref.copy`
- `memref.dealloc`
- `memref.dim`
- `memref.distinct_objects`
- `memref.expand_shape`
- `memref.extract_aligned_pointer_as_index`
- `memref.extract_strided_metadata`
- `memref.generic_atomic_rmw`
- `memref.get_global`
- `memref.global`
- `memref.load`
- `memref.memory_space_cast`
- `memref.prefetch`
- `memref.rank`
- `memref.reinterpret_cast`
- `memref.reshape`
- `memref.store`
- `memref.subview`
- `memref.transpose`
- `memref.view`

Important options:

- `use-aligned-alloc`
- `index-bitwidth`
- `use-generic-functions`

The pass description explicitly notes that some complex MemRef operations are
not converted directly and should be prepared with `expand-strided-metadata`
first.

The generic `convert-to-llvm` driver can also use the MemRef dialect's
conversion interface when it is registered.

### To EmitC

`convert-memref-to-emitc` converts supported MemRef operations to the EmitC
dialect. It has a `lower-to-cpp` option.

The direct conversion pattern set covers:

- `memref.alloca`
- `memref.alloc`
- `memref.copy`
- `memref.dealloc`
- `memref.global`
- `memref.get_global`
- `memref.load`
- `memref.store`

The generic `convert-to-emitc` driver can also use the MemRef dialect's EmitC
conversion interface.

### To SPIR-V

`map-memref-spirv-storage-class` maps numeric MemRef memory spaces to SPIR-V
storage classes. Its `client-api` option defaults to Vulkan mappings.

`convert-memref-to-spirv` converts supported MemRef operations to the SPIR-V
dialect. Important options include:

- `bool-num-bits`
- `use-64bit-index`

The direct SPIR-V pattern set covers:

- `memref.alloca`
- `memref.alloc`
- `memref.atomic_rmw`
- `memref.dealloc`
- `memref.load`
- `memref.store`
- `memref.memory_space_cast`
- `memref.reinterpret_cast`
- `memref.cast`
- `memref.extract_aligned_pointer_as_index`

SPIR-V has stricter storage-class and type rules than generic MemRef IR, so
memory-space mapping and type legality matter more on this path.

## More examples

### Heap Allocation, Load, Store, and Deallocation

```mlir
func.func @basic(%v: f32) -> f32 {
  %c0 = arith.constant 0 : index
  %A = memref.alloc() : memref<4xf32>
  memref.store %v, %A[%c0] : memref<4xf32>
  %x = memref.load %A[%c0] : memref<4xf32>
  memref.dealloc %A : memref<4xf32>
  func.return %x : f32
}
```

This is the simplest owned-buffer pattern: allocate, write, read, deallocate.

### Scoped Stack Allocation

```mlir
func.func @stack_scope(%v: f32) -> f32 {
  %c0 = arith.constant 0 : index
  %r = memref.alloca_scope -> f32 {
    %A = memref.alloca() : memref<4xf32>
    memref.store %v, %A[%c0] : memref<4xf32>
    %x = memref.load %A[%c0] : memref<4xf32>
    memref.alloca_scope.return %x : f32
  }
  func.return %r : f32
}
```

`memref.alloca` storage is released when control leaves the automatic allocation
scope.

### Subview

```mlir
func.func @views(%A: memref<8x8xf32>)
    -> memref<4x4xf32, strided<[8, 1]>> {
  %sub = memref.subview %A[0, 0] [4, 4] [1, 1]
      : memref<8x8xf32> to memref<4x4xf32, strided<[8, 1]>>
  func.return %sub : memref<4x4xf32, strided<[8, 1]>>
}
```

`memref.subview` creates a view. It does not copy the elements.

### Metadata Extraction

```mlir
func.func @metadata(%A: memref<8x8xf32>) -> index {
  %sub = memref.subview %A[0, 0] [4, 4] [1, 1]
      : memref<8x8xf32> to memref<4x4xf32, strided<[8, 1]>>
  %base, %offset, %size0, %size1, %stride0, %stride1 =
      memref.extract_strided_metadata %sub
      : memref<4x4xf32, strided<[8, 1]>>
        -> memref<f32>, index, index, index, index, index
  func.return %stride0 : index
}
```

This makes the view metadata explicit. Later lowering can turn that metadata
into pointer arithmetic and descriptor fields.

### Global MemRef

```mlir
memref.global "private" constant @weights : memref<4xf32> = dense<1.0>

func.func @use_global() -> f32 {
  %c0 = arith.constant 0 : index
  %g = memref.get_global @weights : memref<4xf32>
  %x = memref.load %g[%c0] : memref<4xf32>
  func.return %x : f32
}
```

`memref.global` defines the storage. `memref.get_global` produces a memref value
that can be loaded from.

## Read the lifetime along with the layout

Ask who allocated the image and which operation releases it. Here
the caller supplied the full image, so this helper borrows the view.
It neither allocates nor frees a buffer. Passing the tile onward
does not extend the lifetime of the underlying allocation.

For temporary storage, `memref.alloca` has the lifetime of its
automatic allocation scope. Returning a subview does not turn that
storage into a heap allocation. For `memref.alloc`, identify a
unique release or transfer of ownership. Deallocate the original
allocation, not an interior view. The
[bufferization chapter](bufferization.md) shows where the compiler
introduces ownership checks.

## Common mistakes

- **Confusing a type change with a data move.** A transpose can
  change the view without copying. An explicit `memref.copy` moves
  elements. Check whether you need new contents or new indices.
- **Inferring contiguity from shape.** An identity-layout `8 × 8`
  view and one with element strides `[8, 1]` and offset zero
  describe the same row-major addressing. Strides `[10, 1]` instead
  leave two elements between consecutive rows. The shapes agree.
- **Ignoring a dynamic stride.** A `?` in a layout means you need
  the actual runtime metadata. Guessing one can misaddress every
  element after the first.
- **Lowering too soon.** Use `expand-strided-metadata` when a later
  conversion requires the explicit sizes, offsets and strides.
  Inspect memory spaces before target conversion; an address in
  GPU workgroup storage cannot simply be treated as a host pointer.

## Source references

- [`mlir/include/mlir/Dialect/MemRef/IR/MemRefBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/IR/MemRefBase.td)
- [`mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td)
- [`mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp)
- [`mlir/include/mlir/Dialect/MemRef/IR/MemoryAccessOpInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/IR/MemoryAccessOpInterfaces.td)
- [`mlir/include/mlir/Dialect/MemRef/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/Transforms/Passes.td)
- [`mlir/include/mlir/Dialect/MemRef/TransformOps/MemRefTransformOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/MemRef/TransformOps/MemRefTransformOps.td)
- [`mlir/lib/Dialect/MemRef/Transforms/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/MemRef/Transforms)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)
- [`mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp)
- [`mlir/lib/Conversion/MemRefToEmitC/MemRefToEmitC.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MemRefToEmitC/MemRefToEmitC.cpp)
- [`mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/MemRefToSPIRV/MemRefToSPIRV.cpp)
- [`mlir/lib/Conversion/BufferizationToMemRef/BufferizationToMemRef.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/BufferizationToMemRef/BufferizationToMemRef.cpp)

To generate the operation reference from an LLVM source tree, set
`LLVM_BUILD` to its build directory and run this at the source root.

```bash
mlir-tblgen --gen-op-doc -dialect=memref -I mlir/include \
  -I "$LLVM_BUILD/tools/mlir/include" \
  mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td
```
