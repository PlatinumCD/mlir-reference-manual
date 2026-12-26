# `ptr` Dialect

A routine receives a pointer to the beginning of a row of floating-
point samples. It wants the third sample. What should it add to the
pointer: 2, 8, or something else?

With a [memref](memref.md) the compiler knows the element type,
shape and indexing layout. With an opaque `ptr` value it knows the
memory space but does not have a row length, element type or stride.
The operation performing the access has to supply much of what the
type used to tell us. That is a useful trade at a low-level
interface, provided the missing information really is available
somewhere else.

## Keep a record of the units

Assume the caller supplies a valid, suitably aligned array of at
least three consecutive `f32` elements in the generic memory space.
This is [pointer.mlir](../examples/pointer.mlir).

```mlir
func.func @read_third(%base: !ptr.ptr<#ptr.generic_space>) -> f32 {
  %two = index.constant 2
  %size = ptr.type_offset f32 : index
  %delta = index.mul %two, %size
  %at = ptr.ptr_add %base, %delta : !ptr.ptr<#ptr.generic_space>, index
  %v = ptr.load %at : !ptr.ptr<#ptr.generic_space> -> f32
  return %v : f32
}
```

The constant 2 counts **elements**. `ptr.type_offset` asks for the
spacing of successive `f32` elements in the target layout. Multiplying
the two gives a displacement in **bytes**, the unit needed by
`ptr.ptr_add`. On a layout with four-byte spacing and an illustrative
base address of 1000, the elements start at 1000, 1004 and 1008.

An offset of 2 bytes would land inside the first sample. An offset
of 8 elements would overshoot this three-element example altogether.
Both mistakes can survive ordinary integer type checking. Keeping
units in the names of intermediate values is a practical defense.

What if the input is every other element of a larger array? The
third visible sample is four underlying elements away. The pointer
alone cannot distinguish this case. Pass a stride, preserve a
descriptor, or require contiguity in the interface. Replacing a
view with its base pointer is not a complete lowering of indexing.

## Inspect what the LLVM conversion covers

```bash
mlir-opt examples/pointer.mlir --convert-to-llvm --reconcile-unrealized-casts
```

The result is deliberately an **intermediate** program in the
reference build. Read the two `llvm.getelementptr` operations
separately. One computes the offset of a single `f32` relative to
a zero pointer and converts that offset to an integer. It does not
load from address zero. The second uses `i8` elements to advance
the actual base by a byte displacement.

Near the end, the pointer passes through an
`unrealized_conversion_cast` to a `ptr` value and a `ptr.load`
survives. The [conversion patterns](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/PtrToLLVM/PtrToLLVM.cpp)
cover the address calculation in this example but not that load.
The generic pass can succeed even though the final LLVM translator
cannot consume the remaining operations. A repeated cast cleanup
does not supply missing load semantics.

To isolate the issue, change the function to return
`!ptr.ptr<#ptr.generic_space>`, remove the load and return `%at`
with the pointer type. The calculation alone can now cross the
boundary. In a production lowering, choose a path that implements
the required memory operation and preserves its address space,
alignment and access guarantees.

## Distinguish pointer arithmetic from permission to read

A numerically plausible address can still refer to freed storage,
the wrong memory space or bytes outside the allocation. Neither a
successful addition nor a well-typed `ptr.load` proves the caller's
preconditions. In particular, an `inbounds` flag is a promise under
the operation's rules, not a generated bounds check.

If the caller cannot guarantee three elements, keep the length and
guard the access. [The control-flow example](cf.md) shows how to
skip a load entirely when it would be invalid. For a dense tensor
pipeline, defer pointer-only reasoning until the remaining consumers
no longer need the higher-level shape and alias information.

## Core concepts

### Opaque Pointers

The main type is:

```mlir
!ptr.ptr<#ptr.generic_space>
```

The pointer is opaque. It has a memory space, but it does not have an element
type. Loads and stores specify the value type at the operation.

Example:

```mlir
%x = ptr.load %p : !ptr.ptr<#ptr.generic_space> -> f32
```

The pointer identifies the address and memory space. The access requests
an `f32`. Check the caller's storage contract before assuming that request
is valid.

### Memory Spaces

A pointer is parameterized by a memory-space attribute.

The built-in generic memory space is:

```mlir
#ptr.generic_space
```

Other dialects can provide memory-space attributes by implementing
`MemorySpaceAttrInterface`. For example, LLVM address spaces can be used:

```mlir
!ptr.ptr<#llvm.address_space<1>>
```

Memory spaces define whether loads, stores, atomics, address-space casts, and
pointer/integer casts are valid.

### Pointer Metadata

Some pointer-like types need metadata in addition to the raw pointer.

For example, a memref descriptor includes shape, stride, offset, and allocation
information. The Ptr dialect represents that metadata with:

```mlir
!ptr.ptr_metadata<memref<?xf32, #ptr.generic_space>>
```

The usual flow is:

```text
memref-like value
  -> ptr.to_ptr       extracts the raw pointer
  -> ptr.get_metadata extracts metadata
  -> ptr.from_ptr     rebuilds the memref-like value
```

### Byte-Based Pointer Arithmetic

`ptr.ptr_add` adds an integer-like offset to a pointer. The offset is in bytes.

This is different from LLVM GEP syntax, where indices are scaled by an element
type. In Ptr, if you want to move by one `f32`, compute the byte offset with
`ptr.type_offset f32`.

### Data Layout

The `ptr` type implements data-layout interfaces. Pointer size, ABI alignment,
preferred alignment, and index bitwidth can be described with `#ptr.spec`.

Example:

```mlir
#ptr.spec<size = 64, abi = 64, preferred = 128, index = 64>
```

Sizes and alignments are stored in bits and must be divisible by 8.

## Types and Attributes

| Type or attribute | Meaning |
| --- | --- |
| `!ptr.ptr<#ptr.generic_space>` | Opaque pointer in the generic memory space. |
| `!ptr.ptr_metadata<T>` | Opaque metadata needed to reconstruct pointer-like type `T`. |
| `#ptr.generic_space` | Generic memory-space attribute. |
| `#ptr.null` | Null pointer attribute for `ptr.constant`. |
| `#ptr.address<...>` | Raw byte address attribute for `ptr.constant`. |
| `#ptr.spec<...>` | Data-layout specification for pointer size, alignment, and index width. |

The dialect also defines enum properties for:

- Atomic ordering: `not_atomic`, `unordered`, `monotonic`, `acquire`,
  `release`, `acq_rel`, and `seq_cst`.
- Pointer add flags: `none`, `nusw`, `nuw`, and `inbounds`.
- Pointer difference flags: `none`, `nuw`, and `nsw`.

## Operations

::: {.op-index dialect="ptr"}
:::

The dialect has 13 operations.

| Operation | Purpose |
| --- | --- |
| `ptr.constant` | Creates a null or raw-address pointer constant. |
| `ptr.load` | Loads a value from an opaque pointer. |
| `ptr.store` | Stores a value through an opaque pointer. |
| `ptr.masked_load` | Conditionally loads a shaped value using a mask and passthrough. |
| `ptr.masked_store` | Conditionally stores shaped values using a mask. |
| `ptr.gather` | Loads from a shaped collection of pointers using a mask. |
| `ptr.scatter` | Stores to a shaped collection of pointers using a mask. |
| `ptr.ptr_add` | Adds a byte offset to one or more pointers. |
| `ptr.ptr_diff` | Computes the byte difference between pointers. |
| `ptr.type_offset` | Computes the byte offset of one element of a type. |
| `ptr.to_ptr` | Extracts an opaque pointer from a pointer-like value. |
| `ptr.get_metadata` | Extracts pointer metadata from a pointer-like value. |
| `ptr.from_ptr` | Reconstructs a pointer-like value from a pointer and optional metadata. |

### Constants

`ptr.constant` materializes pointer constants.

```mlir
%null = ptr.constant #ptr.null : !ptr.ptr<#ptr.generic_space>
%addr = ptr.constant #ptr.address<0x1000> : !ptr.ptr<#ptr.generic_space>
```

The attribute is typed by the result pointer type.

### Loads and Stores

`ptr.load` and `ptr.store` are scalar memory operations.

```mlir
%x = ptr.load %p : !ptr.ptr<#ptr.generic_space> -> f32
ptr.store %x, %p : f32, !ptr.ptr<#ptr.generic_space>
```

They support memory modifiers:

- `volatile`
- `nontemporal`
- `invariant` on loads
- `invariant_group`
- `alignment = ...`
- `atomic ...` with optional `syncscope("...")`

Atomic loads and stores require explicit alignment and support only valid atomic
value types for the memory space.

### Masked and Vectorized Memory Ops

The dialect supports shaped memory access:

- `ptr.masked_load` uses one base pointer plus a mask and passthrough value.
- `ptr.masked_store` uses one base pointer plus a shaped value and mask.
- `ptr.gather` loads from a shaped collection of pointers.
- `ptr.scatter` stores to a shaped collection of pointers.

The mask shape must match the result or value shape. Gather and scatter also
require pointer and value shapes to be compatible.

### Pointer Arithmetic

`ptr.ptr_add` supports scalar and shaped operands.

```mlir
%elem_size = ptr.type_offset f32 : index
%q = ptr.ptr_add inbounds %p, %elem_size
    : !ptr.ptr<#ptr.generic_space>, index
```

The offset is byte-based. Flags communicate no-wrap or in-bounds assumptions:

| Flag | Meaning |
| --- | --- |
| `none` | No additional assumption. |
| `nusw` | No unsigned signed wrap style flag used for LLVM GEP lowering. |
| `nuw` | No unsigned wrap. |
| `inbounds` | In-bounds pointer arithmetic assumption. |

`ptr.ptr_diff` computes a byte difference and returns an integer-like value.
Its flags are `none`, `nuw`, and `nsw`.

### Pointer-Like Casts

`ptr.to_ptr` extracts the raw pointer from another pointer-like value:

```mlir
%ptr = ptr.to_ptr %m
    : memref<?xf32, #ptr.generic_space> -> !ptr.ptr<#ptr.generic_space>
```

`ptr.get_metadata` extracts the metadata:

```mlir
%md = ptr.get_metadata %m : memref<?xf32, #ptr.generic_space>
```

`ptr.from_ptr` reconstructs the pointer-like value:

```mlir
%m2 = ptr.from_ptr %ptr metadata %md
    : !ptr.ptr<#ptr.generic_space> -> memref<?xf32, #ptr.generic_space>
```

These operations are pure casts. They require compatible memory spaces.

## Transformations

The Ptr dialect has operation-local folding and canonicalization.

Important folds include:

- `ptr.constant` folds to its typed attribute.
- `ptr.ptr_add` with zero offset folds back to the original pointer.
- `ptr.to_ptr` and `ptr.from_ptr` chains fold when the pointer value and
  metadata relationship is provably preserved.
- Cast chains involving memrefs can fold away when the metadata comes from the
  same original pointer-like value.

The metadata rule is deliberately conservative. A raw pointer plus arbitrary
metadata is not always equivalent to the original pointer-like object.

## Conversions and lowering

Ptr-to-LLVM lowering is exposed through the generic `convert-to-llvm` pass by a
Ptr dialect conversion interface. There is no standalone `convert-ptr-to-llvm`
pass in the reference build.

The current Ptr-to-LLVM conversion patterns cover:

| Ptr construct | LLVM lowering |
| --- | --- |
| `!ptr.ptr<#ptr.generic_space>` | `!llvm.ptr` in address space 0. |
| `ptr.constant #ptr.null` | LLVM zero/null pointer. |
| `ptr.constant #ptr.address<...>` | Integer constant plus `llvm.inttoptr`. |
| `ptr.ptr_add` | `llvm.getelementptr` using `i8` byte offsets. |
| `ptr.type_offset` | Zero pointer GEP by one element plus `llvm.ptrtoint`. |
| `ptr.to_ptr` on memrefs | Extracts the aligned pointer from the memref descriptor. |
| `ptr.get_metadata` on memrefs | Builds a compact LLVM struct containing memref metadata. |
| `ptr.from_ptr` to memrefs | Reconstructs a memref descriptor from pointer plus metadata. |

The source inspected here does not provide dedicated Ptr-to-LLVM patterns for
every Ptr memory operation such as `ptr.load`, `ptr.store`, `ptr.gather`, or
`ptr.scatter`. Those operations still define dialect semantics, but a complete
lowering pipeline must ensure they are handled by the appropriate conversion or
legalization path for the target.

## More examples

### Null Pointer and Byte Offset

```mlir
func.func @offset(%p: !ptr.ptr<#ptr.generic_space>, %i: index)
    -> !ptr.ptr<#ptr.generic_space> {
  %null = ptr.constant #ptr.null : !ptr.ptr<#ptr.generic_space>
  %elem = ptr.type_offset f32 : index
  %bytes = index.mul %i, %elem
  %q = ptr.ptr_add inbounds %p, %bytes
      : !ptr.ptr<#ptr.generic_space>, index
  return %q : !ptr.ptr<#ptr.generic_space>
}
```

### Load and Store

```mlir
func.func @load_store(%p: !ptr.ptr<#ptr.generic_space>, %v: f32) -> f32 {
  ptr.store %v, %p : f32, !ptr.ptr<#ptr.generic_space>
  %x = ptr.load %p : !ptr.ptr<#ptr.generic_space> -> f32
  return %x : f32
}
```

### Masked Load

```mlir
func.func @masked(%p: !ptr.ptr<#ptr.generic_space>,
                  %mask: vector<4xi1>,
                  %passthrough: vector<4xf32>) -> vector<4xf32> {
  %x = ptr.masked_load %p, %mask, %passthrough alignment = 16
      : !ptr.ptr<#ptr.generic_space> -> vector<4xf32>
  return %x : vector<4xf32>
}
```

### Memref Pointer and Metadata Round Trip

```mlir
func.func @round_trip(%m: memref<?xf32, #ptr.generic_space>)
    -> memref<?xf32, #ptr.generic_space> {
  %p = ptr.to_ptr %m
      : memref<?xf32, #ptr.generic_space> -> !ptr.ptr<#ptr.generic_space>
  %md = ptr.get_metadata %m : memref<?xf32, #ptr.generic_space>
  %r = ptr.from_ptr %p metadata %md
      : !ptr.ptr<#ptr.generic_space> -> memref<?xf32, #ptr.generic_space>
  return %r : memref<?xf32, #ptr.generic_space>
}
```

## Isolate the zero-offset case

Change the element index in the opening function from 2 to 0.
Run `--canonicalize` before conversion. In this build the type
offset, multiplication and pointer addition vanish; the load uses
the original base. The simplification says that the two addresses
are identical. It does not say whether the original base can be
dereferenced.

This case also makes a useful test of an address calculation pass.
A zero offset can hide a missing scale factor. Keep a second test
with a nonzero position and a type larger than one byte.

## Common mistakes

### Pointer Arithmetic is in Bytes

`ptr.ptr_add` offsets are byte offsets. Use `ptr.type_offset` if you want to
advance by one element of a type.

### `ptr` Has No Element Type

The pointer type is opaque. The element type belongs to the load, store, or
type-offset operation.

### Metadata is Not Optional for Every Reconstruction

Some pointer-like types need metadata. Rebuilding a memref from a pointer
without correct metadata can be invalid or semantically wrong.

### Memory Spaces Define Legality

The memory-space attribute can decide whether a load, store, atomic operation,
or cast is legal. `#ptr.generic_space` is permissive, but target memory spaces
may not be.

### Conversion is Partial

Do not assume every Ptr operation disappears after `convert-to-llvm`. Check the
target pipeline. In the inspected source, the Ptr conversion interface handles
types, constants, pointer arithmetic, type offsets, and memref pointer/metadata
casts, but not every memory operation.

## Source references

Use these source files when you want to inspect or update the dialect:

| Area | File |
| --- | --- |
| Dialect and types | [`mlir/include/mlir/Dialect/Ptr/IR/PtrDialect.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Ptr/IR/PtrDialect.td) |
| Operations | [`mlir/include/mlir/Dialect/Ptr/IR/PtrOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Ptr/IR/PtrOps.td) |
| Attributes | [`mlir/include/mlir/Dialect/Ptr/IR/PtrAttrDefs.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Ptr/IR/PtrAttrDefs.td) |
| Enums | [`mlir/include/mlir/Dialect/Ptr/IR/PtrEnums.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Ptr/IR/PtrEnums.td) |
| Memory-space interface | [`mlir/include/mlir/Dialect/Ptr/IR/MemorySpaceInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/Ptr/IR/MemorySpaceInterfaces.td) |
| Dialect implementation | [`mlir/lib/Dialect/Ptr/IR/PtrDialect.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Ptr/IR/PtrDialect.cpp) |
| Type implementation | [`mlir/lib/Dialect/Ptr/IR/PtrTypes.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Ptr/IR/PtrTypes.cpp) |
| Attribute implementation | [`mlir/lib/Dialect/Ptr/IR/PtrAttrs.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/Ptr/IR/PtrAttrs.cpp) |
| LLVM conversion | [`mlir/lib/Conversion/PtrToLLVM/PtrToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/PtrToLLVM/PtrToLLVM.cpp) |
| Dialect tests | [`mlir/test/Dialect/Ptr/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/Ptr) |
| LLVM conversion tests | [`mlir/test/Conversion/PtrToLLVM/`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/PtrToLLVM) |
