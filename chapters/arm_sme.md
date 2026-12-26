# `arm_sme` Dialect

An outer product of two vectors with four entries produces
sixteen numbers. Double the vector length and you get **sixty-four**,
not thirty-two. Where should all of those partial sums live while
the next pair of vectors is loaded?

Arm's Scalable Matrix Extension provides matrix storage called
**ZA**. The `arm_sme` dialect lets a compiler express operations
on tiles of that storage, while postponing the choice of which
specific tile holds each intermediate result. This matters for
matrix kernels that can accumulate many updates before writing a
tile back to memory. It also gives the compiler a resource problem:
several independent SSA results can all be live even when they
cannot all reside in ZA at once.

## Build a matrix one pair of vectors at a time

For a small numerical example, ignore all but the top-left two
rows and columns. Suppose the first column of A is `[2, 3]` and
the first row of B is `[4, 5]`. Their outer product is the set of
**all pairs** of products, not a single dot product. The next
column and row are `[1, -1]` and `[6, 2]`.

```text
first contribution     second contribution       accumulated tile
[  8  10 ]             [  6   2 ]                [ 14  12 ]
[ 12  15 ]      +      [ -6  -2 ]         =      [  6  13 ]
```

For the bottom-right entry this is `3 * 5 + (-1) * 2 = 13`.
That is exactly the dot product at one position in the matrix
product. Taking one pair of vectors per reduction step updates
**all** the entries in the tile. This is the connection between
`arm_sme.outerproduct` and [matrix multiplication in Linalg](linalg.md).
Start with zero for a fresh product, or the original tile for an
update to an existing C. Leaving out the previous accumulator
keeps only the final contribution.

## Why a full tile load becomes a loop

Inspect [slices-sme.mlir](../examples/slices-sme.mlir), a tile
copy with no arithmetic to obscure the movement:

```mlir
module {
  func.func @tile_load_store(
      %src: memref<?x?xf32>, %dst: memref<?x?xf32>,
      %i: index, %j: index) {
    %tile = arm_sme.tile_load %src[%i, %j]
      : memref<?x?xf32>, vector<[4]x[4]xf32>

    arm_sme.tile_store %tile, %dst[%i, %j]
      : memref<?x?xf32>, vector<[4]x[4]xf32>

    return
  }
}
```

```bash
mlir-opt examples/slices-sme.mlir --convert-arm-sme-to-scf
```

A full tile becomes a loop over horizontal slices. For this
shape, each dimension is four times the relevant runtime scale.
In the generated code look for `vector.vscale`, multiplication
by 4 and two `scf.for` loops.

| Scale in the streaming context | Rows loaded | Elements per row | Total `f32` elements |
|---:|---:|---:|---:|
| 1 | 4 | 4 | 16 |
| 2 | 8 | 8 | 64 |
| 4 | 16 | 16 | 256 |

Trace the first loop's carried value. It starts with
`arm_sme.get_tile`, which supplies space, **not initialized
zeros**. Iteration `k` reads row `i + k` starting at column `j`
into slice `k` and yields the updated tile. The next iteration
must keep the rows already written. The second loop can simply
consume the completed tile and write its slices. It doesn't
need to return a new tile each time.

The example assumes the entire rectangle fits in both buffers.
With scale 2 and a ten-row input, starting at row 4 would require
rows 4 through 11. The all-true predicate on the generated loads
does not save the last two rows. Handle row and column edges,
or dispatch this path only for full tiles. Check the **streaming**
vector length in the intended mode; don't infer it from an
unrelated non-streaming SVE measurement.

## Core concepts

### SME is About Scalable Matrix Tiles

Arm SME extends the Arm scalable-vector model with matrix-oriented storage and
instructions. The key storage is ZA, which can be viewed as a collection of
hardware tiles. In MLIR, `arm_sme` models these tiles with 2-D scalable vector
types:

```mlir
vector<[16]x[16]xi8>
vector<[8]x[8]xi16>
vector<[4]x[4]xi32>
vector<[2]x[2]xi64>
vector<[1]x[1]xi128>
vector<[8]x[8]xf16>
vector<[8]x[8]xbf16>
vector<[4]x[4]xf32>
vector<[2]x[2]xf64>
```

Both bracketed dimensions scale. The total number of elements therefore
grows with the square of the scale.

### SVE Vectors Feed SME Tiles

Many `arm_sme` operations take 1-D scalable vectors:

```mlir
vector<[16]xi8>
vector<[8]xi16>
vector<[4]xi32>
vector<[2]xi64>
vector<[1]xi128>
vector<[8]xf16>
vector<[8]xbf16>
vector<[4]xf32>
vector<[2]xf64>
```

Predicate operands use matching scalable `i1` vectors:

```mlir
vector<[16]xi1>
vector<[8]xi1>
vector<[4]xi1>
vector<[2]xi1>
vector<[1]xi1>
```

This is why `arm_sme` sits near `vector` and `arm_sve` in lowering pipelines:
SME tile operations are built out of scalable-vector rows, columns, masks, and
outer products.

### Virtual Tiles and Tile IDs

Most high-level `arm_sme` tile operations implement `ArmSMETileOpInterface`.
They operate on virtual tile SSA values first. Later, tile allocation assigns a
`tile_id` attribute that selects which ZA tile the operation uses.

Tile ID availability depends on element width:

| Tile type | Possible tile IDs |
|---|---|
| `vector<[16]x[16]xi8>` | `0` |
| `vector<[8]x[8]xi16>`, `vector<[8]x[8]xf16>`, `vector<[8]x[8]xbf16>` | `0`, `1` |
| `vector<[4]x[4]xi32>`, `vector<[4]x[4]xf32>` | `0` through `3` |
| `vector<[2]x[2]xi64>`, `vector<[2]x[2]xf64>` | `0` through `7` |
| `vector<[1]x[1]xi128>` | `0` through `15` |

The programmer usually does not write `tile_id` by hand. The
`convert-arm-sme-to-llvm` pass runs tile allocation before lowering tile ops to
intrinsic ops.

### Tile Slices

A horizontal slice runs along a tile row. A vertical slice runs down
a tile column. Consider loading rows but storing columns. Assume two
separate buffers, each large enough for the full runtime tile starting
at the origin.

```mlir
func.func @orient(%src: memref<?x?xf32>, %dst: memref<?x?xf32>) {
  %zero = arith.constant 0 : index
  %tile = arm_sme.tile_load %src[%zero, %zero] layout<horizontal>
      : memref<?x?xf32>, vector<[4]x[4]xf32>
  arm_sme.tile_store %tile, %dst[%zero, %zero] layout<vertical>
      : memref<?x?xf32>, vector<[4]x[4]xf32>
  return
}
```

Plain `mlir-opt` omits the horizontal annotation because it is the
default. It retains the vertical one. With `--convert-arm-sme-to-scf`
there are two loops. The first loads a source row into each horizontal
slice. The second stores one **vertical** slice per destination row.
For example, the element loaded from `src[1, 2]` appears in tile
column 2 at position 1, so it is written to `dst[2, 1]`. Changing the
store to horizontal would copy that tile without transposing it.

Both loops run for `4 * vscale` iterations. Do not assume a fixed
four-by-four footprint when checking buffer bounds.

### Outer Products

The central compute operation is an outer product. `arm_sme.outerproduct` is
the generic form. It consumes two 1-D scalable vectors and produces a 2-D SME
tile. It can optionally accumulate into an existing tile and optionally use
operand masks.

SME also has fused widening outer-product instructions. The dialect represents
them with operations such as `arm_sme.fmopa_2way`,
`arm_sme.smopa_4way`, and `arm_sme.usmops_4way`.

In the names:

- `mopa` means outer product and accumulate.
- `mops` means outer product and subtract.
- `f` means floating point.
- `s` means signed integer.
- `u` means unsigned integer.
- `sum` means signed by unsigned.
- `usm` means unsigned by signed.
- `2way` and `4way` describe how many widened outer products are fused.

### Streaming Mode and ZA Mode

SME code may require Arm streaming SVE mode. The `enable-arm-streaming` pass
annotates `func.func` operations with attributes that describe how streaming
mode and ZA storage are managed.

The streaming mode choices are:

- `disabled`
- `streaming`
- `streaming-locally`
- `streaming-compatible`

The ZA mode choices are:

- `disabled`
- `new-za`
- `in-za`
- `out-za`
- `inout-za`
- `preserves-za`

These are ABI-level choices. They affect how callers and callees agree about
`PSTATE.SM` and ZA state, so they should be introduced deliberately and late in
the target lowering path.

## Operations

::: {.op-index dialect="arm_sme"}
:::

The `arm_sme` dialect defines 25 regular operations and 43 intrinsic wrapper
operations.

### Tile State Operations

| Operation | Purpose |
|---|---|
| `arm_sme.get_tile` | Creates a virtual tile with undefined contents. |
| `arm_sme.zero` | Creates a zero-initialized virtual tile. |
| `arm_sme.copy_tile` | Copies a virtual tile SSA value, mainly to normalize IR before tile allocation. |
| `arm_sme.streaming_vl` | Returns the streaming vector length as an `index` for a selected element size. |

`arm_sme.get_tile` is useful when an operation needs an existing tile value but
the contents are not meaningful yet.

```mlir
%tile = arm_sme.get_tile : vector<[4]x[4]xf32>
```

`arm_sme.zero` creates a tile whose contents are known to be zero.

```mlir
%tile = arm_sme.zero : vector<[4]x[4]xf32>
```

`arm_sme.copy_tile` preserves tile dataflow while giving tile allocation a
separate SSA value to reason about.

```mlir
%copy = arm_sme.copy_tile %tile : vector<[4]x[4]xf32>
```

`arm_sme.streaming_vl` queries the streaming vector length for an element size.

```mlir
%svl = arm_sme.streaming_vl <word>
```

The element-size attribute is one of `byte`, `half`, `word`, or `double`.

### Full Tile Memory Operations

| Operation | Purpose |
|---|---|
| `arm_sme.tile_load` | Loads a full 2-D SME tile from a 2-D memref. |
| `arm_sme.tile_store` | Stores a full 2-D SME tile to a 2-D memref. |

These are structured operations. They describe a full tile transfer, but they
can be lowered to loops over tile slices by `convert-arm-sme-to-scf`.

```mlir
%tile = arm_sme.tile_load %src[%i, %j]
  : memref<?x?xf32>, vector<[4]x[4]xf32>

arm_sme.tile_store %tile, %dst[%i, %j]
  : memref<?x?xf32>, vector<[4]x[4]xf32>
```

Both operations accept an optional `layout<horizontal>` or `layout<vertical>`.
`arm_sme.tile_load` can also take padding and a mask together. `arm_sme.tile_store`
can take a mask.

### Tile Slice Operations

| Operation | Purpose |
|---|---|
| `arm_sme.load_tile_slice` | Loads one scalable vector slice from memory into a tile. |
| `arm_sme.store_tile_slice` | Stores one scalable vector slice from a tile to memory. |
| `arm_sme.insert_tile_slice` | Inserts a 1-D scalable vector into a tile slice. |
| `arm_sme.extract_tile_slice` | Extracts a 1-D scalable vector from a tile slice. |

Tile-slice ops are the lower-level form of tile memory and tile manipulation.
They make the slice index, predicate, and layout explicit.

```mlir
%updated = arm_sme.insert_tile_slice %row, %tile[%k]
  : vector<[4]xf32> into vector<[4]x[4]xf32>

%row2 = arm_sme.extract_tile_slice %updated[%k]
  : vector<[4]xf32> from vector<[4]x[4]xf32>
```

Slice load and store operations use an explicit scalable predicate:

```mlir
%next = arm_sme.load_tile_slice %src[%i, %j], %mask, %tile, %k
  : memref<?x?xf32>, vector<[4]xi1>, vector<[4]x[4]xf32>

arm_sme.store_tile_slice %next, %k, %mask, %dst[%i, %j]
  : memref<?x?xf32>, vector<[4]xi1>, vector<[4]x[4]xf32>
```

### Generic Outer Product

| Operation | Purpose |
|---|---|
| `arm_sme.outerproduct` | Computes an SME-sized outer product, optionally with masks, an accumulator, and add/sub behavior. |

The generic outer product is close to `vector.outerproduct`, but its masking is
on the operands. That matches how SME instructions use predicates.

```mlir
%tile = arm_sme.outerproduct %lhs, %rhs
  : vector<[4]xf32>, vector<[4]xf32>
```

An existing accumulator tile can be provided:

```mlir
%tile2 = arm_sme.outerproduct %lhs, %rhs acc(%tile)
  : vector<[4]xf32>, vector<[4]xf32>
```

The optional combining kind is `kind<add>` or `kind<sub>`. Add corresponds to
MOPA-style accumulation. Sub corresponds to MOPS-style subtraction.

### Fused Widening Outer Product Operations

| Operation | Input | Result | Meaning |
|---|---|---|---|
| `arm_sme.fmopa_2way` | `vector<[8]xf16>` or `vector<[8]xbf16>` | `vector<[4]x[4]xf32>` | Floating-point sum of two widened outer products and accumulate. |
| `arm_sme.fmops_2way` | `vector<[8]xf16>` or `vector<[8]xbf16>` | `vector<[4]x[4]xf32>` | Floating-point sum of two widened outer products and subtract. |
| `arm_sme.smopa_2way` | `vector<[8]xi16>` | `vector<[4]x[4]xi32>` | Signed integer sum of two widened outer products and accumulate. |
| `arm_sme.smops_2way` | `vector<[8]xi16>` | `vector<[4]x[4]xi32>` | Signed integer sum of two widened outer products and subtract. |
| `arm_sme.umopa_2way` | `vector<[8]xi16>` | `vector<[4]x[4]xi32>` | Unsigned integer sum of two widened outer products and accumulate. |
| `arm_sme.umops_2way` | `vector<[8]xi16>` | `vector<[4]x[4]xi32>` | Unsigned integer sum of two widened outer products and subtract. |
| `arm_sme.smopa_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Signed integer sum of four widened outer products and accumulate. |
| `arm_sme.smops_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Signed integer sum of four widened outer products and subtract. |
| `arm_sme.umopa_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Unsigned integer sum of four widened outer products and accumulate. |
| `arm_sme.umops_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Unsigned integer sum of four widened outer products and subtract. |
| `arm_sme.sumopa_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Signed-by-unsigned sum of four widened outer products and accumulate. |
| `arm_sme.sumops_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Signed-by-unsigned sum of four widened outer products and subtract. |
| `arm_sme.usmopa_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Unsigned-by-signed sum of four widened outer products and accumulate. |
| `arm_sme.usmops_4way` | `vector<[16]xi8>` or `vector<[8]xi16>` | `vector<[4]x[4]xi32>` or `vector<[2]x[2]xi64>` | Unsigned-by-signed sum of four widened outer products and subtract. |

These operations are usually produced by `arm-sme-outer-product-fusion`, not by
frontends. They are close to hardware instructions and lower directly to SME
intrinsic wrappers.

### LLVM Intrinsic Wrapper Operations

The `arm_sme.intr.*` operations are low-level wrappers around AArch64 SME LLVM
intrinsics. They are still MLIR operations, but they are already close to LLVM
IR and backend instruction selection.

Count and zero operations:

| Operation | Purpose |
|---|---|
| `arm_sme.intr.cntsd` | Counts streaming doubleword elements and is used to compute streaming vector length. |
| `arm_sme.intr.zero` | Zeroes ZA tiles selected by an immediate tile mask. |

Memory load operations:

| Operation | Purpose |
|---|---|
| `arm_sme.intr.ld1b.horiz` | Load byte elements into a horizontal tile slice. |
| `arm_sme.intr.ld1b.vert` | Load byte elements into a vertical tile slice. |
| `arm_sme.intr.ld1h.horiz` | Load halfword elements into a horizontal tile slice. |
| `arm_sme.intr.ld1h.vert` | Load halfword elements into a vertical tile slice. |
| `arm_sme.intr.ld1w.horiz` | Load word elements into a horizontal tile slice. |
| `arm_sme.intr.ld1w.vert` | Load word elements into a vertical tile slice. |
| `arm_sme.intr.ld1d.horiz` | Load doubleword elements into a horizontal tile slice. |
| `arm_sme.intr.ld1d.vert` | Load doubleword elements into a vertical tile slice. |
| `arm_sme.intr.ld1q.horiz` | Load quadword elements into a horizontal tile slice. |
| `arm_sme.intr.ld1q.vert` | Load quadword elements into a vertical tile slice. |

Memory store operations:

| Operation | Purpose |
|---|---|
| `arm_sme.intr.st1b.horiz` | Store byte elements from a horizontal tile slice. |
| `arm_sme.intr.st1b.vert` | Store byte elements from a vertical tile slice. |
| `arm_sme.intr.st1h.horiz` | Store halfword elements from a horizontal tile slice. |
| `arm_sme.intr.st1h.vert` | Store halfword elements from a vertical tile slice. |
| `arm_sme.intr.st1w.horiz` | Store word elements from a horizontal tile slice. |
| `arm_sme.intr.st1w.vert` | Store word elements from a vertical tile slice. |
| `arm_sme.intr.st1d.horiz` | Store doubleword elements from a horizontal tile slice. |
| `arm_sme.intr.st1d.vert` | Store doubleword elements from a vertical tile slice. |
| `arm_sme.intr.st1q.horiz` | Store quadword elements from a horizontal tile slice. |
| `arm_sme.intr.st1q.vert` | Store quadword elements from a vertical tile slice. |
| `arm_sme.intr.str` | Store ZA-related data using the SME STR intrinsic form. |

Tile slice read/write operations:

| Operation | Purpose |
|---|---|
| `arm_sme.intr.read.horiz` | Read a horizontal tile slice into an SVE vector. |
| `arm_sme.intr.read.vert` | Read a vertical tile slice into an SVE vector. |
| `arm_sme.intr.write.horiz` | Write an SVE vector into a horizontal tile slice. |
| `arm_sme.intr.write.vert` | Write an SVE vector into a vertical tile slice. |

Outer-product intrinsic operations:

| Operation | Purpose |
|---|---|
| `arm_sme.intr.mopa` | Non-widening outer product and accumulate. |
| `arm_sme.intr.mops` | Non-widening outer product and subtract. |
| `arm_sme.intr.mopa.wide` | Widening floating-point outer product and accumulate. |
| `arm_sme.intr.mops.wide` | Widening floating-point outer product and subtract. |
| `arm_sme.intr.smopa.wide` | Widening signed integer outer product and accumulate. |
| `arm_sme.intr.smops.wide` | Widening signed integer outer product and subtract. |
| `arm_sme.intr.umopa.wide` | Widening unsigned integer outer product and accumulate. |
| `arm_sme.intr.umops.wide` | Widening unsigned integer outer product and subtract. |
| `arm_sme.intr.sumopa.wide` | Widening signed-by-unsigned outer product and accumulate. |
| `arm_sme.intr.sumops.wide` | Widening signed-by-unsigned outer product and subtract. |
| `arm_sme.intr.usmopa.wide` | Widening unsigned-by-signed outer product and accumulate. |
| `arm_sme.intr.usmops.wide` | Widening unsigned-by-signed outer product and subtract. |
| `arm_sme.intr.smopa.za32` | Signed 2-way outer product using a ZA32 tile. |
| `arm_sme.intr.smops.za32` | Signed 2-way outer product/subtract using a ZA32 tile. |
| `arm_sme.intr.umopa.za32` | Unsigned 2-way outer product using a ZA32 tile. |
| `arm_sme.intr.umops.za32` | Unsigned 2-way outer product/subtract using a ZA32 tile. |

Most users should read intrinsic ops as "the target-specific form after
lowering." They are important for backend correctness, but not the best
teaching entry point for SME programming in MLIR.

## Transformations

### `enable-arm-streaming`

`enable-arm-streaming` runs on `func.func`. It annotates functions with Arm
streaming-mode and ZA-mode attributes.

Important options:

| Option | Meaning |
|---|---|
| `streaming-mode=disabled` | Do not enable streaming mode. |
| `streaming-mode=streaming` | Streaming mode is part of the function ABI; the caller manages `PSTATE.SM`. |
| `streaming-mode=streaming-locally` | The callee enters and exits streaming mode internally. |
| `streaming-mode=streaming-compatible` | The function can be entered in either streaming or non-streaming mode. |
| `za-mode=disabled` | Do not enable ZA state. |
| `za-mode=new-za` | The function creates ZA state on entry and destroys it on exit. |
| `za-mode=in-za` | ZA is an input to the function. |
| `za-mode=out-za` | ZA is an output of the function. |
| `za-mode=inout-za` | ZA is both input and output. |
| `za-mode=preserves-za` | The function returns with shared ZA unchanged. |
| `if-required-by-ops` | Apply the selected modes only when the function contains ArmSME tile-interface ops. |
| `if-scalable-and-supported` | Apply the selected modes only for supported scalable-vector operations. |

This pass is about function boundaries and ABI behavior. It does not by itself
turn a matrix multiply into SME instructions.

### `arm-sme-outer-product-fusion`

`arm-sme-outer-product-fusion` runs on `func.func`. It finds chains of
`arm_sme.outerproduct` operations connected through an accumulator and fuses
them into 2-way or 4-way widening outer-product operations.

For example, two `f16` outer products widened to `f32` can become one
`arm_sme.fmopa_2way`. Four `i8` or `i16` outer products can become one of the
4-way integer operations.

This pass matters because the fused operations are closer to the hardware
instructions and have direct lowering support in `convert-arm-sme-to-llvm`.

### `arm-sme-vector-legalization`

`arm-sme-vector-legalization` runs on `module`. It rewrites vector operations
so they can be lowered to ArmSME. The main job is decomposing vector types that
are larger than a single SME tile into multiple tile-sized operations.

The current decomposition is limited to vector types that are exact multiples
of SME tiles. That means both scalable dimensions must divide cleanly into the
SME tile shape for the element type.

### Tile Allocation

Tile allocation assigns concrete `tile_id` attributes to operations that
implement `ArmSMETileOpInterface`.

There is a `test-arm-sme-tile-allocation` pass for tests and debugging, but
normal pipelines rely on `convert-arm-sme-to-llvm`, which runs tile allocation
internally before converting tile operations to intrinsic operations.

Tile allocation can introduce spills and fills when the virtual tile live
ranges do not fit directly in available hardware tile IDs.

### Canonicalization

Standard canonicalization patterns apply to some ArmSME operations. For
example, tests cover simplifying redundant tile slice extraction and insertion
patterns.

Canonicalization is useful before tile allocation because it can shorten live
ranges and remove unnecessary tile operations.

## Conversions and lowering

### `convert-arith-to-arm-sme`

This pass converts `arith.constant` operations that produce valid SME tile
vectors.

The important case is a zero dense constant:

```mlir
%0 = arith.constant dense<0.0> : vector<[4]x[4]xf32>
```

It lowers to:

```mlir
%0 = arm_sme.zero : vector<[4]x[4]xf32>
```

Nonzero dense tile constants are expanded by building tile slices, using
`arm_sme.get_tile` and `arm_sme.insert_tile_slice`.

### `convert-vector-to-arm-sme`

This pass converts matching `vector` operations to `arm_sme`.

Important patterns include:

| Vector operation pattern | ArmSME result |
|---|---|
| 2-D `vector.transfer_read` of a valid SME tile type | `arm_sme.tile_load` |
| 2-D `vector.transfer_write` of a valid SME tile type | `arm_sme.tile_store` |
| `vector.load` of a valid SME tile type | `arm_sme.tile_load` |
| `vector.store` of a valid SME tile type | `arm_sme.tile_store` |
| `vector.outerproduct` with an SME-sized result | `arm_sme.outerproduct` |
| `vector.broadcast` to an SME tile | A loop that inserts slices into a tile. |
| `vector.transpose` of an SME tile | Store/reload or folding into transfer-read layout when possible. |
| `vector.extract` from an SME tile | `arm_sme.extract_tile_slice` plus scalar/vector extraction. |
| `vector.insert` into an SME tile | Slice extraction/insertion and `arm_sme.insert_tile_slice`. |
| `vector.print` of an SME tile | A loop that extracts and prints tile slices. |

Not every vector operation lowers. The source must have a supported scalable
tile shape, supported element type, and compatible indexing or masking form.

### `convert-arm-sme-to-scf`

This pass lowers structured full-tile memory operations to loops over tile
slices.

Typical rewrites:

| Input | Lowered form |
|---|---|
| `arm_sme.tile_load` | `arm_sme.get_tile` or `arm_sme.zero`, an `scf.for` loop, and `arm_sme.load_tile_slice`. |
| `arm_sme.tile_store` | An `scf.for` loop and `arm_sme.store_tile_slice`. |

This pass is useful because the final intrinsic lowering operates naturally on
tile slices.

### `convert-arm-sme-to-llvm`

This pass lowers ArmSME tile operations to LLVM-compatible intrinsic wrapper
operations.

It performs tile allocation first. Then it lowers:

- `arm_sme.zero` to `arm_sme.intr.zero`;
- `arm_sme.load_tile_slice` to an `arm_sme.intr.ld1*` op;
- `arm_sme.store_tile_slice` to an `arm_sme.intr.st1*` op;
- `arm_sme.insert_tile_slice` to `arm_sme.intr.write.*`;
- `arm_sme.extract_tile_slice` to `arm_sme.intr.read.*`;
- `arm_sme.outerproduct` to `arm_sme.intr.mopa` for supported non-widening
  floating-point add cases;
- fused widening outer products to `arm_sme.intr.*mopa*` or
  `arm_sme.intr.*mops*` forms;
- `arm_sme.streaming_vl` to `arm_sme.intr.cntsd`, index casts, and scaling.

The pass also handles tile spills and fills when virtual tile allocation needs
temporary memory. If an operation still has an SME tile type after conversion
and is not one of the allowed pseudo operations, the pass reports an error.

### Common Pipeline Shape

A simplified ArmSME lowering path looks like this:

```text
linalg / vector / arith
  -> vectorization and vector cleanup
  -> arm-sme-vector-legalization
  -> convert-arith-to-arm-sme
  -> convert-vector-to-arm-sme
  -> arm-sme-outer-product-fusion
  -> convert-arm-sme-to-scf
  -> enable-arm-streaming
  -> convert-arm-sme-to-llvm
  -> LLVM lowering and translation
```

Real pipelines may interleave canonicalization, CSE, bufferization, and other
target-specific steps. The important conceptual order is: keep IR portable
early, introduce SME tile operations when the shapes match, lower structured
tile operations to slice operations, then allocate tiles and emit intrinsics.

## More examples

### Zero a Tile

```mlir
module {
  func.func @zero_tile() -> vector<[4]x[4]xf32> {
    %0 = arm_sme.zero : vector<[4]x[4]xf32>
    return %0 : vector<[4]x[4]xf32>
  }
}
```

This creates a virtual `f32` tile with zero contents. Before LLVM conversion,
it is still an SSA value. During `convert-arm-sme-to-llvm`, tile allocation
chooses a ZA tile ID and the operation lowers to `arm_sme.intr.zero`.

### Compute an Outer Product

```mlir
module {
  func.func @outer(
      %lhs: vector<[4]xf32>,
      %rhs: vector<[4]xf32>) -> vector<[4]x[4]xf32> {
    %tile = arm_sme.outerproduct %lhs, %rhs
      : vector<[4]xf32>, vector<[4]xf32>
    return %tile : vector<[4]x[4]xf32>
  }
}
```

This is the direct SME-shaped representation of an outer product. If an
accumulator is supplied, the result represents an accumulated update to that
tile.

### Use a Fused Widening Outer Product

```mlir
module {
  func.func @fused_f16_outer(
      %lhs: vector<[8]xf16>,
      %rhs: vector<[8]xf16>) -> vector<[4]x[4]xf32> {
    %tile = arm_sme.fmopa_2way %lhs, %rhs
      : vector<[8]xf16>, vector<[8]xf16> into vector<[4]x[4]xf32>
    return %tile : vector<[4]x[4]xf32>
  }
}
```

This is already close to an SME widening outer-product instruction. It is the
kind of operation `arm-sme-outer-product-fusion` tries to create from generic
outer-product chains.

### Query Streaming Vector Length

```mlir
module {
  func.func @streaming_words() -> index {
    %svl = arm_sme.streaming_vl <word>
    return %svl : index
  }
}
```

This returns the number of bytes, halfwords, words, or doublewords in the
streaming vector length depending on the `TypeSize` attribute.

## Follow one virtual tile into ZA

A build with the upstream test pipeline can follow the same
example further:

```bash
mlir-opt examples/slices-sme.mlir --test-lower-to-arm-sme \
  --convert-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir
```

In this build the load and store become
`llvm.aarch64.sme.ld1w.horiz` and `llvm.aarch64.sme.st1w.horiz`.
Both use tile ID zero and a varying **slice index**. The tile ID
identifies storage. The slice index selects a part of it. Neither
is the source buffer's row number when the starting offset is
nonzero.

Compare two schedules for a pair of outputs. In the first you
finish and store one before starting the next. The same tile can
be reused once its last consumer is done. In the second you
interleave updates to both accumulators. Now the first must
survive each update of the second. That may hide latency, but
it increases the live storage requirement. More unrolling can
introduce spill traffic rather than improve throughput.

This command is a translation experiment, not a complete calling
convention for a deployable SME kernel. Check streaming mode, ZA
ownership, preservation across calls and the target's supported
features before attempting execution. A caller and callee that
disagree about live ZA state can corrupt a result even when the
inner loop is perfect.

## Common mistakes

- `arm_sme` is target-specific. Do not introduce it before generic
  transformations have had a chance to run.
- Tile vector types must be valid SME tile shapes. A random 2-D scalable vector
  is not automatically legal.
- Most tile ops need tile allocation before LLVM conversion. Missing `tile_id`
  attributes are expected before allocation and an error after allocation is
  required.
- `arm_sme.tile_load` and `arm_sme.tile_store` are structured full-tile ops.
  The lower-level intrinsic path is slice-based.
- `arm_sme.outerproduct` masks operands, not result elements. This differs from
  how many beginners first think about matrix masks.
- Direct LLVM conversion of generic `arm_sme.outerproduct` currently supports
  non-widening floating-point add cases. Integer and subtract forms usually
  need earlier rewriting or fusion into supported widening operations.
- The fused 2-way and 4-way operations encode packed input layouts. They are
  not just spelling variants of generic outer products.
- Streaming mode and ZA mode are ABI-level choices. Adding them changes the
  function contract.
- Intrinsic wrapper ops are not portable IR. They should appear late, close to
  LLVM conversion.
- Some lowering patterns only handle exact tile shapes, exact multiples of tile
  shapes, or specific indexing maps.

## Source references

- [`mlir/include/mlir/Dialect/ArmSME/IR/ArmSME.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/IR/ArmSME.td)
- [`mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEOps.td)
- [`mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEIntrinsicOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEIntrinsicOps.td)
- [`mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEOpInterfaces.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEOpInterfaces.h)
- [`mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEEnums.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/IR/ArmSMEEnums.h)
- [`mlir/lib/Dialect/ArmSME/IR/ArmSME.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmSME/IR/ArmSME.cpp)
- [`mlir/include/mlir/Dialect/ArmSME/Utils/Utils.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/Utils/Utils.h)

Transform source files:

- [`mlir/include/mlir/Dialect/ArmSME/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/ArmSME/Transforms/Passes.td)
- [`mlir/lib/Dialect/ArmSME/Transforms/EnableArmStreaming.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmSME/Transforms/EnableArmStreaming.cpp)
- [`mlir/lib/Dialect/ArmSME/Transforms/OuterProductFusion.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmSME/Transforms/OuterProductFusion.cpp)
- [`mlir/lib/Dialect/ArmSME/Transforms/TileAllocation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmSME/Transforms/TileAllocation.cpp)
- [`mlir/lib/Dialect/ArmSME/Transforms/VectorLegalization.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/ArmSME/Transforms/VectorLegalization.cpp)

Conversion source files:

- [`mlir/lib/Conversion/ArithToArmSME/ArithToArmSME.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ArithToArmSME/ArithToArmSME.cpp)
- [`mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/VectorToArmSME/VectorToArmSME.cpp)
- [`mlir/lib/Conversion/ArmSMEToSCF/ArmSMEToSCF.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ArmSMEToSCF/ArmSMEToSCF.cpp)
- [`mlir/lib/Conversion/ArmSMEToLLVM/ArmSMEToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/ArmSMEToLLVM/ArmSMEToLLVM.cpp)
- [`mlir/include/mlir/Conversion/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/Passes.td)

Tests:

- [`mlir/test/Dialect/ArmSME`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/ArmSME)
- [`mlir/test/Conversion/ArithToArmSME`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ArithToArmSME)
- [`mlir/test/Conversion/VectorToArmSME`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/VectorToArmSME)
- [`mlir/test/Conversion/ArmSMEToSCF`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ArmSMEToSCF)
- [`mlir/test/Conversion/ArmSMEToLLVM`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/ArmSMEToLLVM)
- [`mlir/test/Integration/Dialect/Linalg/CPU/ArmSME`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Integration/Dialect/Linalg/CPU/ArmSME)
- [`mlir/test/Integration/Dialect/Vector/CPU/ArmSME`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Integration/Dialect/Vector/CPU/ArmSME)
