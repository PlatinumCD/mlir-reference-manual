# ONNX-MLIR `krnl` Dialect

The [ONNX example](onnx-mlir-onnx.md) says “add a bias.” It
doesn't say how many loops to use, how much of a row to work
on at once, or how to avoid reading beyond the final element.
The Krnl dialect lets ONNX-MLIR address those questions while
the compiler still knows which indexes belong to the original
problem.

The distinction to watch is **a loop handle versus a loop
index**. You can split a loop into two before either loop runs.
The handle names something the compiler can schedule. An index
names a position the generated program will visit. This is why
loop handles are useful even though MLIR already has
[Affine](affine.md) and [SCF](scf.md) loops.

## Where the broadcast went

Ask the ONNX-MLIR optimizer to lower
[onnx-bias.mlir](../examples/ecosystem/onnx-bias.mlir) through
the CPU-oriented path:

```bash
onnx-mlir-opt examples/ecosystem/onnx-bias.mlir \
  --shape-inference --convert-onnx-to-krnl
```

Look for a result allocation and a loop body that implements
the following pseudocode. Optimizations can change the loop
nest and introduce helper operations, so follow the indices
into the memory accesses instead of matching temporary names.

```text
for r in [0, 2):
  for c in [0, 3):
    result[r, c] = x[r, c] + b[c]
```

When `r` advances from 0 to 1, the address in `x` changes.
At the same `c`, the address in `b` does not. That missing row
index on the second load implements the model's broadcast. A
different strategy could hoist or vectorize that load. It
could not use `b[r]` and still implement the same model.

## Ten elements in blocks of four

The [blocked.mlir](../examples/ecosystem/blocked.mlir) example
isolates a scheduling choice by simplifying the body to doubling
one input. Assume two distinct, valid buffers. Read the first
three lines in the body as a plan for the iteration space.

```mlir
func.func @double(%src: memref<10xf32>, %dst: memref<10xf32>) {
  %loop = krnl.define_loops 1
  %block, %inner = krnl.block %loop 4 :
      (!krnl.loop) -> (!krnl.loop, !krnl.loop)
  krnl.iterate(%block, %inner) with (%loop -> %i = 0 to 10) {
    %x = krnl.load %src[%i] : memref<10xf32>
    %twice = arith.addf %x, %x : f32
    krnl.store %twice, %dst[%i] : memref<10xf32>
  }
  return
}
```

- `define_loops 1` gives the compiler one original dimension.
  There is not yet a lower bound, upper bound or induction value.
- `block` produces two handles. It expresses “work in groups of
  four” without changing the number of source elements.
- `iterate` names the two scheduled loops first. The `with`
  clause binds the **original** dimension to `%i` and records
  its half-open interval. The body still uses a single index.
- The arithmetic is plain `arith.addf`. Krnl didn't need to
  invent another floating-point addition to own the schedule.

```bash
onnx-mlir-opt examples/ecosystem/blocked.mlir -O3 --convert-krnl-to-affine
```

Trace the expected index sets rather than assuming a particular
spelling of the affine maps:

| Block start | Upper bound | Logical indices | Number of stores |
|---:|---:|---|---:|
| 0 | `min(0 + 4, 10)` | 0, 1, 2, 3 | 4 |
| 4 | `min(4 + 4, 10)` | 4, 5, 6, 7 | 4 |
| 8 | `min(8 + 4, 10)` | 8, 9 | 2 |

There must be ten stores, not twelve and not eight. On input
`[1, 2, ..., 10]`, the last two outputs must be 18 and 20.
A vector tail must preserve the same limits even if the machine
instruction works on four elements at once.

## Core Types

The dialect defines two custom types:

```text
!krnl.loop
!krnl.string
```

`!krnl.loop` is a symbolic loop handle. It is produced by
`krnl.define_loops`, transformed by scheduling operations such as `krnl.block`,
`krnl.permute`, `krnl.unroll`, and `krnl.parallel`, and consumed by
`krnl.iterate`. The handle is not the final induction variable. It is a
compiler token that lets Krnl describe a loop schedule before final Affine or
SCF loops exist.

`!krnl.string` represents string data used by operations such as `krnl.strlen`,
`krnl.strncmp`, and `krnl.find_index`. During LLVM lowering it is converted to
an LLVM-compatible representation.

## Operation reference

::: {.op-index dialect="krnl"}
:::

The loop operations change the schedule; the buffer and runtime operations
describe the work that remains to be implemented.

## Loop and Schedule Operations

The loop model begins with `krnl.define_loops`, which creates one or more
`!krnl.loop` handles. Those handles can be transformed before they are lowered.

`krnl.block` splits a loop into a block loop and a local loop. This is the Krnl
way to describe tiling. `krnl.permute` reorders loop handles. `krnl.unroll`
marks a loop for full unrolling. `krnl.parallel` marks one or more Krnl loops as
parallel and may carry a requested thread count or processor binding.

`krnl.collapse` combines a perfect nest into one loop. With
two rows and three columns, the new loop has six iterations.
For zero-based unit steps, flat iteration 4 corresponds to
row `4 / 3 = 1` and column `4 % 3 = 1` using integer division.
`krnl.get_induction_var_value` can still supply both original
indices. Collapsing the schedule does not require flattening
the buffer or changing its indexing convention.

`krnl.iterate` is the region operation that turns scheduled loop handles into a
nested loop computation. It records original loops, optimized loops, lower
bounds, upper bounds, and optional loop-carried values. Its body is terminated
by `krnl.yield`.

`krnl.get_induction_var_value` maps symbolic loop handles back to concrete
induction values inside the body. This is important after blocking or
permutation, because the loop handle may no longer correspond directly to a
simple source index.

`krnl.movable` is an internal helper used during Krnl-to-Affine lowering. It
temporarily holds operations that must move under newly materialized loops when
the loop nest is not perfectly nested yet.

## Memory and Buffer Operations

Krnl uses memrefs heavily. `krnl.load` and `krnl.store` are Krnl-level memory
access operations. They make memory effects explicit while still participating
in Krnl-specific lowering.

`krnl.memcpy` copies a number of elements from one memref to another using
linear offsets. `krnl.memset` fills a buffer with a value and has a `delayed`
mode for normalized memrefs. `krnl.get_linear_offset_index` computes a linear
offset from a multidimensional memref index. `krnl.prefetch` records a prefetch
request with locality and cache attributes.

`krnl.vector_type_cast` views a memref with scalar element type as a memref with
vector element type. This supports SIMD lowering without changing the underlying
storage.

`krnl.global` holds constant data. It can carry a name, dense value, offset, and
alignment. During LLVM lowering, globals can become embedded data, large
read-only data, or external constant-file data depending on compiler options.

## Tiled Kernel Operations

`krnl.matmul` is a specialized tiled matrix multiplication operation. It
represents a local matrix multiply over A, B, and C buffers or original memrefs,
with global start indices, global upper bounds, optional tile-size attributes,
and optimization flags such as `simdize`, `unroll`, and `overcompute`.

`krnl.copy_to_tile_buffer` fills a tile buffer from source memory, optionally
padding or transposing. `krnl.copy_from_tile_buffer` writes a tile buffer back to
destination memory. These operations let ONNX-MLIR describe cache tiling around
matrix multiplication and related kernels before expanding to affine loops.

`krnl.specialized_kernel` is an interface-bearing operation for specialized
kernel lowering. It is a hook point rather than an ordinary ONNX computation
operation.

## Sequence Operations

ONNX sequences are implemented using memrefs of memrefs in this path. Krnl has
four sequence operations:

```text
krnl.seqalloc
krnl.seqdealloc
krnl.seqextract
krnl.seqstore
```

`krnl.seqalloc` allocates sequence storage. `krnl.seqdealloc` performs deep
deallocation of the sequence and its elements. `krnl.seqextract` reads an
element and usually copies it so ownership and deallocation remain correct.
`krnl.seqstore` stores an element into existing sequence storage.

The `convert-seq-to-memref` pass lowers these operations to memref and standard
operations. In the normal compiler pipeline this pass is currently guarded by
pipeline choices, but it is the dedicated lowering path for Krnl sequence ops.

## Runtime, Calls, and Utility Operations

`krnl.call` is a generic external-call operation. It lets an ONNX op lower to a
runtime or library call at Krnl level. Its operands include output and input
memrefs, and attributes can be copied from the original ONNX operation.

`krnl.entry_point` records the ONNX model entry point, number of inputs,
number of outputs, and JSON-like signature data. `convert-krnl-to-llvm` uses it
to generate runtime entry point and signature functions for the compiled model.

`krnl.noValue` represents absence of a value, usually for optional ONNX
operands. It lowers to a null-like representation when appropriate.

`krnl.runtime_instrument` and `krnl.runtime_instrument_init` support profiling
or debugging instrumentation. `krnl.print` and `krnl.print_tensor` lower to
runtime printing helpers.

String and helper operations include `krnl.strlen`, `krnl.strncmp`,
`krnl.find_index`, and `krnl.random_normal`. Math helper operations include
`krnl.round_even`, `krnl.erf`, `krnl.isinf`, `krnl.isnan`, `krnl.acos`,
`krnl.acosh`, `krnl.asin`, `krnl.asinh`, `krnl.atan`, `krnl.atanh`, and
`krnl.tan`.

## Region and Terminator Operations

`krnl.region` is an affine-scope boundary. It exists so Krnl loops inside it can
be converted to affine loops when their bounds are defined at the right scope.
It does not make the enclosed loops affine by itself. After affine lowering has
run, `lower-krnl-region` moves the operations out and erases the region.

`krnl.terminate` is the terminator used by some Krnl regions. `krnl.yield`
terminates `krnl.iterate` bodies and returns loop-carried values to the parent
operation.

## Transformations and conversions

The following names cover several pipelines, not a mandatory pass order:

```text
convert-onnx-to-krnl
convert-krnl-to-affine
lower-krnl-region
convert-seq-to-memref
process-krnl-parallel-clause
scf-parallel-private
buffer-omploop-hoisting
instrument
instrument-cleanup
convert-krnl-to-llvm
```

`convert-onnx-to-krnl` lowers ONNX operations into Krnl and supporting standard
dialects. It has options for tiling, SIMD, parallelization, fast math,
intermediate IR emission for tests, and forcing selected ops to become
`krnl.call`.

`convert-krnl-to-affine` interprets Krnl loop operations. It lowers
`krnl.define_loops`, `krnl.iterate`, `krnl.block`, `krnl.permute`,
`krnl.unroll`, `krnl.get_induction_var_value`, `krnl.matmul`,
`krnl.copy_to_tile_buffer`, `krnl.copy_from_tile_buffer`, `krnl.memset`, and
related operations into Affine, Vector, MemRef, and standard MLIR operations.
With parallelization enabled, it also carries parallel loop information forward.

`lower-krnl-region` erases `krnl.region` after affine lowering has made the
scope wrapper unnecessary.

`process-krnl-parallel-clause` migrates information from Krnl parallel clauses
to OpenMP parallel operations after OpenMP lowering. `scf-parallel-private` and
`buffer-omploop-hoisting` are supporting passes for safe and efficient OpenMP
parallel memory behavior.

`convert-krnl-to-llvm` completes lowering to LLVM. It handles remaining Krnl
operations such as entry points, globals, external calls, string helpers,
printing, instrumentation, random normal generation, `krnl.noValue`, and the
runtime ABI. It also emits model signature functions, compilation metadata,
constant-file loading helpers when requested, C wrapper attributes, and runtime
calls used by the ONNX-MLIR execution library.

## Does a better schedule exist?

Change the block factor to 5. Both groups now fit exactly.
Does that make the program faster? Not necessarily. A factor
that divides a toy input evenly may fit the target's vector
width or cache poorly. For a real kernel measure more than one
size, including one below the tile width, one exact multiple
and one just above it.

Before introducing `krnl.parallel`, draw the addresses each
iteration reads and writes. In `@double` with disjoint buffers,
iteration 4 reads only `src[4]` and writes only `dst[4]`.
Suppose instead that the destination starts one element inside
the source allocation. The first store could overwrite the next
iteration's input. Equal memref types don't establish
non-aliasing. Tiling, changing the order and parallel execution
are separate transformations with different proof obligations.

Finally, an unfamiliar `krnl.*` after affine lowering isn't
necessarily a missed loop. A model entry point, runtime call or
string operation has no loop-shaped implementation to emit.
Follow the remaining operations into `convert-krnl-to-llvm`
before concluding a pipeline stopped too early.

## Sources and tests

- [Dialect definitions](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Dialect/Krnl/Krnl.td)
- [Blocking tests](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/test/mlir/krnl/block.mlir) show both exact and bounded final tiles.
- [Schedule interpretation and affine lowering](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Conversion/KrnlToAffine/ConvertKrnlToAffine.cpp)
- [From model operations to indexed loads and stores](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/test/mlir/conversion/onnx_to_krnl/Math/Elementwise.mlir)
- [Krnl pass definitions](https://github.com/onnx/onnx-mlir/blob/20907382691e30fd0f672774302952c8234e94e5/src/Transform/PassesKrnl.td)
- [Runtime and LLVM lowering](https://github.com/onnx/onnx-mlir/tree/20907382691e30fd0f672774302952c8234e94e5/src/Conversion/KrnlToLLVM)
