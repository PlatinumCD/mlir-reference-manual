# IREE `pcf` Dialect

A worker computes four values for the last tile of an output array.
Only two slots remain. The worker needs to know **where** it may write;
the next stage needs to know **when** it may read. A pointer alone
answers neither question.

IREE uses parallel control flow (`pcf`) during code generation to keep the
workers, their slices of a result, and the synchronization requirements
visible together. This lets a transformation move computation into the
worker that will use it, or combine two writes, before it must choose
specific allocations and barriers. A `!pcf.sref` is a shaped reference
within this model. Read its shape, its scope and any synchronization
information before trying to replace it with a [memref](memref.md).

## Publish just the last two values

[partial-tile.mlir](../examples/ecosystem/partial-tile.mlir) uses one
worker. That eliminates scheduling as a variable while we study how a
worker contributes to a result. The function updates an existing buffer;
it does not return a new tensor.

```mlir
func.func @tail(%dst: memref<6xi32>) {
  pcf.generic scope(#pcf.sequential)
      execute(%tile = %dst)[%worker: index, %count: index]
          : (!pcf.sref<6xi32, #pcf.sequential>) -> (memref<6xi32>) {
    %data = arith.constant dense<[21, 22, 23, 24]> : vector<4xi32>
    pcf.write_slice %data into %tile[4] [2] [1]
        : vector<4xi32> into !pcf.sref<6xi32, #pcf.sequential>
    pcf.return
  }
  return
}
```

Read the two lines after `scope` together. The worker's `%tile` is tied
to `%dst`, not a fresh allocation. The scope supplies a worker number
and a worker count. They are 0 and 1 here. The shaped reference covers
the **whole** six-element destination. The brackets on `write_slice`
restrict this particular contribution to offset 4, size 2, stride 1.

Starting with `[10, 11, 12, 13, 14, 15]`, the expected contents are
`[10, 11, 12, 13, 21, 22]`. Neither 23 nor 24 has a destination.
`pcf.return` has no operands: the worker has already communicated its
contribution through the reference. This is different from
`scf.yield` forwarding a loop-carried value to the next iteration.

## Remove one abstraction at a time

Run these commands from the manual root. The first produces an
intermediate file so you can see which part of the contract has already
been implemented.

```bash
iree-opt examples/ecosystem/partial-tile.mlir \
  --pass-pipeline='builtin.module(iree-pcf-resolve-tokens,iree-pcf-convert-sref-to-memref)' \
  -o storage.mlir
iree-opt storage.mlir \
  --pass-pipeline='builtin.module(iree-pcf-lower-structural-pcf,canonicalize)'
```

In `storage.mlir`, `pcf.generic` still groups the worker instructions,
but `%tile` has disappeared. Find `memref.subview` with the three
bracketed lists `[4] [2] [1]`. The two-element view starts at physical
offset 4. A `vector.transfer_write` begins at **zero within that view**.
Adding 4 again at the transfer would count the offset twice.

In the second dump, only ordinary arithmetic, memref, vector and function
operations remain. A one-worker scope needs no parallel loop in the final
function. Inspect the transfer's bounds: the four-element source did not
shrink, and the compiler did not promise that all four lanes fit.
The size of the destination view is what protects the tail here.

## Operations

::: {.op-index dialect="pcf"}
:::

Start with the region operations, then trace references through their reads and writes.

| Operation | Purpose |
| --- | --- |
| `pcf.alloc` | Allocate a `pcf.sref` value with static and/or dynamic shape. |
| `pcf.generic` | Execute a region across workers from a scope. |
| `pcf.loop` | Execute a region over an explicit iteration space mapped to a scope. |
| `pcf.br.cond_return` | Branch to another block or conditionally return from the parent PCF region. |
| `pcf.write_slice` | Write a tensor, vector, or memref slice into a `pcf.sref`. |
| `pcf.read_slice` | Read a tensor or vector slice from a `pcf.sref`. |
| `pcf.get_memref` | Extract a memref view from a `pcf.sref`, intentionally breaking synchronization guarantees. |
| `pcf.yield` | Yield values from a `pcf.generic` initializer region. |
| `pcf.return` | Return from a worker region without directly yielding parent results. |

### `pcf.alloc`

`pcf.alloc` creates a `pcf.sref`.

Use it when a PCF region needs scoped temporary storage. The result type
contains the shaped reference type. Dynamic dimensions in that type must be
provided as operands.

Example:

```mlir
%ref = pcf.alloc(%m, %n)
  : !pcf.sref<?x?xf32, #pcf.sequential>
```

Later conversion turns this allocation into a concrete `memref.alloc` with
layout and memory space derived from the scope.

### `pcf.generic`

`pcf.generic` executes a region across the workers of a scope. The region
receives worker ID and worker count arguments. It may also receive `pcf.sref`
arguments corresponding to tied or allocated results.

Example shape:

```mlir
%out = pcf.generic scope(#pcf.sequential)
  execute(%ref = %init)[%id: index, %count: index]
       : (!pcf.sref<?xf32, #pcf.sequential>) -> (tensor<?xf32>) {
  pcf.return
}
```

The operation is useful when the number of workers comes from the scope rather
than from an explicit loop bound. It also supports an optional `initialize`
region. The initializer runs once and can yield values that become leading
block arguments in the execute region.

### `pcf.loop`

`pcf.loop` executes a region for each point in an explicit iteration space. The
`count` operands define that space. The scope decides how those iterations are
distributed across available workers.

Example shape:

```mlir
%out = pcf.loop scope(#pcf.sequential) count(%n)
  execute(%ref = %init)[%i: index]
       : (!pcf.sref<?xf32, #pcf.sequential>) -> (tensor<?xf32>) {
  pcf.return
}
```

Use `pcf.loop` when the IR still needs a structured loop-like operation but
also needs PCF's scoped memory and synchronization model.

### `pcf.br.cond_return`

`pcf.br.cond_return` is a control-flow helper used inside `pcf.generic`. It
branches to a destination block when control should continue, or returns from
the parent PCF region when the condition requests it.

This matters for lowering because PCF regions may need structured early exit
semantics before they become ordinary `cf.cond_br` and return blocks.

### `pcf.write_slice`

`pcf.write_slice` writes a shaped value into a slice of a `pcf.sref`.

The source may be a ranked tensor, vector, or memref. The destination is a
`pcf.sref`. Like MLIR slice operations in other dialects, it uses offsets,
sizes, and strides. These can be static, dynamic, or mixed.

Conceptually:

```mlir
pcf.write_slice %tile into %ref[%offset] [%size] [1]
  : tensor<16xf32> into !pcf.sref<?xf32, #pcf.sequential>
```

This is how body code publishes a computed tile into the parent parallel
result.

### `pcf.read_slice`

`pcf.read_slice` reads a tensor or vector slice from a `pcf.sref`.

It is the inverse companion to `pcf.write_slice`: it provides a shaped value
that can be used by vector, linalg, arithmetic, or other code inside the PCF
region. When the result is a vector and the requested sizes are smaller than
the vector type, out-of-bounds vector elements are undefined.

### `pcf.get_memref`

`pcf.get_memref` extracts a memref view from a `pcf.sref`.

This is an escape hatch. The source comments are explicit that it breaks the
synchronization guarantees of the source shaped reference. Use it only when
the later conversion and codegen path can reason about the resulting memref
view.

The returned memref is expected to have a maximally dynamic layout and no
memory space before conversion. The conversion pass fills in the real layout
and memory space.

### `pcf.yield`

`pcf.yield` yields values from the initializer region of `pcf.generic`. Those
values become leading arguments in the execute region.

It is not the operation that produces the final results of `pcf.generic`; it is
only for initializer-to-execute data flow.

### `pcf.return`

`pcf.return` returns from a worker region in `pcf.generic` or `pcf.loop`.

It takes no operands. The parent operation is responsible for final result
state through tied or allocated `pcf.sref` values. This is why PCF writes use
`pcf.write_slice` rather than returning tensor values directly from each
worker.

## Attributes and Interfaces

PCF's attributes are small, but they are central to the dialect.

| Attribute or interface | Meaning |
| --- | --- |
| `#pcf.sequential` | A scope with one worker. It is useful for tests and sequentialized lowering paths. |
| `#pcf.test_scope` | A test-only scope attribute whose interface methods intentionally fail if queried. |
| `#pcf.sync_on_return` | A sync scope saying the reference is synchronized when the worker returns at the same scope. |
| `ScopeAttrInterface` | Lets scope attributes provide worker IDs, worker counts, barriers, memory spaces, and alignments. |
| `SyncScopeAttrInterface` | Lets sync attributes expand to concrete state and enqueue synchronization behavior for writes. |

PCF asks scope attributes how to materialize worker IDs, counts, barriers,
and memory spaces. That is what lets the same structural dialect serve CPU,
GPU, and accelerator lowering paths.

## Transformations and conversions

PCF has both transformations that optimize PCF IR and conversions that lower it
away.

### `iree-pcf-fuse-consumers`

This pass fuses consumers of `pcf.generic` and `pcf.loop` results back into the
PCF region.

It looks for consumers that implement MLIR's `TilingInterface`, and it also
handles `tensor.extract_slice`. The transformed IR clones or tiles the consumer
inside the PCF region and replaces the external use with new PCF writes. This
keeps producer and consumer computation close together, which is important for
tile-level codegen.

### `iree-pcf-fuse-producers`

This pass fuses destination-passing-style producers into `pcf.generic` or
`pcf.loop` through tied init arguments.

For example, a `linalg.fill` that initializes a tensor before PCF can often be
folded into the PCF region. The pass replaces `pcf.read_slice` uses with tiled
producer computations and updates the PCF init value to the producer's own DPS
init.

### `iree-pcf-fuse-pcf-writes`

This pass composes `pcf.write_slice` operations with nested `scf.forall`
producers.

Instead of writing the result of an entire inner parallel operation and then
writing that into a PCF destination, it moves the PCF write into the inner
parallel body and composes the offsets, sizes, and strides. This makes later
lowering see the write at the right granularity.

### `iree-pcf-resolve-tokens`

This pass resolves synchronization scopes attached to `pcf.sref` types.

It runs before `iree-pcf-convert-sref-to-memref`. A shaped reference with a sync
scope can expand into a shaped reference without that sync scope plus any
concrete state required by the synchronization attribute. For
`#pcf.sync_on_return`, the pass marks the parent `pcf.generic` or `pcf.loop`
with `sync_on_return`, so structural lowering knows to insert a barrier if the
scope can provide one.

### `iree-pcf-convert-sref-to-memref`

This is the main memory conversion pass.

It converts `pcf.sref` types to concrete `memref` types. It also lowers PCF
memory operations:

- `pcf.alloc` becomes `memref.alloc`;
- `pcf.write_slice` becomes subview/copy or vector transfer write logic;
- `pcf.read_slice` becomes subview plus vector transfer read logic;
- `pcf.get_memref` becomes a concrete memref view;
- PCF region arguments are rewritten from shaped refs to tied memref values.

After this pass, PCF's abstract shaped references should be gone.

### `iree-pcf-lower-structural-pcf`

This is the final structural lowering pass for the dialect.

It lowers:

- `pcf.generic` to `scf.execute_region`;
- `pcf.loop` to `scf.forall`;
- `pcf.return` to `scf.yield` or `scf.forall.in_parallel`, depending on parent;
- `pcf.br.cond_return` to `cf.cond_br` and a return block.

The pass expects PCF operations to no longer have tied results, because
`iree-pcf-convert-sref-to-memref` should already have handled memory results.
If `sync_on_return` is set, the pass asks the scope to insert a barrier after
the lowered operation.

### Test-Only Conversion Passes

The source tree also defines test passes:

- `iree-pcf-test-convert-forall-to-loops`;
- `iree-pcf-test-fold-forall-into-pcf-loop`;
- `iree-pcf-test-convert-forall-to-generic-nest`.

These expose reusable conversion helpers for tests and development. They are
useful for understanding the intended lowering patterns from `scf.forall` to
PCF, but they should not be confused with stable user-facing pipeline entry
points.

## Conversions in the Pipeline

A useful way to remember PCF lowering is:

```text
scf.forall / tensor parallel writes
  -> pcf.loop or pcf.generic
  -> pcf.sref values for scoped result storage
  -> token resolution
  -> memref conversion
  -> structural lowering to scf/cf
```

The order matters. If structural PCF were lowered before tokens and shaped
refs were resolved, the compiler would lose the structured information needed
to decide where synchronization and memory conversion belong.

## A synchronization requirement you can see

In a scratch copy, change both occurrences of `!pcf.sref<6xi32,
#pcf.sequential>` to `!pcf.sref<6xi32, sync(#pcf.sequential)>`.
Stop after just the first pass:

```bash
iree-opt sync-tail.mlir --pass-pipeline='builtin.module(iree-pcf-resolve-tokens)'
```

The reference loses its `sync(...)` wrapper and `pcf.generic` gains
`sync true`. The obligation moved from the type to the operation. It
has **not** been discharged. With the rest of this particular pipeline,
structural lowering diagnoses `failed to construct requested barrier`:
the sequential scope in this example does not provide the requested
barrier construction.

That failure makes the order of transformations concrete. Resolving
a token is a bookkeeping step; producing a valid target synchronization
mechanism is a separate step. In a real multi-worker kernel, check
which scope provides the barrier and which workers must reach it.
Dropping the requirement just to eliminate the diagnostic could let
another worker read an unfinished tile.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/PCF/IR/PCFOps.td)
- [Shaped references, scopes and synchronization attributes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/PCF/IR/PCFBase.td)
- [How synchronization becomes a property of the region](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/PCF/Transforms/test/resolve_tokens.mlir)
- [Partial vector writes and subviews](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/PCF/Transforms/test/convert_sref_to_memref.mlir#L170)
- [Scope-specific control flow and barrier construction](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Codegen/Dialect/PCF/Transforms/LowerStructuralPCF.cpp)
