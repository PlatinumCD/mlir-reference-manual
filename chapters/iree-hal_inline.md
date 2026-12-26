# IREE `hal_inline` Dialect

A program can accept a tensor from its caller, run a kernel and return
a tensor without submitting a command buffer to a device queue. This is
a useful execution model for local, synchronous work. But replacing a
dispatch with a function call does **not** make the caller's tensor into
a raw pointer. The caller still needs an agreed way to describe the shape,
element type and storage.

IREE's `hal_inline` dialect keeps that boundary while letting the host
work directly with local storage. It is used in both static and dynamic
inline execution. With a static executable the kernel can become a local
function. With a dynamic executable [HAL Loader](iree-hal_loader.md)
finds the entry point. The way the program interprets the input bytes is
much the same in both cases.

## Follow one buffer through three types

Compile [channel-bias.mlir](../examples/ecosystem/channel-bias.mlir)
from the manual root. This version pairs the static execution model with
a backend that can supply inline IR.

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-execution-model=inline-static \
  --iree-hal-target-backends=vmvx-inline --compile-to=hal -o static.mlir
grep -E 'hal_inline\.|util.call' static.mlir
```

Start at the public `@bias` function. The first input has six `f32`
elements in two rows. The second has three. The function's signature
uses `!hal.buffer_view` for **both**. How can it distinguish them?

1. `hal_inline.buffer_view.assert` checks the dimensions, element type
   and encoding carried by each view. Shape `[2, 3]` and shape `[3, 2]`
   both describe 24 bytes of dense `f32` data, but exchanging them would
   change which axis the bias applies to.
2. `hal_inline.buffer_view.buffer` obtains the `!hal.buffer` underlying
   each view. The buffer describes a byte range; it is not itself a
   two-dimensional matrix.
3. `hal_inline.buffer.storage` exposes `!util.buffer` storage for the
   local computation. The dispatch wrapper takes storage, ranges and
   other low-level arguments, not the caller's tensor types.
4. The output allocation produces a HAL buffer and its storage together.
   The `util.call` writes through the storage. A new buffer view describes
   the result to the caller. These two results of allocation do not
   imply two separate 24-byte copies.

In the dump, `24` is the requested result length, `2 * 3 * 4` bytes.
The allocation also specifies an alignment of 64. Alignment constrains
where an allocation begins. It does **not** change the logical result
to 64 bytes. Nor does "inline" require every helper function to have
been substituted into its caller: the dispatch wrapper is still visible.

## Which execution model fits?

Use the inline model when the intended runtime can execute this work
synchronously and provide the necessary local buffer services. If the
public contract must accept a fence, schedule work to overlap with
unrelated commands, or hand a future completion point to another system,
look at [Stream](iree-stream.md) and the full [HAL](iree-hal.md) path
before trying to remove synchronization.

## Operation reference

::: {.op-index dialect="hal_inline"}
:::

| Operation | What It Means |
| --- | --- |
| `hal_inline.buffer.allocate` | Allocates a new HAL buffer of at least the requested allocation size and returns both the HAL buffer and its `!util.buffer` storage. |
| `hal_inline.buffer.allocate.initialized` | Allocates a HAL buffer initialized from a slice of an existing `!util.buffer`. |
| `hal_inline.buffer.wrap` | Wraps host memory backed by a `!util.buffer` as a `!hal.buffer`. |
| `hal_inline.buffer.subspan` | Creates a HAL buffer reference to a subspan of another HAL buffer. |
| `hal_inline.buffer.length` | Returns the logical byte length of a HAL buffer. This may be smaller than the full underlying allocation. |
| `hal_inline.buffer.storage` | Returns the host backing storage of a HAL buffer as a `!util.buffer` subspan matching the HAL buffer's logical range. |
| `hal_inline.buffer_view.create` | Creates a `!hal.buffer_view` from a buffer, source offset, source length, element type, encoding type, and shape. |
| `hal_inline.buffer_view.assert` | Asserts that a buffer view has compatible tensor metadata, including shape, element type, and encoding. |
| `hal_inline.buffer_view.buffer` | Returns the HAL buffer backing a buffer view. |
| `hal_inline.buffer_view.element_type` | Returns the buffer view element type value. |
| `hal_inline.buffer_view.encoding_type` | Returns the buffer view encoding type value. |
| `hal_inline.buffer_view.rank` | Returns the rank of a buffer view. |
| `hal_inline.buffer_view.dim` | Returns one dimension value from a buffer view shape. |
| `hal_inline.buffer_view.trace` | Sends buffer views to a runtime trace sink under a string key. |
| `hal_inline.device.query` | Queries a runtime configuration value by category and key, returning an `ok` flag and a typed value. |

## Transformations and Passes

| Pass or Pattern | Role |
| --- | --- |
| `iree-hal-inline-executables` | Inlines translated executable functions into the host module. It extracts executable variant functions, builds dispatch wrapper functions, erases executable ops, and annotates stream dispatches with `hal_inline.target`. |
| `iree-hal-inline-conversion` | Converts supported stream, util, standard, and full HAL operations into the `hal_inline` dialect and supporting `util`, `arith`, `affine`, `func`, and `scf` IR. |
| `iree-hal-inline-memoize-regions` | Inlines the bodies of `hal.device.memoize` regions into the enclosing code. |
| `iree-hal-inline-static-transformation-pipeline` | Runs the transformations for the statically linked inline model. |
| `populateStreamToHALInlinePatterns` | Converts stream resources to `!hal.buffer` or `!util.buffer`, files to `!util.buffer`, and timepoints to `i64`. It also rewrites stream commands into direct buffer operations or direct calls. |
| `populateHALToHALInlinePatterns` | Converts full HAL buffer and buffer view operations into corresponding `hal_inline` operations or lower-level `util.buffer` operations. |
| `populateHALInlineToVMPatterns` | Lowers `hal_inline` operations to VM imports from the embedded `hal_inline` runtime module. |

## Conversion from Stream

The stream-to-inline conversion is the clearest place to see the dialect's restrictions.

Stream resources become buffers. External stream resources become `!hal.buffer` because they cross the public ABI boundary. Internal resources become `!util.buffer` because inline execution can use host storage directly. Resource allocation becomes `hal_inline.buffer.allocate`, while loads and stores become `util.buffer.load` and `util.buffer.store` against the resource's host storage.

Timepoints are simplified aggressively. Immediate and joined timepoints become constant zero `i64` values. Barriers and awaits simply return resources and resolved timepoints. Importing, exporting, or externally chaining timepoints is rejected because inline execution does not support timepoints across the ABI.

Command operations also become direct host operations. Flush, invalidate, and discard are erased. Fill and copy become `util.buffer.fill` and `util.buffer.copy`. Serial and concurrent command regions are inlined. Dispatch becomes a `util.call` to the function annotated by `iree-hal-inline-executables`.

Tensor import and export use buffer and buffer view operations. Importing from a HAL buffer can directly use the buffer. Exporting to a buffer view creates a `hal_inline.buffer_view.create` with element type, encoding type, and flattened shape operands.

## Conversion from Full HAL

The HAL-to-inline conversion preserves the parts of full HAL that make sense for inline execution. HAL element type, encoding type, memory type, and buffer usage constants become integer constants. HAL buffer subspan and length become `hal_inline.buffer.subspan` and `hal_inline.buffer.length`.

Full HAL buffer loads and stores do not remain HAL operations. The conversion obtains `hal_inline.buffer.storage`, obtains `hal_inline.buffer.length`, computes element byte size with `util.sizeof`, and uses `util.buffer.load` or `util.buffer.store`.

HAL buffer view creation, assertion, metadata accessors, dimension queries, and trace operations map directly to their `hal_inline.buffer_view.*` counterparts. This is the main ABI-preserving part of the dialect.

## Conversion to VM

Operations that survive folding can become VM import calls. The embedded `hal_inline.imports.mlir` module declares imports for buffer allocation, initialized allocation, wrapping, subspan, length, storage, buffer view creation, assertions, metadata queries, tracing, and device query.

Most op names map directly to import names, such as `hal_inline.buffer.allocate`, `hal_inline.buffer_view.rank`, and `hal_inline.buffer_view.trace`. `hal_inline.device.query` maps to the `hal_inline.device.query.i64` import. This import returns a pair: whether the query was recognized and the queried value.

This VM-import lowering is why the dialect is a module dialect rather than just a set of helper rewrites. It defines a runtime ABI surface.

## Canonicalization and Verification

`hal_inline.buffer.length` can fold by finding an existing size-aware value for the buffer. `hal_inline.buffer.storage` can fold through `hal_inline.buffer.allocate` and `hal_inline.buffer.allocate.initialized` to return the already-known storage result.

`hal_inline.buffer_view.create` canonicalizes through `hal_inline.buffer.subspan` by folding the subspan offset into the view creation offset and using the original source buffer. `hal_inline.buffer_view.buffer` can fold away when the buffer view was created in the same scope, returning the original source buffer directly.

`hal_inline.device.query` verifies that a default value, when provided as a typed attribute, has the same type as the query value result. This matters because device query keys are target-dependent and the fallback value must match the expected result type.

## Fold a nested byte range

[inline-window.mlir](../examples/ecosystem/inline-window.mlir) isolates
a smaller problem. Assume the base buffer has at least 48 bytes.

```mlir
util.func public @window(%base: !hal.buffer) -> !hal.buffer_view {
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %four = arith.constant 4 : index
  %f32 = arith.constant 553648160 : i32
  %dense = arith.constant 1 : i32
  %span = hal_inline.buffer.subspan<%base : !hal.buffer>[%c16, %c32] : !hal.buffer
  %v = hal_inline.buffer_view.create buffer(%span : !hal.buffer)[%c8, %c16]
      shape([%four]) type(%f32) encoding(%dense) : !hal.buffer_view
  util.return %v : !hal.buffer_view
}
```

The first pair of brackets means **offset 16, length 32**, giving the
half-open interval `[16, 48)` in the base. The view starts 8 bytes into
that interval and spans another 16 bytes. Its range relative to the base
is `[24, 40)`. Four dense `f32` elements fit. The integer codes for type
and encoding are the ones emitted for `f32` and dense row-major data
in the preceding dump.

```bash
iree-opt examples/ecosystem/inline-window.mlir --canonicalize --cse
```

The result contains one view of the original buffer with offset 24 and
length 16. The intermediate `buffer.subspan` disappeared. Add **offsets**
when composing these windows, not lengths. And first establish that
each window fits its immediate parent. An access that happens to fit
the original allocation can still exceed the slice the caller authorized.

As a separate experiment, change the static compile command above to
use `vmvx` instead of `vmvx-inline`. The compiler rejects that target
for `InlineStatic`. A backend producing a loadable binary is not
interchangeable with one supplying IR for a direct call.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Inline/IR/HALInlineOps.td)
- [Inlining and conversion passes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Inline/Transforms/Passes.td)
- [Dispatch wrappers in the host module](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Inline/Transforms/test/inline_executables.mlir)
- [Folding lengths, storage and nested offsets](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Inline/IR/test/buffer_folding.mlir)
- [Which timepoint operations can be eliminated](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Modules/HAL/Inline/Conversion/StreamToHALInline/test/timepoint_ops.mlir)
