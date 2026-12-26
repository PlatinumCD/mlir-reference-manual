# IREE `util` Dialect

In the [HAL dump](iree-hal.md) a function loads a command
buffer from a global instead of recording the same dispatch
on every call. Who put the command buffer there? Why can a
function trust the value it finds?

The `util` dialect carries parts of an IREE program that live
outside any one kernel: functions and calls, startup work,
persistent state, lists, byte buffers and error handling. These
operations can coexist with tensor computations near the start
of compilation and with device handles much later. To understand
them, separate **what happens once when a module instance is
initialized** from **what can happen on every invocation**.

## Where does a row start?

A tightly packed row contains three elements of four bytes each.
To reach the next row from the current one, advance 12 bytes.
Here is a deliberately indirect way to compute that stride,
[row-bytes.mlir](../examples/ecosystem/row-bytes.mlir):

```mlir
util.global private @width = 3 : i32
util.global private @stride : i32
util.initializer {
  %n = util.global.load @width : i32
  %four = arith.constant 4 : i32
  %bytes = arith.muli %n, %four : i32
  util.global.store %bytes, @stride : i32
  util.return
}
util.func public @row_bytes() -> i32 {
  %size = util.global.load @stride : i32
  util.return %size : i32
}
```

There are two kinds of names here. `@width` and `@stride` are
[symbols](terminology/symbol.md) that different bodies can
refer to. `%n` and `%bytes` are local SSA values. You cannot
refer to `%bytes` directly from `@row_bytes`. The initializer
stores the computed integer in a module global; the function
loads it when called.

Notice what the declarations **omit**. There is no `mutable`
on either global. `@width` already has an initial value.
`@stride` has none at its declaration, so the initialization
store supplies it. That store is compatible with an immutable
global. Arbitrary later writes from a public function would not be.

## How much of this code must run?

```bash
iree-opt examples/ecosystem/row-bytes.mlir \
  --iree-util-verify-initialization-order --iree-util-fold-globals
```

In this case the two globals and initializer disappear. The
remaining function contains an `arith.constant 12 : i32` and
a `util.return`. Work backwards from the load. No call can
replace the stride. The stride comes from a product whose two
inputs are constants. The private globals have no other
observable use. Once the product is folded there is nothing
left to initialize.

You can check the answer independently of the textual rewrite:

```bash
iree-compile examples/ecosystem/row-bytes.mlir \
  --iree-hal-target-backends=vmvx -o row.vmfb
iree-run-module --module=row.vmfb --device=local-task --function=row_bytes
```

The result is `i32=12`. There is no device kernel to find in
this particular computation. The VM can return the integer
directly. A real device selection or command buffer creation,
by contrast, may need information that only exists at runtime.
“Initialized once” and “known at compile time” are different
properties.

## Runtime types and attributes

The major `util` types are:

| Type | Meaning |
| --- | --- |
| `!util.buffer` | A reference-counted byte buffer modeled as pointer, offset, and length. |
| `!util.list<T>` | A dense typed list container. |
| `!util.ptr<T>` | A typed indirect reference to a runtime-addressable value. |
| `!util.object` | A placeholder for an unspecified runtime object. |
| `!util.unused` | A placeholder type used when a verifier needs a type even though the value is unused. |
| `!util.variant` | A runtime variant placeholder, often printed conceptually as `?`. |

The common `util` attributes are:

| Attribute | Meaning |
| --- | --- |
| `#util.int.assumption` | Integer assumptions such as unsigned minimum, maximum, or divisibility. |
| `#util.byte_pattern` | Serializable repeated byte pattern storage. |
| `#util.byte_range` | Offset and length in bytes. |
| `#util.composite` | A concatenation of serializable attributes into one byte sequence. |
| `#util.inline.never` | Inlining policy that disables inlining. |
| `#util.inline.always` | Inlining policy that requests inlining when legal. |
| `#util.null` | A typed null reference attribute. |
| `#util.preprocessing_pipeline` | Textual preprocessing pass pipeline attached to a function-like operation. |
| `#util.uninitialized` | Storage attribute whose contents may be undefined at runtime. |

These types and attributes explain much of the dialect's design. The dialect is concerned with object references, buffers, serialization, globals, initialization, and compiler/runtime metadata.

## Operation reference

::: {.op-index dialect="util"}
:::

### Type and Value Utilities

| Operation | What It Means |
| --- | --- |
| `util.null` | Produces a null value of a util reference-like type. |
| `util.cast` | Casts one util type to another, similar in spirit to a static or dynamic cast. |
| `util.cmp.eq` | Compares two values for equality. |
| `util.cmp.ne` | Compares two values for inequality. |
| `util.numeric.optional_narrow` | Records that a numeric narrowing is valid, but optional. Later passes may keep or remove the narrowing based on target policy. |
| `util.range.min` | Computes the minimum of range-like integer values. |
| `util.range.max` | Computes the maximum of range-like integer values. |
| `util.range.extents` | Computes the combined minimum and maximum extent of a set of ranges. |
| `util.align` | Aligns an offset up to a required power-of-two alignment. |
| `util.sizeof` | Returns the size in bytes of a datatype. |
| `util.switch` | A primitive value selection operation, useful before or during structural rewrites. |

### Compiler Hints

| Operation | What It Means |
| --- | --- |
| `util.assume.int` | Binds integer assumptions, such as range or divisibility, to values. |
| `util.hoistable_conversion` | Defines a conversion between inputs and outputs that may be hoisted when the types and users allow it. |
| `util.optimization_barrier` | Prevents optimizations from crossing a value boundary. |
| `util.unfoldable_constant` | Represents a constant that should not be folded by the compiler. |

### Structural Operations

| Operation | What It Means |
| --- | --- |
| `util.initializer` | A global initialization function. It is used to initialize module state and has ordering constraints with globals. |
| `util.func` | IREE's function operation. It can carry IREE ABI and policy information beyond generic `func.func`. |
| `util.call` | Calls a `util.func` or imported callable symbol. It can carry tied operand metadata. |
| `util.return` | Returns from a `util.func` or `util.initializer`. |
| `util.unreachable` | Terminator that marks code as unreachable at runtime. |
| `util.scf.unreachable` | Non-terminator unreachable marker for use inside SCF regions. |

### Globals

| Operation | What It Means |
| --- | --- |
| `util.global` | Declares a stateful global variable or constant. |
| `util.global.address` | Produces an indirect pointer-like reference to a global. |
| `util.global.load` | Loads a value directly from a named global. |
| `util.global.load.indirect` | Loads through an indirect global reference. |
| `util.global.store` | Stores a value directly into a named global. |
| `util.global.store.indirect` | Stores through an indirect global reference. |

### Lists

| Operation | What It Means |
| --- | --- |
| `util.list.create` | Creates a new empty list. |
| `util.list.construct` | Constructs a list with initial values. |
| `util.list.size` | Returns the list size in elements. |
| `util.list.resize` | Resizes a list to a new element count. |
| `util.list.get` | Reads an element from a list. |
| `util.list.set` | Writes an element into a list. |

### Buffers

| Operation | What It Means |
| --- | --- |
| `util.buffer.constant` | Creates a constant host-side byte buffer. |
| `util.buffer.alloc` | Allocates a buffer with undefined contents. |
| `util.buffer.dealloc` | Deallocates a buffer. |
| `util.buffer.slice` | Clones a subregion of a buffer. |
| `util.buffer.subspan` | Produces a reference to a subrange of a buffer. |
| `util.buffer.size` | Returns the total buffer storage size in bytes. |
| `util.buffer.storage` | Returns the underlying storage range for a buffer. |
| `util.buffer.copy` | Copies a byte range between buffers. |
| `util.buffer.compare` | Compares byte ranges from two buffers. |
| `util.buffer.fill` | Fills a byte range of a buffer with a value. |
| `util.buffer.load` | Loads a typed value from a byte buffer using buffer size, byte offset, and byte length. |
| `util.buffer.store` | Stores a typed value into a byte buffer using buffer size, byte offset, and byte length. |
| `util.buffer.hash` | Computes a hash over a byte range of a buffer. |

### Strings and Status

| Operation | What It Means |
| --- | --- |
| `util.string.format` | Formats a string from a template and arguments. |
| `util.string.itoa` | Converts an integer to its decimal string representation. |
| `util.status.check_ok` | Raises a global failure if a status value is not OK. |

## Transformations

| Pass | Role |
| --- | --- |
| `iree-util-apply-patterns` | Applies risky or IREE-specific canonicalization patterns. |
| `iree-util-attribute-call-graph` | Propagates call-related attributes from callees to call sites. |
| `iree-util-combine-initializers` | Combines global initializers into one initializer. |
| `iree-util-drop-compiler-hints` | Deletes compiler-only operations that have no runtime equivalent. Optionally keeps integer assumptions. |
| `iree-util-dump-module` | Writes the module to a textual or bytecode file path. |
| `iree-util-fixed-point-iterator` | Runs a nested pass pipeline until it reaches a fixed point. |
| `iree-util-ipo` | Performs basic inter-procedural optimization. |
| `iree-util-lift-cfg-to-scf` | Converts reducible unstructured CFG in `util.initializer` and `util.func` into structured SCF operations. |
| `iree-util-link-modules` | Links external function declarations from explicitly provided modules or library search paths. |
| `iree-util-optimize-int-arithmetic` | Optimizes integer arithmetic using dataflow analysis and rewrite patterns. |
| `iree-util-propagate-subranges` | Propagates resource subranges across the program. |
| `iree-util-strip-and-splat-constants` | Replaces constant globals with splat forms to reduce stored data. |
| `iree-util-strip-debug-ops` | Removes debug-only operations. |
| `iree-util-verify-initialization-order` | Verifies initializer and global mutation ordering constraints. |
| `iree-util-verify-structured-control-flow` | Ensures function-like operations contain no unstructured branch operations. |
| `iree-util-fold-globals` | Folds duplicate globals and propagates constants. |
| `iree-util-fuse-globals` | Fuses correlated globals together. |
| `iree-util-hoist-into-globals` | Hoists eligible constant expressions into globals, subject to a size-increase threshold. |
| `iree-util-simplify-global-accesses` | Hoists loads and sinks stores to shrink data dependency regions around variables. |
| `iree-util-import-resources` | Converts large inline dense attributes to resource-backed attributes that IREE can manage efficiently. |
| `iree-util-annotate-op-ordinals` | Adds globally unique IDs to operations for debugging. |
| `iree-util-test-conversion` | Tests util dialect conversion patterns. |
| `iree-util-test-float-range-analysis` | Tests floating-point range analysis. |
| `iree-util-test-integer-divisibility-analysis` | Tests integer divisibility analysis. |

## Conversions

The util conversion helpers are as important as the operations themselves.

`populateFuncToUtilPatterns` converts top-level `func.func`, `func.call`, and `func.return` into `util.func`, `util.call`, and `util.return`. During this conversion, IREE can preserve selected attributes such as reflection, stream affinity, VM interop metadata, versioning, side-effect information, and argument/result attributes. Generic `noinline` is translated into the util inlining policy `#util.inline.never`.

`populateMemRefToUtilPatterns` converts rank-0 and rank-1 identity-layout memrefs into `!util.buffer` by default, or into a caller-specified buffer type for multi-stage lowerings. `memref.global` becomes `util.global` plus a `util.initializer` that stores a `util.buffer.constant`. `memref.get_global` becomes `util.global.load`. `memref.alloca` becomes `util.buffer.alloc`. `memref.load` and `memref.store` become `util.buffer.load` and `util.buffer.store` with byte offsets computed from element size and indices.

`populateUtilConversionPatterns` updates util operations and nested util types under a type converter. It knows how to convert `!util.ptr<T>` by converting the target type, and `!util.list<T>` by converting the element type. It also provides generic conversion patterns for operations such as `util.assume.int`, `util.optimization_barrier`, `util.list.create`, `util.list.get`, and `util.list.set`.

`populateGenericStructuralConversionPatterns` rewrites structural operations in `util`, `func`, `cf`, `arith`, and `scf` when type conversion changes their operand, result, or region types. This is why util is common in cross-dialect conversion: it helps keep structure valid while types are changing.

## Break one assumption at a time

First change the declaration to `util.global private @stride = 0 : i32`
and run the initialization-order verifier on its own. Zero
seems like a harmless fallback, but the diagnostic says that
the immutable global has **both** an initial value and a store
in an initializer. Remove the redundant initialization. Making
the global mutable would change the program's contract to hide
an error in the example.

Next inspect [mutable-stride.mlir](../examples/ecosystem/mutable-stride.mlir).
This variant really does allow writes: it declares a mutable
stride and adds a public setter.

```bash
iree-opt examples/ecosystem/mutable-stride.mlir \
  --iree-util-verify-initialization-order --iree-util-fold-globals
```

The product still folds to 12. The load **doesn't** fold.
After a call to `set_stride(20)`, a later call to `row_bytes`
in the same module instance must observe 20. A test that starts
a fresh process for each call would test initialization twice
and miss this behavior.

Finally, imagine making only `@width` mutable and exposing a
setter for it. Would the stride automatically track the new
width? No. The initializer read a value once. It did not create
a live formula between the globals. If the intended behavior
is a stride that tracks width, compute it at the read or update
the stored stride along with the width. This same distinction
matters when a cached [HAL](iree-hal.md) object depends on
the device chosen at initialization.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Util/IR/UtilOps.td)
- [Legal stores, duplicate initialization and indirect calls](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Util/Transforms/test/verify_initialization_order.mlir)
- [Uniform and nonuniform writes](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Util/Transforms/test/fold_globals.mlir)
- [Constant propagation across global uses](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Util/Transforms/FoldGlobals.cpp)
- [Moving suitable expressions to initialization](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Util/Transforms/HoistIntoGlobals.cpp)
