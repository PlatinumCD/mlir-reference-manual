# IREE `stream` Dialect

An asynchronous device can hand you a reference to an output
before it has finished writing the first byte. Which value
should a later operation depend on: the reference or the
completion of the write?

It needs both. In IREE's Stream dialect a **resource** names
storage and a **timepoint** describes progress. Knowing which
bytes to read doesn't tell you when they will be ready. Keeping
these two facts separate lets the compiler place independent
work between starting a computation and waiting for its result.

## Account for the bytes

Compile the [same bias function](../examples/ecosystem/channel-bias.mlir)
we examined in [Flow](iree-flow.md). Find `util.func public @bias`
in the result:

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=stream -o stream.mlir
```

Near `stream.cmd.dispatch` you should find three resource
bindings. Match each to a tensor **by its uses**, not just
its size. The numbers below assume the dense, unpacked `f32`
representation of this example.

| Role | Shape | Byte range | Access |
|---|---|---|---|
| Matrix | `2x3` | `[0,24)` | read |
| Bias | `3` | `[0,12)` | read |
| Result | `2x3` | `[0,24)` | write |

The two ranges starting at zero with length 24 refer to
different resources in this dump. Equal offsets are not
evidence of aliasing. Look through `stream.cmd.execute`'s
`with` list to match each block argument to its outer value.
The matrix comes from `stream.tensor.import`. The result
comes from `stream.resource.alloca`. The bias occupies 12
bytes even though its three values contribute to six additions.

Does this prove that the kernel transfers exactly 60 bytes?
No. These are **accessible ranges**. A cache might satisfy
multiple reads of the bias. A backend might require padded
allocations. An allocator might reuse a larger block. The
binding sizes alone aren't a performance counter.

## Follow two completion events

Read the synchronous entry point in order:

1. `stream.resource.alloca` returns a reference **and** a
   timepoint for the allocation. That timepoint cannot certify
   the contents: the allocation is explicitly uninitialized.
2. `stream.cmd.execute` awaits the allocation timepoint, binds
   the three resources and contains the dispatch. It produces
   a second timepoint representing completion of the commands.
3. `stream.timepoint.await` uses the second timepoint before
   `stream.tensor.export` exposes the result to the synchronous
   caller. Waiting on the first event instead could expose an
   allocated buffer containing no answer.

This relates two views of one program. The SSA use of a result
tensor in Flow implied that its value was available. Stream
reconstructs that guarantee with references, byte ranges and
dependencies. [HAL](iree-hal.md) can then represent those
dependencies using the device queue and fences.

## Make the size a runtime calculation

```bash
iree-compile examples/ecosystem/dynamic-add.mlir \
  --iree-hal-target-backends=vmvx --compile-to=stream -o dynamic-stream.mlir
```

In [dynamic-add.mlir](../examples/ecosystem/dynamic-add.mlir)
the length isn't a constant. Follow `hal.buffer_view.dim`
to an `arith.muli` by 4, then find the product in the braces
after `!stream.resource<external>`. For length 7, the tensor
dimension is 7 but the resource size is 28. For length zero,
the required range is empty. Neither case changes the rank.
Mistaking these quantities can produce a program that passes
every length test with byte elements and fails as soon as the
element type becomes `f32`.

## Resource and timeline types

`!stream.timepoint` represents a point in the execution timeline. If a resource
is produced with a timepoint, it is not safe to use the resource until that
timepoint has been reached. Timepoints make ordering explicit while still
allowing the compiler to move waits, join dependencies, and preserve
concurrency.

`!stream.resource<...>` represents managed storage. The lifetime parameter is
critical:

| Lifetime | Meaning |
| --- | --- |
| `!stream.resource<*>` | Lifetime has not been analyzed yet. |
| `!stream.resource<external>` | Storage is externally managed, often at an ABI boundary. |
| `!stream.resource<staging>` | Staging storage used for upload/download paths. |
| `!stream.resource<transient>` | Short-lived storage used across stream operations. |
| `!stream.resource<variable>` | Long-lived mutable storage. |
| `!stream.resource<constant>` | Immutable long-lived storage, often program constants. |

`!stream.channel` represents a participant in a collective communication group.
`!stream.file` represents a file handle for async file I/O into or out of
resources. `!stream.binding` represents a resource binding visible inside an
executable dispatch function. `!stream.test.fence` is test-only infrastructure
for Stream timeline tests.

## Attributes

Important attributes include `#stream.collective`, which describes collective
operations such as all-gather, all-reduce, broadcast, send, and receive;
`#stream.partitioning_config`, which guides partitioning tradeoffs such as
debuggability, peak memory, or concurrency; `#stream.resource_config`, which
captures resource constraints such as allocation limits, alignment, range
limits, index bit width, aliasing policy, and memory model; and
`#stream.parameter.named`, which names externally defined parameter storage.

These attributes are not decorative. They guide how Stream chooses memory
layouts, dispatch boundaries, transfer behavior, and target-specific lowering.

## Three phases of Stream

`stream.tensor.*` operations still talk about tensors, shapes, encodings, and
tensor imports/exports. This phase preserves high-level information needed to
choose storage sizes and layouts.

`stream.async.*` operations work on `!stream.resource` values and represent
asynchronous work. They model allocation, copies, fills, updates, dispatches,
collectives, function calls, and timepoint-producing execution regions.

`stream.cmd.*` operations are later command-phase operations. They are closer to
what HAL command buffers and runtime issue paths need: flushes, invalidates,
copies, fills, dispatches, serial/concurrent command regions, and command-side
parameter I/O.

Timepoint operations cut across the phases. They let Stream represent when work
is complete without forcing every operation to become a blocking host wait.

## Operation reference

::: {.op-index dialect="stream"}
:::

### Resources, files and tensors

| Operation | Meaning |
| --- | --- |
| `stream.context.resolve` | Resolves low-level context resources for an affinity. |
| `stream.resource.alloc` | Allocates persistent resource storage. |
| `stream.resource.alloca` | Allocates transient asynchronous resource storage. |
| `stream.resource.dealloca` | Frees transient storage after a timepoint. |
| `stream.resource.retain` | Retains ownership of a resource. |
| `stream.resource.release` | Releases an ownership claim and reports terminal ownership. |
| `stream.resource.is_terminal` | Checks whether the current owner is the last owner. |
| `stream.resource.size` | Returns resource storage size in bytes. |
| `stream.resource.try_map` | Tries to map host memory into a resource. |
| `stream.resource.load` | Loads a value from a resource byte range. |
| `stream.resource.store` | Stores a value into a resource byte range. |
| `stream.resource.pack` | Packs multiple resource slices into a larger resource layout. |
| `stream.resource.constants` | Represents constant resource storage. |
| `stream.resource.subview` | Creates a resource subview. |
| `stream.resource.transients` | Represents user-provided transient storage. |
| `stream.file.constant` | Creates or references a file handle constant. |
| `stream.file.read` | Reads file data into a resource. |
| `stream.file.write` | Writes resource data to a file. |
| `stream.tensor.import` | Imports an external tensor-like value into Stream. |
| `stream.tensor.export` | Exports a Stream tensor/resource value outward. |
| `stream.tensor.sizeof` | Computes the encoded storage size of a tensor. |
| `stream.tensor.empty` | Creates an uninitialized tensor value. |
| `stream.tensor.constant` | Creates a tensor from constant or parameter data. |
| `stream.tensor.splat` | Creates a tensor filled with one scalar value. |
| `stream.tensor.clone` | Clones a tensor value. |
| `stream.tensor.encode` | Applies an encoding transformation to a tensor. |
| `stream.tensor.slice` | Produces a tensor slice. |
| `stream.tensor.fill` | Fills a tensor range. |
| `stream.tensor.update` | Updates part of a tensor with another tensor. |
| `stream.tensor.load` | Loads a scalar or vector from a tensor. |
| `stream.tensor.store` | Stores a scalar or vector into a tensor. |
| `stream.tensor.trace` | Emits tensor tracing/debug information. |
| `stream.tensor.dispatch` | Dispatches executable work over tensor operands. |
| `stream.tensor.parameter.load` | Loads tensor data from a parameter scope. |
| `stream.tensor.parameter.write` | Writes tensor data to a parameter scope. |

### Async Operations

| Operation | Meaning |
| --- | --- |
| `stream.async.alloca` | Allocates an async resource. |
| `stream.async.constant` | Creates an async constant resource. |
| `stream.async.splat` | Creates an async resource filled with one value. |
| `stream.async.clone` | Clones an async resource. |
| `stream.async.slice` | Creates an async resource slice. |
| `stream.async.fill` | Fills an async resource range. |
| `stream.async.update` | Updates a target resource with another resource. |
| `stream.async.copy` | Copies bytes between async resources. |
| `stream.async.collective` | Performs a collective operation over resources. |
| `stream.async.barrier` | Creates a dependency barrier for async resources. |
| `stream.async.transfer` | Transfers a resource between compatible lifetimes or affinities. |
| `stream.async.cast` | Casts a resource lifetime/type view. |
| `stream.async.load` | Loads a value from an async resource. |
| `stream.async.store` | Stores a value into an async resource. |
| `stream.async.dispatch` | Dispatches executable work over async resources. |
| `stream.async.func` | Declares an async streamable function. |
| `stream.async.call` | Calls an async streamable function. |
| `stream.async.execute` | Groups async work into a timepoint-producing execution region. |
| `stream.async.concurrent` | Groups async work that may run concurrently. |
| `stream.async.parameter.load` | Loads async resources from parameters. |
| `stream.async.parameter.read` | Reads a resource from a parameter scope. |
| `stream.async.parameter.write` | Writes a resource to a parameter scope. |
| `stream.async.parameter.gather` | Gathers multiple parameter resources. |
| `stream.async.parameter.scatter` | Scatters multiple resources to parameters. |

### Command Operations

| Operation | Meaning |
| --- | --- |
| `stream.cmd.flush` | Flushes resource writes for command execution. |
| `stream.cmd.invalidate` | Invalidates resource ranges before reads. |
| `stream.cmd.discard` | Discards resource contents before overwrite. |
| `stream.cmd.fill` | Fills a resource range. |
| `stream.cmd.copy` | Copies a resource range. |
| `stream.cmd.collective` | Issues a command-phase collective. |
| `stream.cmd.dispatch` | Issues a command-phase executable dispatch. |
| `stream.cmd.func` | Declares a command-phase streamable function. |
| `stream.cmd.call` | Calls a command-phase streamable function. |
| `stream.cmd.execute` | Executes a dependency-aware command sequence. |
| `stream.cmd.serial` | Executes nested command ops serially. |
| `stream.cmd.concurrent` | Executes nested command ops concurrently. |
| `stream.cmd.parameter.load` | Loads command-phase resources from parameters. |
| `stream.cmd.parameter.read` | Reads a parameter resource. |
| `stream.cmd.parameter.write` | Writes a parameter resource. |
| `stream.cmd.parameter.gather` | Gathers parameter resources. |
| `stream.cmd.parameter.scatter` | Scatters resources to parameters. |

### Synchronization, Dispatch, and Utilities

| Operation | Meaning |
| --- | --- |
| `stream.timepoint.immediate` | Produces an already-reached timepoint. |
| `stream.timepoint.import` | Imports an external synchronization object as a timepoint. |
| `stream.timepoint.export` | Exports a timepoint to an external type. |
| `stream.timepoint.chain_external` | Chains a timepoint through an external synchronization value. |
| `stream.timepoint.join` | Joins multiple timepoints. |
| `stream.timepoint.barrier` | Produces a timepoint for resource availability. |
| `stream.timepoint.await` | Waits for a timepoint before exposing resources. |
| `stream.channel.create` | Creates a collective communication channel. |
| `stream.channel.split` | Splits a channel by color and key. |
| `stream.channel.rank` | Returns the local rank in a channel. |
| `stream.channel.count` | Returns the participant count in a channel. |
| `stream.executable` | Defines a generic executable module. |
| `stream.executable.end` | Terminates a `stream.executable`. |
| `stream.executable.export` | Defines a dispatch entry point. |
| `stream.binding.subspan` | Creates an alias to subspan data in an executable binding. |
| `stream.dispatch.workgroup.id` | Returns the current workgroup id dimension. |
| `stream.dispatch.workgroup.count` | Returns the workgroup count dimension. |
| `stream.dispatch.workgroup.size` | Returns the workgroup size dimension. |
| `stream.return` | Returns from Stream regions/functions. |
| `stream.yield` | Yields from Stream execution regions. |
| `stream.test.timeline_op` | Test-only timeline interface operation. |
| `stream.test.timeline_aware` | Test-only timeline-aware operation. |

## Transformations

| Pass | Role |
| --- | --- |
| `iree-stream-conversion` | Converts supported Flow, tensor, util, HAL ABI, and control-flow inputs into Stream. |
| `iree-stream-split-parameter-encoder` | Splits compatible parameter encoding work into a separate module. |
| `iree-stream-encode-host-tensors` | Lowers host-side tensor encodings to async resource forms. |
| `iree-stream-encode-device-tensors` | Encodes executable binding tensors for device-side expectations. |
| `iree-stream-materialize-builtins` | Replaces unsupported operations with builtin dispatches. |
| `iree-stream-materialize-copy-on-write` | Expands implicit immutable-resource semantics into explicit clones or rematerialization. |
| `iree-stream-materialize-encodings` | Turns `stream.tensor.encode` operations into dispatches and executables. |
| `iree-stream-clone-to-consumers` | Clones eligible operations per consumer affinity. |
| `iree-stream-elide-async-copies` | Removes async clones, transfers, or slices that do no useful work. |
| `iree-stream-emplace-allocations` | Places results directly into existing resources when safe. |
| `iree-stream-refine-usage` | Assigns fixed resource lifetimes and inserts transfers when needed. |
| `iree-stream-schedule-execution` | Groups async operations into executable regions. |
| `iree-stream-schedule-concurrency` | Groups operations inside execution regions into concurrent streams. |
| `iree-stream-sync-initializers` | Converts initializer-produced timepoints into synchronous waits. |
| `iree-stream-propagate-timepoints` | Moves timepoints through calls, globals, and control flow to avoid unnecessary waits. |
| `iree-stream-elide-timepoints` | Removes waits covered by dependent timepoints. |
| `iree-stream-schedule-allocation` | Converts implicit async resource management into explicit command-style allocation and deallocation. |
| `iree-stream-automatic-reference-counting` | Inserts retains, releases, and deallocations for async resources. |
| `iree-stream-pack-constants` | Packs constant resources and materializes initialization operations. |
| `iree-stream-layout-slices` | Lays out packed resource slices with target-aware alignment and offsets. |
| `iree-stream-reuse-allocations` | Reuses compatible transient allocations when lifetime ordering permits. |
| `iree-stream-emplace-transients` | Places transient allocations into user-provided storage buffers. |
| `iree-stream-materialize-transient-size-queries` | Generates query functions for transient storage size requirements. |
| `iree-stream-annotate-constant-transient-size` | Adds reflection metadata for constant transient sizes. |
| `iree-stream-fold-uniform-operands` | Folds uniformly passed dispatch operands. |
| `iree-stream-fuse-dispatch-bindings` | Fuses dispatch bindings that share underlying storage. |
| `iree-stream-specialize-dispatches` | Specializes executables based on dispatch-site operand patterns. |
| `iree-stream-unify-encoding-for-globals` | Chooses one encoding for shared immutable global data when possible. |
| `iree-stream-specialize-encodings` | Duplicates and specializes executables for resolved encoding layouts. |
| `iree-stream-annotate-dispatch-arguments` | Annotates dispatch operands and bindings with value/alignment facts. |
| `iree-stream-annotate-dispatch-assumptions` | Inserts executable-local assumptions derived from dispatch sites. |
| `iree-stream-pack-dispatch-operands` | Packs dispatch operands into i32 push constants. |
| `iree-stream-annotate-affinities` | Adds affinity annotations for debugging. |
| `iree-stream-dump-statistics` | Dumps Stream dialect statistics. |
| `iree-stream-verify-input` | Verifies that input dialects are supported by Stream lowering. |
| `iree-stream-verify-affinities` | Checks that operations have affinities assigned directly or indirectly. |
| `iree-stream-verify-lowering-to-tensors` | Checks that inputs have reached `stream.tensor.*` form. |
| `iree-stream-verify-lowering-to-async-resources` | Checks that tensor ops/types have lowered to async resource ops. |
| `iree-stream-verify-lowering-to-async` | Checks that tensor ops are gone and resource lifetimes are assigned. |
| `iree-stream-verify-async-access-ranges` | Checks async resource ranges are in bounds where possible. |
| `iree-stream-verify-lowering-to-cmd` | Checks that async ops/types have lowered to command-phase ops. |

## Conversions

The entry conversion is `iree-stream-conversion`. It uses conversion patterns
from Flow-to-Stream, Util-to-Stream, Standard-to-Stream, and HAL-to-Stream
paths. Its job is not just to rename operations. It changes the representation
from implicit tensor dataflow to resource-aware Stream IR with symbolic storage
sizes.

The outbound conversions are usually owned by HAL module passes. The
`iree-hal-inline-conversion` pass uses Stream-to-HAL-Inline patterns, converting
Stream resource, file, tensor boundary, command, and timepoint operations into
HAL Inline or simpler surrounding IR. The `iree-hal-loader-conversion` pass
combines Stream-to-HAL-Inline patterns with Stream-to-HAL-Loader patterns,
especially for executable loading and dispatch through the loader module.

The normal queue-based path uses `iree-hal-conversion` to map resource operations to HAL buffers, command buffers, queues and fences. See [HAL Inline](iree-hal_inline.md) and [HAL Loader](iree-hal_loader.md) for the specialized alternatives.

## When is a join redundant?

[timepoints.mlir](../examples/ecosystem/timepoints.mlir)
uses IREE's timeline test operation so the dependencies are
visible without a device. It is a pass test, not a production
executable.

```mlir
util.func public @latest() -> !stream.timepoint {
  %a = stream.test.timeline_op with() : () -> () => !stream.timepoint
  %b = stream.test.timeline_op await(%a) => with() : () -> () => !stream.timepoint
  %done = stream.timepoint.join max(%a, %b) => !stream.timepoint
  util.return %done : !stream.timepoint
}
```

```bash
iree-opt examples/ecosystem/timepoints.mlir \
  --iree-stream-elide-timepoints --canonicalize
```

The join asks for **both** events. It disappears because B
already waits for A. Completion of B implies completion of A.
The optimizer can return B's timepoint directly without
removing either operation.

Now delete just `await(%a) =>` from the definition of `%b`.
The same command keeps the join. Even though B appears later
in the file, the two operations are independent and either
could finish first. This is the difference between textual
order and a proven dependency.

Apply that distinction to memory reuse. Imagine an allocation
used by two independent readers A and B. Reusing its bytes
after A completes can corrupt B's read. A join covering both
readers, or some other proof that both have completed, must
protect the next write. A copy that gives one reader its own
storage may therefore buy concurrency. Before removing a
copy, identify which earlier contents have to stay live and
which event proves their last use is over.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Stream/IR/StreamOps.td)
- [From dispatch tensors to resources](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Stream/Conversion/FlowToStream/test/dispatch_ops.mlir)
- [Replacing async operations with commands](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Stream/Transforms/test/schedule_allocation.mlir)
- [Tests for dependency coverage](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Stream/Transforms/test/elide_timepoints_coverage.mlir)
- [Storage reuse examples](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/Stream/Transforms/test/reuse_allocations.mlir)
