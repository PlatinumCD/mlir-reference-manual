# IREE `hal` Dialect

I can give you exactly 24 bytes and still give you the wrong
input for a `2x3` matrix of 32-bit floats. Those bytes could
describe a `3x2` matrix. They could contain six integers. Even
the right data may live in memory the chosen device cannot use
for a dispatch.

IREE's hardware abstraction layer (HAL) distinguishes those
problems. A **buffer** identifies storage. A **buffer view**
adds an interpretation. A **device** provides ways to allocate
buffers, create an executable, record commands and submit work.
The HAL dialect makes those runtime interactions visible in IR.
Read it when a model has the right math but fails at an entry
point, selects a surprising device or appears to wait in the
wrong place.

## Same size, different contract

Compile and run the [bias function](../examples/ecosystem/channel-bias.mlir).
This path needs the VMVX backend in the compiler and the
`local-task` driver in the runtime.

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx -o bias.vmfb
iree-run-module --module=bias.vmfb --device=local-task \
  --function=bias --input='2x3xf32=1 2 3 4 5 6' \
  --input='3xf32=10 20 30'
```

Expect `[11 22 33][14 25 36]`. Keep the compiled module and
the second input fixed. Run the last command twice more,
substituting the following first inputs, one at a time:

| First input | Bytes | What to look for |
|---|---:|---|
| `3x2xf32=1 2 3 4 5 6` | 24 | Dimension 0 should be 2 but is 3. |
| `2x3xi32=1 2 3 4 5 6` | 24 | Expected `f32`, received `i32`. |

In the checked build both fail with `INVALID_ARGUMENT` at
`hal.buffer_view.assert`. The kernel hasn't had an opportunity
to compute an incorrect answer. A reshape could fix some layout
mistakes, but a view with a different shape is not a matrix
transpose. Relabeling integer bits as floats is not a numeric
conversion either. Fix how the application supplies its inputs.

## Locate the checks in the compiler output

```bash
iree-compile examples/ecosystem/channel-bias.mlir \
  --iree-hal-target-backends=vmvx --compile-to=hal -o hal.mlir
```

Find `util.func public @bias` and follow its first argument.
A `hal.buffer_view.assert` checks shape, element type and
encoding. A `hal.buffer_view.buffer` obtains the underlying
buffer. Then `hal.buffer.assert` checks requirements including
the allocator, minimum length and supported usage. This second
check cannot substitute for the first one: both invalid inputs
had enough bytes.

The result goes in the opposite direction. After the work
completes, `hal.buffer_view.create` exposes a 24-byte range
as dense row-major `2x3xf32`. The application gets the metadata
it needs without having to inspect any device instructions.

## Recording is not execution

Search the **whole file** for `hal.command_buffer.dispatch`.
In this static example it appears outside the public function,
in code that prepares a reusable command buffer. The recorded
dispatch describes three binding slots. It specifies the byte
ranges and, in this VMVX build, a `1x1x1` workgroup grid.
There is no first input matrix available at record time.

Back in `@bias`, `hal.device.queue.execute.indirect` supplies
the actual buffers for those slots. Match slot 0 with the
24-byte matrix, slot 1 with the 12-byte bias and slot 2 with
the 24-byte output. A different call can supply different data
without recording the static commands again. The compiler reused
**instructions**, not the numerical result of a previous call.

That separation explains a common debugging surprise: searching
only the public function for a dispatch may find none, even
though every invocation submits work. Other targets or dynamic
shapes may lead to a different recording strategy.

## Operation reference

::: {.op-index dialect="hal"}
:::

### Handles and attributes

The main HAL object types are `!hal.allocator`, `!hal.buffer`, `!hal.buffer_view`, `!hal.collective.channel`, `!hal.command_buffer`, `!hal.device`, `!hal.event`, `!hal.executable`, `!hal.fence`, and `!hal.file`. Each is a compiler-visible handle to a runtime concept.

`!hal.buffer` refers to a byte range with specified memory and usage properties. `!hal.buffer_view` wraps a buffer with shape, element type, and encoding metadata so values can cross ABI boundaries. `!hal.command_buffer` records commands for later queue submission. `!hal.fence` represents a set of semaphore timepoints. `!hal.executable` is a loaded device executable, and `!hal.device` is the logical device that owns queues and allocators.

Most HAL attributes express runtime enums and bitfields. Memory and access behavior uses `MemoryTypeBitfield`, `BufferUsageBitfield`, `MemoryAccessBitfield`, `AccessScopeBitfield`, and `MemoryModel`. Queue commands use flags such as `CommandBufferModeBitfield`, `CommandCategoryBitfield`, `ExecutionStageBitfield`, `ExecutionBarrierFlagBitfield`, `DispatchFlags`, `ExecuteFlagBitfield`, `CopyFlagBitfield`, `FillFlagBitfield`, `ReadFlagBitfield`, `WriteFlagBitfield`, `UpdateFlagBitfield`, and `WaitFlagBitfield`. Executables use `PipelineLayout`, `PipelineBinding`, `ExecutableTarget`, and executable object attributes. Device selection uses `DeviceAlias`, `DeviceTarget`, `DeviceSelect`, `DeviceAffinity`, `DevicePromise`, `DeviceOptimal`, `DeviceTopology`, and `DeviceLink`.

These attributes are not decoration. They are how HAL preserves the runtime contract in IR: where memory lives, how it can be used, what synchronization is required, which backend owns an executable variant, and which device topology the module expects.

## Tensor Bridge and Pseudo Ops

`hal.tensor.import`, `hal.tensor.export`, `hal.tensor.alias`, `hal.tensor.transients`, and `hal.tensor.barrier` are bridge operations between tensor-level IR and HAL buffer views. `hal.tensor.import` turns a HAL buffer view into a tensor value. `hal.tensor.export` packages a tensor into a buffer view. `hal.tensor.alias` hints that tensor storage should alias a given buffer view. `hal.tensor.transients` marks tensors that should use transient storage from a provided buffer. `hal.tensor.barrier` signals a fence when tensors are available.

These ops are important because IREE has to cross between value-like tensor semantics and explicit runtime resources. A tensor is a compiler value; a buffer view is a runtime handle with shape and type metadata.

`hal.dispatch.extern` represents a dispatch of workgroups across a 3D grid for external code. It is a pseudo-style boundary operation used when dispatch behavior is not represented as a normal HAL executable variant in the current IR.

## Allocators, Buffers, and Buffer Views

Allocator operations are the first runtime resource layer. `hal.allocator.select` chooses a device or queue for allocation from a set. `hal.allocator.allocate` creates an empty buffer. `hal.allocator.import` imports a host buffer when the allocator supports it. `hal.allocator.resolve_memory_properties` turns resource lifetime and affinity information into concrete memory type and buffer usage properties.

Buffer operations work on `!hal.buffer`. `hal.buffer.assert` checks compatibility. `hal.buffer.length` returns byte length. `hal.buffer.subspan` creates an aliasing slice. `hal.buffer.load` and `hal.buffer.store` read and write scalar elements. The allocation ownership operations, `hal.buffer.allocation.preserve`, `hal.buffer.allocation.discard`, and `hal.buffer.allocation.is_terminal`, help passes reason about who owns the underlying allocation and whether it can be safely moved or released.

`hal.buffer_usage` and `hal.memory_type` materialize integer runtime bitmasks from symbolic buffer usage and memory type attributes. These are small operations, but they are essential because runtime calls often require integer flags.

Buffer view operations work on shaped buffer references. `hal.buffer_view.create` builds a view from a buffer, shape, element type, and encoding. `hal.buffer_view.buffer` extracts the underlying buffer. `hal.buffer_view.rank`, `hal.buffer_view.dim`, `hal.buffer_view.element_type`, and `hal.buffer_view.encoding_type` query metadata. `hal.buffer_view.assert` validates a view, and `hal.buffer_view.trace` emits trace information about values.

`hal.element_type` and `hal.encoding_type` are helper ops that translate MLIR element or encoding information into the integer forms used by the runtime ABI.

## Channels and Collectives

HAL channels model collective communication groups. `hal.channel.create` creates a collective channel. `hal.channel.split` derives a sub-channel. `hal.channel.rank_and_count` returns the local rank and the participant count.

Collective work can be recorded into command buffers with `hal.command_buffer.collective`. The associated attributes describe the collective kind, reduction operation, element type, and communication metadata. This matters for distributed or multi-device execution where "run this dispatch" is not enough; participants must agree on group identity and communication semantics.

## Command Buffers and Queue Commands

Command buffer operations describe recorded device work. `hal.command_buffer.create` allocates a command buffer, `hal.command_buffer.finalize` ends recording, and `hal.command_buffer.device` queries its device. Debug grouping uses `hal.command_buffer.begin_debug_group` and `hal.command_buffer.end_debug_group`.

Transfer and synchronization commands include `hal.command_buffer.execution_barrier`, `hal.command_buffer.fill_buffer`, `hal.command_buffer.update_buffer`, and `hal.command_buffer.copy_buffer`. Dispatch commands include `hal.command_buffer.dispatch` and `hal.command_buffer.dispatch.indirect`. These operations record work into a command buffer; they do not necessarily execute it immediately.

Queue operations submit or perform work on a device queue. `hal.device.queue.alloca` and `hal.device.queue.dealloca` manage queue-ordered transient buffers. `hal.device.queue.fill`, `hal.device.queue.update`, `hal.device.queue.copy`, `hal.device.queue.read`, and `hal.device.queue.write` enqueue transfer work. `hal.device.queue.barrier` enqueues a queue barrier. `hal.device.queue.execute` submits command buffers, while `hal.device.queue.execute.indirect` submits indirectly specified command buffers. `hal.device.queue.flush` flushes locally pending queue submissions.

This distinction is central: command buffer ops describe recorded command streams; queue ops submit or enqueue work with wait and signal fences.

## Devices and Device Selection

`hal.devices.count` and `hal.devices.get` query available devices. `hal.device.resolve` resolves device handles from affinity. `hal.device.allocator` gets a device allocator. `hal.device.query` reads runtime configuration from a device, often with a default path when a query is not available.

`hal.device.memoize` wraps regions that memoize resources for a particular device and queue affinity. This is a compiler-visible way to say that resource creation should be cached instead of repeated every time control reaches the same code.

The device-target passes make this group work. `iree-hal-assign-target-devices`, `iree-hal-assign-legacy-target-devices`, `iree-hal-materialize-target-devices`, `iree-hal-resolve-device-promises`, `iree-hal-resolve-device-aliases`, and `iree-hal-verify-devices` turn target specifications and aliases into concrete device globals and verify that compiler target plugins can handle them.

## Executables

HAL executable operations describe device code and the path from source to runtime binary. `hal.executable` is a target-specific executable module container, terminated by `hal.executable_end`. `hal.executable.variant` is a backend-specific variant of that executable, terminated by `hal.executable.variant_end`. `hal.executable.source` and `hal.executable.source_end` preserve source contents. `hal.executable.export` declares an entry point. `hal.executable.condition` holds host code that decides whether an executable is enabled. `hal.executable.calculate_workgroups` computes dispatch workgroup counts.

Constants and binary forms use `hal.executable.constant.block`, `hal.executable.constant.load`, and `hal.executable.binary`. Runtime lookup and creation use `hal.executable.create`, `hal.executable.lookup`, `hal.executable.lookup.function`, and `hal.executable.export.ordinal`.

The executable pass sequence is large because this is where IREE target backends do real work. `iree-hal-materialize-interfaces` defines executable variants for stream executables. `iree-hal-configure-executables` and `iree-hal-configure-target-executable-variants` configure variants for target backends. `iree-hal-translate-all-executables` and `iree-hal-translate-target-executable-variants` translate variants. `iree-hal-link-all-executables` and `iree-hal-link-target-executables` combine executables. `iree-hal-resolve-export-ordinals` assigns numeric export ordinals. `iree-hal-serialize-all-executables` and `iree-hal-serialize-target-executables` turn variants into binary blobs. `iree-hal-prune-executables`, `iree-hal-strip-executable-contents`, `iree-hal-substitute-executables`, and `iree-hal-hoist-executable-objects` clean, replace, or reorganize executable contents.

For beginners, the implication is that `hal.executable` is not just a function. It is a compilation product with sources, variants, target metadata, entry points, workgroup count logic, constants, and serialized binary data.

## Interface and Instrumentation Ops

`hal.interface.binding.subspan` returns a subspan of interface binding data, usually a buffer slice passed to a dispatch. `hal.interface.constant.load` loads constants from the interface constant block. `hal.interface.workgroup.id`, `hal.interface.workgroup.count`, and `hal.interface.workgroup.size` query the current dispatch's workgroup coordinates, grid size, and workgroup size.

Instrumentation ops model debug and profiling events. `hal.instrument.workgroup` emits a dispatch workgroup event. `hal.instrument.print` emits formatted text. `hal.instrument.value` records a scalar. `hal.instrument.memory.load` and `hal.instrument.memory.store` record memory events. `iree-hal-materialize-dispatch-instrumentation` materializes related host and device resources.

### Which side wrote the bytes?

`hal.command_buffer.flush_buffer` makes earlier writes to a
range available to external consumers. The reverse direction
uses `hal.command_buffer.invalidate_buffer`: external writes
become visible to subsequent consumers. A device producing
data for an external reader and a device consuming data from
an external writer have opposite visibility requirements.
Neither command identifies *when* another queue has finished;
follow the synchronization objects for that part.

## Fences and Synchronization

Fence operations model asynchronous completion. `hal.fence.create` creates an unsignaled fence. `hal.fence.join` creates a fence from timepoints. `hal.fence.query` checks state. `hal.fence.signal` signals success, `hal.fence.fail` signals failure, and `hal.fence.await` waits asynchronously with a timeout or wait flag behavior.

Fences connect queue submissions, tensor barriers, and host-visible completion. In a HAL program, correctness is not only "the computation is right"; it is also "the right work waits for the right earlier work and signals the right later work."

## Transformations and conversions

The main conversion pass is `iree-hal-conversion`. Its implementation builds a `HALTypeConverter` and populates conversion patterns from `populateHALToHALPatterns`, `populateUtilToHALPatterns`, `populateStandardToHALPatterns`, and `populateStreamToHALPatterns`. Registered dialect conversion interfaces can also contribute tensor-to-buffer mappings.

After HAL exists, it is eventually lowered toward IREE's VM and runtime modules. The HAL-to-VM population function is `populateHALToVMPatterns`, which delegates to `populateHALAllocatorToVMPatterns`, `populateHALBufferToVMPatterns`, `populateHALBufferViewToVMPatterns`, `populateHALChannelToVMPatterns`, `populateHALCommandBufferToVMPatterns`, `populateHALDeviceToVMPatterns`, `populateHALDevicesToVMPatterns`, `populateHALExecutableToVMPatterns`, `populateHALExperimentalToVMPatterns`, and `populateHALFenceToVMPatterns`.

The named HAL transform passes include:

<details>
<summary>37 names in this group</summary>

```text
iree-hal-annotate-target-devices
iree-hal-assign-legacy-target-devices
iree-hal-assign-target-devices
iree-hal-capture-executable-sources
iree-hal-configure-executables
iree-hal-configure-target-executable-variants
iree-hal-conversion
iree-hal-dump-executable-benchmarks
iree-hal-dump-executable-sources
iree-hal-elide-redundant-commands
iree-hal-hoist-executable-objects
iree-hal-initialize-devices
iree-hal-inline-memoize-regions
iree-hal-link-all-executables
iree-hal-link-target-executables
iree-hal-materialize-dispatch-instrumentation
iree-hal-materialize-interfaces
iree-hal-materialize-resource-caches
iree-hal-materialize-target-devices
iree-hal-memoize-device-queries
iree-hal-memoize-device-selection
iree-hal-outline-memoize-regions
iree-hal-preprocess-executables-with-pipeline
iree-hal-preprocess-executables-with-tool
iree-hal-prune-executables
iree-hal-repeat-dispatches
iree-hal-resolve-device-aliases
iree-hal-resolve-device-promises
iree-hal-resolve-export-ordinals
iree-hal-resolve-topology-queries
iree-hal-serialize-all-executables
iree-hal-serialize-target-executables
iree-hal-strip-executable-contents
iree-hal-substitute-executables
iree-hal-translate-all-executables
iree-hal-translate-target-executable-variants
iree-hal-verify-devices
```

</details>

Several of these are best read as stages. Device passes choose and verify targets. Executable passes configure, translate, link, and serialize backend code. Memoization and resource cache passes avoid rebuilding device resources. Cleanup and debugging passes elide redundant commands, repeat dispatches for testing, dump sources or benchmarks, capture sources into IR, and strip contents when the full executable payload is too large.

## Which fence protects the answer?

The [Stream chapter](iree-stream.md) distinguished the end of
allocation from the end of computation. In `hal.mlir`, match
the `signal` and `wait` operands rather than relying on the
order of lines:

```text
queue allocation     -> signals A
queue submission     -> waits for A, signals B
synchronous caller   -> waits for B, checks status, creates view
```

The result buffer can exist before A is signaled. A can be
signaled before the kernel starts. Only B covers the submitted
work in this chain. In the dump, `hal.fence.await` returns a
status and `util.status.check_ok` handles failure. An operation
returning from a wait isn't itself proof that the wait succeeded.

To localize a problem, name the first missing guarantee. Wrong
shape or element type? Inspect the view assertion. Incompatible
memory? Check the buffer assertion and allocator. Correct inputs
but stale results? Trace the binding ranges and completion fence.
A missing runtime entry called `hal.buffer_view.assert` after
lowering is yet another issue: at the [VM stage](iree-vm.md)
that name is an **import** the runtime has to provide.

## Sources and tests

- [Dialect definitions](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/HAL/IR/HALOps.td)
- [From resources to buffers](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/HAL/Conversion/StreamToHAL/test/resource_ops.mlir)
- [From timepoints to fences](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/HAL/Conversion/StreamToHAL/test/timepoint_ops.mlir)
- [Outlining reusable device work](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/compiler/src/iree/compiler/Dialect/HAL/Transforms/OutlineMemoizeRegions.cpp)
- [Runtime shape and element-type diagnostics](https://github.com/iree-org/iree/blob/48232067cb37163aca47eb285d7e26e92e24de44/runtime/src/iree/modules/hal/utils/buffer_diagnostics.c#L185)
