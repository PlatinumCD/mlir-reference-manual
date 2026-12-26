# `acc` Dialect

A loop adds one to each of eight measurements. It contains one load
and one store per element. After compiling for an accelerator, the
program moves the entire array to the device and back. Where did
those transfers come from if the source never mentioned a copy?

OpenACC lets a programmer describe a computation and its data
environment using directives. The `acc` dialect preserves those
choices long enough for a compiler to make implicit data rules
explicit, analyze the loop, and prepare host and device code. A
compiler that jumped directly to a [GPU launch](gpu.md) would
already have needed to decide which copy of each array the kernel
should use.

## Read the loop before looking for transfers

In [offload.mlir](../examples/offload.mlir), assume the caller
supplies a host array. The loop has no enclosing data region
establishing a device copy in advance.

```mlir
func.func @offset(%samples: memref<8xf32>) {
  %lo = arith.constant 0 : index
  %hi = arith.constant 8 : index
  %step = arith.constant 1 : index
  acc.parallel {
    acc.loop gang vector control(%i : index) =
        (%lo : index) to (%hi : index) step (%step : index) {
      %x = memref.load %samples[%i] : memref<8xf32>
      %one = arith.constant 1.0 : f32
      %next = arith.addf %x, %one : f32
      memref.store %next, %samples[%i] : memref<8xf32>
      acc.yield
    } independent
    acc.yield
  }
  return
}
```

The loop covers positions 0 through 7. At position 3, if the
old measurement was 6.5 the new one is 7.5. The loop reads and
writes only its own element. That is why the independence claim
is reasonable. Changing the load to read an element concurrently
written by another iteration would require new reasoning.

`gang` and `vector` describe levels of parallel work. They do
not tell us whether a device allocation already exists, which
values it initially contains, or when the host will see the result.
Those are data-environment questions.

## Expose the hidden data policy

```bash
mlir-opt examples/offload.mlir --acc-implicit-data
```

Follow the buffer, not the arithmetic. The transformation introduces
an `acc.copyin` before the parallel region and an `acc.copyout` after
it. The parallel operation now carries an explicit data operand.
Inside the loop, the load and store refer to the accelerator-side
value produced by the entry operation. The original host argument
is still the destination of the exit operation.

This explains both directions. The initial value matters because the
loop increments rather than overwrites. The result matters on the
host because we intend to observe the updated array there. Removing
the entry transfer could lose the 6.5. Removing the exit transfer
could leave the host observing 6.5 even after the device computed
7.5. Actual movement depends on the runtime data environment and
whether a suitable mapping already exists.

## Lower the computation separately

```bash
mlir-opt examples/offload.mlir \
  --pass-pipeline='builtin.module(acc-implicit-data,func.func(acc-compute-lowering))'
```

The two passes run at different levels. `acc-implicit-data`
operates on the module. `acc-compute-lowering` operates on a
function-like operation. Running both directly on the module
can produce an "unable to schedule pass" error on this revision.

Look for `acc.kernel_environment` around `acc.compute_region`.
The region has an explicit input bound to the mapped buffer. In
this example the loop becomes `scf.parallel` with
`acc.par_dims` naming block and thread dimensions. The copy
operations remain outside the compute environment. We have changed
how work is expressed without losing the source's data intent.

This is a good point to inspect a performance problem. For eight
`f32` values, a separate-memory system that copies everything in
both directions would transfer 32 bytes each way for eight
additions, plus launch overhead. Repeating the whole region a
hundred times could make movement dominate the computation.

## Keep the right version resident

Suppose a second device loop consumes the updated measurements
before the host needs them. An enclosing data region can let both
computations share a device mapping and postpone the transfer back.
That is correct only if every host read and write in between is
accounted for. A host update may require a transfer to the device;
a host observation may require a transfer in the other direction.

Use a presence requirement when a surrounding contract guarantees
the mapping exists. Do not replace a required copy with `present`
merely to hide a transfer in the IR. For asynchronous regions also
identify the wait that makes the result available before the host
reads it or destroys the mapping.

## Core concepts

### High-Level Constructs

Start by looking for the directive that owns the computation.
`acc.parallel` carries parallelism specified by the programmer.
`acc.kernels` gives the compiler more freedom to find parallel
work, while `acc.serial` describes serial execution on the device.
An `acc.loop` inside a construct carries a more local decision
about a particular loop.

Then find the lifetime of the mapping. An `acc.data` region can
enclose two compute regions, so leaving the first need not copy
the array back. `acc.enter_data` and `acc.exit_data` can separate
those lifetime boundaries across functions. A host observation
between them may require an `acc.update`. None of these names
alone tells you whether a transfer occurred on a particular run.

### Decomposed Data Clauses

OpenACC clauses often describe two phases: what happens when a region begins
and what happens when it ends. The `acc` dialect decomposes those phases into
separate operations.

For example, an OpenACC `copy(x)` clause is not a single `acc.copy` op.
Instead it is represented as:

- `acc.copyin` at region entry;
- `acc.copyout` at region exit;
- a `dataClause` attribute that remembers the original user spelling was
  `acc_copy`.

This makes dataflow explicit. The result of an entry operation is an accelerator
view of the value, and that result is threaded into compute or data constructs.

### Bounds

OpenACC data clauses can map array slices. `acc.bounds` records normalized
zero-based bounds information so the dialect does not need to understand every
source language's array model.

An array has ten elements. The host selects four consecutive
elements starting at offset 2. Which number is the length and
which is the last selected position? Read the four queries before
looking at the answer.

```mlir
func.func @slice() -> (index, index, index, index) {
  %two = arith.constant 2 : index
  %four = arith.constant 4 : index
  %bounds = acc.bounds lowerbound(%two : index) extent(%four : index)
  %lo = acc.get_lowerbound %bounds : (!acc.data_bounds_ty) -> index
  %hi = acc.get_upperbound %bounds : (!acc.data_bounds_ty) -> index
  %len = acc.get_extent %bounds : (!acc.data_bounds_ty) -> index
  %step = acc.get_stride %bounds : (!acc.data_bounds_ty) -> index
  return %lo, %hi, %len, %step : index, index, index, index
}
```

The selected offsets are 2, 3, 4 and 5. The lower bound is 2,
the inclusive upper bound is 5 and the extent is 4. The missing
stride defaults to 1. Passing the extent as an inclusive upper
bound instead would omit the last element. `!acc.data_bounds_ty`
keeps these related quantities together. A consumer can query
the descriptor without knowing which fields the frontend supplied.

On this build `--canonicalize` leaves all four queries in the IR.
Their meaning follows from the
[accessor definitions](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCOps.td#L643),
not from a guarantee that the optimizer evaluates them here.

### Structured and Unstructured Data

Structured data operations are tied to a lexical region, such as `acc.data` or
data clauses on `acc.parallel`. Unstructured data operations are standalone
directives such as `acc.enter_data` and `acc.exit_data`.

Many data operations carry a `structured` flag because OpenACC distinguishes
structured and dynamic reference counters. That distinction affects runtime
mapping behavior.

### Device Types

Several clauses can be specialized for particular OpenACC device types. The
main device-type values are:

- `none`
- `star`
- `default`
- `host`
- `multicore`
- `nvidia`
- `radeon`

Device-type-aware operands appear on operations such as `acc.parallel`,
`acc.kernels`, `acc.serial`, `acc.loop`, and data operations with `async` or
`wait` behavior.

### Parallel Levels

OpenACC uses a hierarchy of parallelism:

- gang;
- worker;
- vector;
- sequential.

The dialect represents high-level clauses on `acc.loop` and later codegen
parallel dimensions with attributes such as:

```mlir
#acc.par_dim<thread_x>
#acc<par_dims[block_x, thread_x]>
```

In the `offload.mlir` example, look just after the closing brace
of `scf.parallel` for
`acc.par_dims = #acc<par_dims[block_x, thread_x]>`. The left side
is the key on the loop. The right side is a single attribute
containing two dimensions. The list does not specify a block or
thread **count**. The same two names could describe a much larger
iteration space. In contrast, `acc.par_width` takes the singular
`#acc.par_dim<thread_x>` when it describes a width for just one
dimension. Notice the different placement of the angle brackets.

### Recipes

Suppose four workers each increment a private copy of a counter.
A private scratch counter needs storage for each worker. A
firstprivate counter also needs its initial value copied from the
enclosing scope. A reduction needs a rule for combining the workers'
partial answers. Four partial counts of 3, 0, 2 and 1 should give
6, not the last worker's 1.

The corresponding definitions are `acc.private.recipe`,
`acc.firstprivate.recipe` and `acc.reduction.recipe`. A recipe
stores regions describing the work, which may involve constructors
or cleanup for a source-language object. Recipe materialization
clones those regions where the private copies are needed. Look for
a combiner when a result must survive the parallel region; separate
storage alone cannot produce that result.

### Compute Lowering

Read the lowered example from the outside in. Which mappings
surround the computation? Look at `acc.kernel_environment`.
Which values enter the device body? Follow the input bindings of
`acc.compute_region`. Which parallel dimension has a launch width?
Look for `acc.par_width` and its dimension attribute. The width
can still be unknown.

These operations retain OpenACC information even though the
source construct has disappeared. Seeing `acc.compute_region`
does not mean a target kernel has been emitted.

## Operations

::: {.op-index dialect="acc"}
:::

The `acc` dialect defines 71 operations.

### Compute and Control Constructs

| Operation | Purpose |
|---|---|
| `acc.parallel` | Structured OpenACC parallel construct. Runs one region with programmer-directed parallelism. |
| `acc.kernels` | Structured OpenACC kernels construct. Lets the compiler identify and generate kernels from a region. |
| `acc.serial` | Structured OpenACC serial construct. Represents accelerator execution with serial semantics. |
| `acc.loop` | OpenACC loop construct. Carries loop bounds and clauses such as gang, worker, vector, seq, auto, independent, collapse, tile, cache, private, firstprivate, and reduction. |
| `acc.data` | Structured data region. Threads decomposed data-clause operands into a region. |
| `acc.host_data` | Host-data region, commonly used for `use_device` behavior. |
| `acc.enter_data` | Standalone unstructured data-entry directive. |
| `acc.exit_data` | Standalone unstructured data-exit directive. |
| `acc.update` | Standalone update directive. Uses decomposed `update_device` or `update_host` data operands. |
| `acc.init` | Runtime initialization directive. |
| `acc.shutdown` | Runtime shutdown directive. |
| `acc.set` | Runtime set directive, for example default device configuration. |
| `acc.wait` | Wait directive for asynchronous activity queues. |
| `acc.routine` | Represents an OpenACC routine directive for functions callable from accelerator code. |
| `acc.declare` | Implicit declare region. |
| `acc.declare_enter` | Entry side of an implicit declare data region. |
| `acc.declare_exit` | Exit side of an implicit declare data region. |
| `acc.global_ctor` | Holds global construction operations associated with OpenACC declare behavior. |
| `acc.global_dtor` | Holds global destruction operations associated with OpenACC declare behavior. |

### Data Entry Operations

These operations usually produce an accelerator-side value. That result is then
used by an `acc.data`, `acc.parallel`, `acc.kernels`, `acc.serial`,
`acc.enter_data`, `acc.update`, or related operation.

| Operation | Purpose |
|---|---|
| `acc.copyin` | Entry side of `copyin` and the entry side of `copy`. Copies host data to the device if needed. |
| `acc.create` | Entry side of `create` and `copyout`. Creates device storage without necessarily copying host contents. |
| `acc.present` | Requires that data is already present on the device. |
| `acc.nocreate` | Uses data if present without creating a new mapping. |
| `acc.deviceptr` | Says the variable is already a device pointer. |
| `acc.getdeviceptr` | Gets the device address for a variable, often when an exit operation has no visible matching entry operation. |
| `acc.attach` | Attaches a pointer field by updating the device copy with the device address of its pointee. |
| `acc.use_device` | Models `host_data use_device`. |
| `acc.update_device` | Entry-style operation for updating device data from host data. |
| `acc.declare_device_resident` | Data action for `declare device_resident`. |
| `acc.declare_link` | Data action for `declare link`. |
| `acc.cache` | Cache directive associated with a loop. |
| `acc.private` | Data operation for private variables. Usually references a private recipe. |
| `acc.firstprivate` | Data operation for firstprivate variables. Usually references a firstprivate recipe. |
| `acc.firstprivate_map` | Helper produced during recipe materialization so the firstprivate initial value is available on the device. |
| `acc.reduction` | Data operation for reduction variables. Usually references a reduction recipe. |

### Data Exit Operations

These operations consume an accelerator-side value and describe the exit action.

| Operation | Purpose |
|---|---|
| `acc.copyout` | Exit side of `copyout`, `copy`, and related clauses. Copies data back to the host. |
| `acc.delete` | Exit side of `create` or delete-like behavior. Removes a device mapping. |
| `acc.detach` | Reverse of `attach`. |
| `acc.update_host` | Exit-style operation for updating host data from device data. Also represents `update self`. |

### Bounds Operations

| Operation | Purpose |
|---|---|
| `acc.bounds` | Records normalized lower bound, upper bound, extent, stride, and start index for a data clause. |
| `acc.get_lowerbound` | Extracts a lower bound from `!acc.data_bounds_ty`. Missing lower bound means zero. |
| `acc.get_upperbound` | Extracts or computes an upper bound from bounds information. |
| `acc.get_extent` | Extracts or computes an extent from bounds information. |
| `acc.get_stride` | Extracts a stride. Missing stride means one. |

### Atomic Operations

| Operation | Purpose |
|---|---|
| `acc.atomic.read` | OpenACC atomic read. |
| `acc.atomic.write` | OpenACC atomic write. |
| `acc.atomic.update` | OpenACC atomic update with a region that computes the new value. |
| `acc.atomic.capture` | OpenACC atomic capture, combining update and read/capture behavior. |

### Recipe Operations

| Operation | Purpose |
|---|---|
| `acc.private.recipe` | Symbol operation defining how to initialize and optionally destroy a private value. |
| `acc.firstprivate.recipe` | Symbol operation defining how to initialize, copy, and optionally destroy a firstprivate value. |
| `acc.reduction.recipe` | Symbol operation defining reduction initialization, combination, and optional destruction. |
| `acc.yield` | Yields values from OpenACC regions and terminates many `acc` regions. |
| `acc.terminator` | Terminates OpenACC regions that do not yield values. |

### Code-Generation Helper Operations

These are lower-level than the frontend-like constructs.

| Operation | Purpose |
|---|---|
| `acc.alloc`, `acc.free` | Allocate device storage and end its lifetime. Allocating it does not initialize it from the host. |
| `acc.map_info` | Record mapping information for offload lowering. |
| `acc.on_device` | Query the execution environment via the runtime. |
| `acc.gpu_shared_memory` | Request storage shared by the workgroup inside a compute region. |
| `acc.reduction_accumulate_array` | Accumulate array elements using the specified bounds and parallel dimension. |
| `acc.reduction_destroy` | Finish the lifetime of a private reduction variable. |
| `acc.kernel_environment` | Captures the data environment around a lowered compute region. |
| `acc.compute_region` | Isolated region prepared for device execution. Carries launch arguments and captured inputs. |
| `acc.par_width` | Represents the launch width for a GPU parallel dimension such as `thread_x` or `block_x`. |
| `acc.predicate_region` | Groups operations at intermediate loop-nest points where predication or synchronization may be needed. |
| `acc.privatize` | Creates a private handle for codegen. |
| `acc.private_local` | Materializes local storage for an `!acc.private_type` handle in the current parallel context. |
| `acc.unwrap_private` | Gets the underlying value from a private handle. |
| `acc.reduction_init` | Codegen operation for initializing a reduction value. |
| `acc.reduction_combine_region` | Codegen operation holding the inlined combiner region. |
| `acc.reduction_combine` | Combines a private reduction value into a shared reduction value. |
| `acc.reduction_accumulate` | Accumulates a partial value into a private reduction value. |

## Attributes and Types

### Types

| Type | Meaning |
|---|---|
| `!acc.data_bounds_ty` | Opaque bounds value produced by `acc.bounds`. |
| `!acc.declare_token` | Token returned by `acc.declare_enter` and consumed by `acc.declare_exit`. |
| `!acc.private_type<T>` | Codegen handle for privatized storage whose underlying type is `T`. |

`acc.compute_region` can also use `!gpu.async.token` as an optional stream
operand. That type comes from the `gpu` dialect, not from `acc`.

### Important Attributes and Enums

| Attribute or enum | Important values |
|---|---|
| `DeviceType` | `none`, `star`, `default`, `host`, `multicore`, `nvidia`, `radeon`. |
| `DataClause` | `acc_copyin`, `acc_copyin_readonly`, `acc_copy`, `acc_copyout`, `acc_copyout_zero`, `acc_present`, `acc_create`, `acc_create_zero`, `acc_delete`, `acc_attach`, `acc_detach`, `acc_no_create`, `acc_private`, `acc_firstprivate`, `acc_deviceptr`, `acc_getdeviceptr`, `acc_update_host`, `acc_update_self`, `acc_update_device`, `acc_use_device`, `acc_reduction`, `acc_declare_device_resident`, `acc_declare_link`, `acc_cache`, `acc_cache_readonly`. |
| `DataClauseModifier` | `none`, `zero`, `readonly`, `alwaysin`, `alwaysout`, `always`, `capture`. |
| `ReductionOperator` | `none`, `add`, `mul`, `max`, `min`, `iand`, `ior`, `xor`, `eqv`, `neqv`, `land`, `lor`, `maximum`, `minimum`, `maxnum`, `minnum`. |
| `VariableTypeCategory` | `uncategorized`, `scalar`, `array`, `composite`, `nonscalar`, `aggregate`. |
| `LoopParMode` | `seq`, `auto`, `independent`. |
| `ParLevel` | `seq`, `gang_dim1`, `gang_dim2`, `gang_dim3`, `worker`, `vector`. |
| `GangArgType` | `Num`, `Dim`, `Static`. |
| `CombinedConstructsType` | `kernels_loop`, `parallel_loop`, `serial_loop`. |
| `Construct` | IDs for OpenACC constructs such as parallel, kernels, loop, data, enter data, exit data, host data, atomic, declare, init, shutdown, set, update, routine, wait, runtime API, and serial. |
| `#acc.par_dim<...>` | One GPU parallel dimension used during codegen. |
| `#acc<par_dims[...]>` | Ordered list of GPU parallel dimensions. |
| `#acc.var_name<...>` | Carries a source variable name for diagnostics and analysis. |
| `#acc.declare<...>` and `#acc.declare_action<...>` | Carry declare metadata on globals and declare actions. |

## Transformations

### Data and Semantic Completion

| Pass | Purpose |
|---|---|
| `acc-implicit-data` | Generates implicit data operations for variables used in OpenACC compute constructs. |
| `acc-implicit-declare` | Adds implicit `acc.declare` metadata for globals referenced in compute or routine regions. |
| `acc-implicit-routine` | Creates implicit `acc.routine` operations for functions called from accelerator regions. |
| `openacc-legalize-data-values` | Rewrites uses in compute regions to use the accelerator values produced by data-clause operations. |
| `offload-target-verifier` | Verifies that values and symbols used in offload regions are legal for the chosen execution model. |

OpenACC allows data attributes to be inferred from the construct
and the values used inside it. In MLIR, those implicit choices become
explicit `acc.copyin`, `acc.firstprivate`, `acc.present`, or related operations.

### Region and Loop Rewriting

| Pass | Purpose |
|---|---|
| `acc-legalize-serial` | Rewrites `acc.serial` as `acc.parallel` with one gang, one worker, and vector length one. |
| `acc-loop-tiling` | Applies OpenACC `tile` clauses by creating tiled loop nests. |
| `acc-if-clause-lowering` | Splits compute constructs with `if` clauses into device and host paths using `scf.if`. |
| `offload-livein-value-canonicalization` | Sinks or rematerializes live-in values for regions that will be outlined. |
| `acc-emit-remarks-loop` | Emits optimization remarks explaining loop parallelism mapping. |

### Recipe and Privatization Lowering

| Pass | Purpose |
|---|---|
| `acc-recipe-materialization` | Clones private, firstprivate, and reduction recipe regions into the construct that uses them. |

This pass turns symbolic recipe references into actual IR. It may introduce
operations such as `acc.firstprivate_map`, `acc.reduction_init`, and
`acc.reduction_combine_region`.

### Compute and Device Specialization

| Pass | Purpose |
|---|---|
| `acc-compute-lowering` | Replaces `acc.parallel`, `acc.kernels`, and `acc.serial` with `acc.kernel_environment` plus `acc.compute_region`; lowers `acc.loop` to SCF loops with parallel-dimension attributes. |
| `acc-specialize-for-device` | Strips or inlines host-side OpenACC constructs when compiling code that is already specialized for device execution. |
| `acc-specialize-for-host` | Converts OpenACC operations to host-compatible forms, including atomic and loop lowering. |
| `acc-routine-lowering` | Creates specialized device versions of functions marked by `acc.routine`. |
| `acc-routine-to-gpu-func` | Moves routine functions into a GPU module as `gpu.func` operations. |
| `acc-bind-routine` | Rewrites calls in offload regions to use `bind(name)` targets from `acc.routine`. |
| `acc-declare-gpu-module-insertion` | Copies globals marked with `acc.declare` into the GPU module. |

`acc-compute-lowering` is the main structural lowering pass for compute
constructs. It is where high-level OpenACC compute regions become the
intermediate `acc.compute_region` representation.

## Conversions and lowering

### `convert-openacc-to-scf`

`convert-openacc-to-scf` is a conversion pass for conditional standalone data
operations.

It handles:

- `acc.enter_data` with an `if` condition;
- `acc.exit_data` with an `if` condition;
- `acc.update` with an `if` condition.

If the condition is dynamic, the operation is moved into an `scf.if` then
region and the `if` operand is removed from the cloned OpenACC operation. If
the condition is a constant true, the condition is removed. If it is a constant
false, the operation is erased.

### OpenACC Compute Lowering

`acc-compute-lowering` is not named as a conversion pass, but conceptually it is
the key OpenACC compute lowering step.

It rewrites:

- `acc.parallel`, `acc.kernels`, and `acc.serial` to `acc.kernel_environment`
  containing `acc.compute_region`;
- launch-related clauses to `acc.par_width`;
- `acc.loop` to `scf.parallel`, `scf.for`, or `scf.execute_region` depending
  on its context and parallelism mode;
- loop parallelism to `#acc<par_dims[...]>` attributes.

This is where the IR stops looking like source-level OpenACC and starts looking
like a compiler-managed offload region.

### Host and Device Specialization

OpenACC `if` clauses and separate host/device compilation require
specialization.

Important paths:

- `acc-if-clause-lowering` builds explicit device and host paths for compute
  constructs with `if`.
- `acc-specialize-for-host` lowers OpenACC constructs to host-compatible IR for
  fallback execution.
- `acc-specialize-for-device` removes host-only OpenACC structure from device
  code.

These passes are why the dialect has both high-level operations and helper
operations. The compiler needs a place to stand while it splits one source
construct into different execution paths.

### Routine and GPU Lowering

OpenACC routines are handled by a sequence of transforms:

1. `acc-implicit-routine` creates routine declarations when calls from offload
   regions require them.
2. `acc-routine-lowering` creates specialized device function bodies wrapped in
   `acc.compute_region`.
3. `acc-bind-routine` applies `bind(name)` call targets.
4. `acc-routine-to-gpu-func` moves device routine functions into a GPU module
   as `gpu.func`.

### LLVM IR Translation

The OpenACC LLVM IR translation interface lowers a focused subset of `acc`:

- `acc.data`;
- `acc.enter_data`;
- `acc.exit_data`;
- `acc.update`;
- `acc.yield` and `acc.terminator`;
- helper data operations such as `acc.create`, `acc.copyin`, `acc.copyout`,
  `acc.delete`, `acc.update_device`, and `acc.getdeviceptr` as no-op carriers
  consumed by their parent data operation.

The translation emits OpenACC runtime mapper calls through LLVM's OpenMP IR
builder support. Other OpenACC operations must be lowered, specialized, or
removed before final LLVM IR translation. If an unsupported `acc` operation
reaches this translation path, the interface reports an error.

### Common Pipeline Shape

A simplified OpenACC lowering path looks like this:

```text
frontend OpenACC constructs
  -> acc dialect high-level constructs and data-clause operations
  -> implicit data / implicit declare / implicit routine
  -> recipe materialization
  -> if-clause lowering and host/device specialization as needed
  -> acc-compute-lowering
  -> loop/offload canonicalization and verification
  -> routine-to-gpu and GPU lowering where applicable
  -> convert-openacc-to-scf for standalone data/update if clauses
  -> LLVM dialect and OpenACC LLVM IR translation for data/runtime operations
```

Real pipelines vary. The main principle is stable: preserve OpenACC meaning
early, make implicit clauses explicit, lower compute regions structurally, then
specialize for host/device and translate runtime data operations late.

## More examples

### A Simple Parallel Region with a Loop

```mlir
module {
  func.func @parallel_loop(%n : index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    acc.parallel {
      acc.loop gang vector control(%i : index) =
          (%c0 : index) to (%n : index) step (%c1 : index) {
        acc.yield
      } independent
      acc.yield
    }
    return
  }
}
```

This preserves the source idea: a parallel region contains a loop with gang and
vector parallelism. Later passes decide how that maps to SCF and GPU dimensions.

### A Structured Data Region

```mlir
module {
  func.func @data_region(%a : memref<f32>) {
    %copy = acc.copyin varPtr(%a : memref<f32>) -> memref<f32>
    acc.data dataOperands(%copy : memref<f32>) {
      acc.terminator
    }
    acc.delete accPtr(%copy : memref<f32>)
    return
  }
}
```

`acc.copyin` provides the accelerator-side value. `acc.data` uses that value in
its data operand list. `acc.delete` models the exit action.

### A Lowered Compute Region

```mlir
module {
  func.func @compute_region(%data : memref<1024xf32>, %width : index) {
    %w = acc.par_width %width par_dim(#acc.par_dim<thread_x>)
    acc.compute_region launch(%tid = %w)
        ins(%arg0 = %data) : (memref<1024xf32>) {
      acc.yield
    } <{origin = "acc.parallel"}>
    return
  }
}
```

This is no longer a source-like `acc.parallel`. It is an isolated offload region
with an explicit launch-width operand and explicit captured inputs.

### Standalone Data with an `if` Clause

```mlir
module {
  func.func @enter_data_if(%a : memref<f32>, %cond : i1) {
    %create = acc.create varPtr(%a : memref<f32>) -> memref<f32>
    acc.enter_data if(%cond) dataOperands(%create : memref<f32>)
    return
  }
}
```

`convert-openacc-to-scf` can lower this to an `scf.if` containing an
unconditional `acc.enter_data`.

## Test the data contract

Use an input that is neither zero nor uniform. For example,
`[0, 1, 2, 3, 4, 5, 6, 7]` should produce `[1, 2, 3, 4, 5, 6, 7, 8]`.
Running twice on the same array should produce values starting at
2. This catches an implementation that repeatedly uses a stale
initial copy. Change one host element between the two calls to
test the other direction of synchronization.

The [implicit-data tests](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/OpenACC/acc-implicit-data.mlir)
also show why an array and a scalar can receive different default
treatment in different compute constructs.

## Common mistakes

- `acc` is semantic IR, not just syntax. A simple source clause may become
  multiple operations.
- Data clauses are decomposed. There is no single `acc.copy` operation.
- The result of data-entry operations is important. It represents the value to
  use for accelerator-side access.
- `acc.bounds` values are normalized and source-language agnostic. Frontends
  must provide the needed bounds information when the type system cannot.
- `device_type` operands and attributes must stay consistent. Many operations
  have helper APIs because manually editing the operand lists is error-prone.
- Recipes are symbolic until materialized. Seeing `acc.private.recipe` does not
  mean privatization has already been inlined into the compute region.
- `acc.compute_region` is isolated from above. Values used inside must be passed
  as launch or input arguments, or rematerialized inside.
- Direct OpenACC LLVM IR translation supports only a subset of operations.
  High-level compute constructs must be lowered or removed first.
- Host fallback and device specialization can produce very different IR from
  the same source directive.

## Source references

- [`mlir/include/mlir/Dialect/OpenACC/OpenACCBase.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCBase.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCOps.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCCGOps.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCCGOps.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCOpsTypes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCOpsTypes.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCAttributes.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCCGAttributes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCCGAttributes.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCOpsInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCOpsInterfaces.td)
- [`mlir/include/mlir/Dialect/OpenACC/OpenACCTypeInterfaces.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/OpenACCTypeInterfaces.td)
- [`mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/IR/OpenACC.cpp)
- [`mlir/lib/Dialect/OpenACC/IR/OpenACCCG.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/IR/OpenACCCG.cpp)

Transform source files:

- [`mlir/include/mlir/Dialect/OpenACC/Transforms/Passes.td`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Dialect/OpenACC/Transforms/Passes.td)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCImplicitData.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCImplicitData.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCImplicitDeclare.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCImplicitDeclare.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCImplicitRoutine.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCImplicitRoutine.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCRecipeMaterialization.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCRecipeMaterialization.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCComputeLowering.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCComputeLowering.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCLegalizeSerial.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCLegalizeSerial.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCLoopTiling.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCLoopTiling.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCIfClauseLowering.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCIfClauseLowering.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCSpecializeForDevice.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCSpecializeForDevice.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCSpecializeForHost.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCSpecializeForHost.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCRoutineLowering.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCRoutineLowering.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCRoutineToGPUFunc.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCRoutineToGPUFunc.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCBindRoutine.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCBindRoutine.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCDeclareGPUModuleInsertion.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCDeclareGPUModuleInsertion.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/ACCEmitRemarksLoop.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/ACCEmitRemarksLoop.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/OffloadLiveInValueCanonicalization.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/OffloadLiveInValueCanonicalization.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/OffloadTargetVerifier.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/OffloadTargetVerifier.cpp)
- [`mlir/lib/Dialect/OpenACC/Transforms/LegalizeDataValues.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Dialect/OpenACC/Transforms/LegalizeDataValues.cpp)

Conversion and translation source files:

- [`mlir/include/mlir/Conversion/OpenACCToSCF/ConvertOpenACCToSCF.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Conversion/OpenACCToSCF/ConvertOpenACCToSCF.h)
- [`mlir/lib/Conversion/OpenACCToSCF/OpenACCToSCF.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Conversion/OpenACCToSCF/OpenACCToSCF.cpp)
- [`mlir/include/mlir/Target/LLVMIR/Dialect/OpenACC/OpenACCToLLVMIRTranslation.h`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/include/mlir/Target/LLVMIR/Dialect/OpenACC/OpenACCToLLVMIRTranslation.h)
- [`mlir/lib/Target/LLVMIR/Dialect/OpenACC/OpenACCToLLVMIRTranslation.cpp`](https://github.com/llvm/llvm-project/blob/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/lib/Target/LLVMIR/Dialect/OpenACC/OpenACCToLLVMIRTranslation.cpp)

Tests:

- [`mlir/test/Dialect/OpenACC`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Dialect/OpenACC)
- [`mlir/test/Conversion/OpenACCToSCF`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/Conversion/OpenACCToSCF)
- [`mlir/test/lib/Dialect/OpenACC`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/test/lib/Dialect/OpenACC)
- [`mlir/unittests/Dialect/OpenACC`](https://github.com/llvm/llvm-project/tree/b45104688ad7a53d09c0ebecd2be14fca98fdaf4/mlir/unittests/Dialect/OpenACC)
