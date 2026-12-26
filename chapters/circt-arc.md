# CIRCT `arc` Dialect

A counter increments on a rising edge. A simulator evaluates the
circuit twice while the clock stays high. Does the counter increment
twice? If your simulator implements `if (clk) ++count;`, it does.
The circuit does not.

The `arc` dialect is a way to turn a hardware description into an
efficient **program that simulates the hardware**. It separates the
logic that computes a next value from the state and scheduling rules
that determine when that value takes effect. Arcilator uses these
representations on the way to LLVM and executable code. For a
synthesizable Verilog description of the circuit, the normal
[Seq](circt-seq.md) and [SV](circt-sv.md) path is a better fit.

## One step is not one cycle

[count.mlir](../examples/circt/count.mlir) contains the following
circuit followed by a software driver. The clock is exposed as a
one-bit port so the driver can set it. `seq.to_clock` marks its
role inside the hardware.

```mlir
hw.module @Count(in %clk: i1, in %reset: i1, out value: i8) {
  %clock = seq.to_clock %clk
  %zero = hw.constant 0 : i8
  %one = hw.constant 1 : i8
  %q = seq.compreg %next, %clock reset %reset, %zero : i8
  %next = comb.add %q, %one : i8
  hw.output %q : i8
}
```

The feedback from `%q` to `%next` is intentional. The register
separates successive values in time. Reading the module as a C++
loop would miss that separation.

```bash
arcilator examples/circt/count.mlir --run --jit-entry=main
```

A JIT-enabled build prints:

```text
reset = 00
rise = 01
held = 01
rise = 02
```

The driver creates one model instance, sets reset and drives a low
then a high clock. It removes reset, drives low and high again,
then does something unusual: it calls `arc.sim.step` without
touching the clock. These are the three operations behind the
`held` line:

```mlir
arc.sim.step %m : !arc.sim.instance<@Count>
%c = arc.sim.get_port %m, "value" : i8, !arc.sim.instance<@Count>
arc.sim.emit "held", %c : i8
```

This evaluates the model again. It does **not** invent a new clock
transition. The driver has to provide the low level and the next
high level to reach 2. Driving both levels between evaluations
would also be wrong: the simulator would never observe the low one.

## Find where edge detection appears

```bash
arcilator examples/circt/count.mlir --emit-mlir --until-after=arc-conv \
  -o arcs.mlir
arcilator examples/circt/count.mlir --emit-mlir --until-after=state-lowering \
  -o state.mlir
```

In `arcs.mlir` find `arc.define`, then the `arc.call` and `arc.state`
inside `@Count`. The call computes ordinary logic. The state
operation records the clock, reset and a latency of one. It is the
boundary across which a value must persist. Two models can share
the same logic definition without sharing a counter.

In `state.mlir` look for two allocations, one for an `i8` counter
and one for an `i1`. That extra bit stores the **previous clock**.
Compare the generated XOR and AND to this table:

| Previous | Current | Changed? | Changed AND current | Effect |
|--:|--:|--:|--:|:--|
| 0 | 0 | 0 | 0 | No edge |
| 0 | 1 | 1 | 1 | Reset or increment |
| 1 | 0 | 1 | 0 | Falling edge |
| 1 | 1 | 0 | 0 | Held high |

An `arc.state_read` obtains the old level. An `arc.state_write`
saves the current one for next time. The old SSA value is still
available for the comparison even after the state write. Inside
the rising-edge branch the simulator either writes zero or reads,
increments and writes the counter. The two allocations do not imply
the original circuit gained a physical register. One is bookkeeping
required by the simulation algorithm.

## Core Types and Attributes

`!arc.state<T>` is a reference-like handle to a stored value of type `T`. It is
read with `arc.state_read` and updated with `arc.state_write`.

`!arc.memory<N x T, A>` represents a memory with `N` words of word type `T` and
address type `A`. The dialect has high-level memory ports and lower-level
memory read/write operations.

`!arc.storage` and `!arc.storage<N>` represent simulation storage regions.
Storage operations allocate or address subregions that later hold state,
memories, arrays, and runtime model data.

`!arc.sim.instance<@model>` is a simulation instance handle used by
`arc.sim.*` operations.

`!arc.coroutine_pc<@coro>` and `!arc.coroutine_state<@coro>` are opaque
coroutine program counter and persisted-state types. `arc-lower-coroutines`
replaces them with concrete state and PC representations.

`!arc.arrayref<N x T>` is a reference-like array type used when arrays have been
bufferized.

`#arc.trace_tap` records trace metadata: signal type, state offset, and one or
more names. The dialect also defines enum attributes for `arc.zero_count` and
the `arc-lower-vectorizations` mode option.

## Operation reference

::: {.op-index dialect="arc"}
:::

### Reading the operation groups

Arc definitions and calls are built around `arc.define`, `arc.call`,
`arc.output`, and `arc.state`. `arc.define` is a function-like state-transfer
arc. `arc.state` instantiates a state element whose next value is computed by an
arc. `arc.call` invokes an arc without creating state, and `arc.output`
terminates an arc or other Arc region.

Model and storage operations describe the simulator object. `arc.model`
contains the stratified model body. `arc.alloc_state`, `arc.alloc_memory`,
`arc.root_input`, `arc.root_output`, and `arc.storage.get`
allocate or address pieces of model storage. `arc.state_read`,
`arc.state_write`, `arc.current_time`, `arc.get_next_wakeup`,
`arc.set_next_wakeup`, and `arc.terminate` interact with stored simulation
state.

Memory operations come in two levels. `arc.memory`, `arc.memory_read_port`, and
`arc.memory_write_port` represent higher-level memory structures and ports.
`arc.memory_read` and `arc.memory_write` are lower-level explicit memory
accesses produced later in state lowering.

Clock-tree and lifecycle regions use `arc.initial` and `arc.final` for code that
runs at the start and end of simulation. `arc.execute` embeds an SSACFG region
inside Arc's graph-style regions.

Coroutine operations model suspendable processes. The `arc.coroutine.*` family
defines coroutines, calls them, yields, returns, halts, checks PC sentinel
values, creates initial PC/state values, and runs a coroutine continuously in an
`hw.module`.

Simulation orchestration operations are `arc.sim.*`. They instantiate models,
set inputs or time, read ports, step or run the simulation and emit values.
`arc.as_context` obtains an instance context from storage or an instance
handle. `arc.inferred_context` stands in for the context before it is
threaded through calls. `arc.context.state_offset` addresses a state or
memory using a byte offset relative to the start of model state.

Optimization helper operations include `arc.lut`, `arc.zero_count`,
`arc.vectorize`, `arc.vectorize.return`, and `arc.tap`. Arrayref operations
represent bufferized arrays with reference semantics.

## Transformations and conversions

The 34 Arc passes in this build are:

<details>
<summary>34 names in this group</summary>

```text
arc-add-taps
arc-allocate-state
arc-canonicalizer
arc-dedup
arc-extract-model-functions
arc-find-initial-vectors
arc-generate-driver
arc-infer-context
arc-infer-memories
arc-infer-state-properties
arc-inline
arc-insert-runtime
arc-latency-retiming
arc-lower-arcs-to-funcs
arc-lower-arrays
arc-lower-context-ops
arc-lower-coroutines
arc-lower-lut
arc-lower-processes
arc-lower-state
arc-lower-vectorizations
arc-lower-verif-simulations
arc-make-tables
arc-merge-ifs
arc-merge-taps
arc-mux-to-control-flow
arc-outline
arc-print-cost-model
arc-remove-i0-types
arc-resolve-xmr
arc-simplify-variadic-ops
arc-split-funcs
arc-split-loops
arc-strip-sv
```

</details>

The entry conversion is `convert-to-arcs`, declared in CIRCT's conversion pass
table rather than the Arc pass table. It outlines logic between registers into
`arc.define` state-transfer arcs and replaces the original register behavior
with arc invocations and latency. It rewrites selected LLHD combinational
operations and then outlines operations into arcs. Its `tap-registers` option
controls whether registers become observable.

The exit conversion is `lower-arc-to-llvm`. It lowers the state-transfer Arc
representation to LLVM-compatible IR using `cf`, `scf`, `func`, and LLVM
dialect support.

The arcilator pipeline ties these pieces together. It runs simulation and
memory preparation, converts to arcs, optionally deduplicates, flattens modules,
canonicalizes, optimizes arcs, lowers state, allocates state storage, converts
arc definitions to functions, inserts runtime support, optionally lowers arrays,
and finally lowers Arc to LLVM.

## What the Major Passes Do

`arc-outline` extracts pure operations, and `arc-lower-processes` turns
LLHD processes into coroutines. `arc-extract-model-functions` separates
initialization, evaluation and finalization. `arc-infer-context` and
`arc-lower-context-ops` resolve access to the active instance.

`arc-lower-state` turns state operations into explicit reads and writes grouped by clock tree.
`arc-allocate-state` computes storage layout for model state. `arc-insert-runtime`
adds structures and calls needed by the Arc runtime library. `arc-generate-driver`
emits a driver function that instantiates a model and repeatedly advances
simulation time until no wakeup remains.

Optimization passes clean up the state-transfer representation. `arc-dedup`
merges equivalent arcs, even when they differ only by constants that can be
outlined. `arc-inline` inlines tiny arcs. `arc-split-loops` breaks zero-latency
feedback loops through arcs. `arc-latency-retiming` pushes latency through the
design. `arc-canonicalizer`, `arc-merge-ifs`, `arc-simplify-variadic-ops`,
`arc-mux-to-control-flow`, `arc-strip-sv`, `arc-remove-i0-types`, and
`arc-resolve-xmr` prepare the IR for cleaner simulation lowering.

Specialized lowering passes handle nontrivial constructs. `arc-lower-coroutines`
turns coroutine definitions into state-machine functions with explicit state and
program counters. `arc-lower-arrays` uses bufferized arrayrefs. `arc-lower-lut`
lowers lookup tables into `hw` and `comb`. `arc-lower-vectorizations` removes
`arc.vectorize` boundaries in stages or fully, using either packed integers or
SIMD vector types. [`arc-lower-arcs-to-funcs`](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Arc/ArcPasses.td#L179)
converts arc definitions to functions. A call to one of those
functions computes a result. Deciding **when** that computation
runs belongs to the model's evaluation and clock logic. Calling
an extracted function need not advance simulation time.

Observability and analysis passes include `arc-add-taps`, `arc-merge-taps`,
`arc-infer-memories`, `arc-infer-state-properties`, `arc-find-initial-vectors`,
`arc-make-tables`, and `arc-print-cost-model`.

## Choose how time advances

Use `arc.sim.step` when the harness controls input changes. Its
optional time increment is applied **after** evaluation and is
measured in femtoseconds. Time and clock level are separate: adding
time does not toggle an external input. Use `arc.sim.run` when the
model schedules its own future wakeups. It advances to scheduled
events until termination or until there is nothing left to do.
A quiescent model waiting for an external clock is not evidence
that a complete test ran.

For a diagnostic exercise, remove the low step immediately before
the last rising edge from the driver. Leave both assignments. With
no intervening evaluation, the last emitted value stays `01`. Check
the driver trace before changing the adder or the reset logic.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Arc/Arc.td)
- [JIT driver and clock toggles](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/arcilator/JIT/counter.mlir)
- [Initialization and finalization](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/arcilator/JIT/lifecycle.mlir)
- [Simulation status, context and time semantics](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Arc/ArcOps.td)
- [Arc transformation definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Arc/ArcPasses.td)
