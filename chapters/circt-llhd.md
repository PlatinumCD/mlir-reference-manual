# CIRCT `llhd` Dialect

A clock changes twice in a typical period. An edge-triggered register
usually updates only once. If a compiler turns every wake-up of a
clock-sensitive process into a register update, a falling edge can
overwrite the result of the rising edge. There is a second trap: the
new value can be scheduled for later in the same simulation time step.
Reading it immediately after scheduling the write might still give the
old value.

LLHD gives those distinctions an explicit representation in MLIR.
Signals and nets are objects you can observe. A process can read them,
suspend, resume and schedule updates. Use it while you still need to
explain **when** an observation was made. A [Comb](circt-comb.md)
expression by itself has no event queue. A [Seq](circt-seq.md) register
is more concise once you know the behavior really is a register.

## Follow the rising edge across a wait

Use the same [split.sv](../examples/circt/split.sv) as in
[Moore](circt-moore.md). With the SystemVerilog frontend enabled:

```bash
circt-verilog examples/circt/split.sv --ir-llhd -o split-llhd.mlir
circt-verilog examples/circt/split.sv --ir-hw -o split-hw.mlir
```

Begin with the process in `split-llhd.mlir`. There are two probes of
the clock around a wait. Here is the edge detector in isolation,
with the blocks and values renamed:

```mlir
^observe:
  %old = llhd.prb_net %clock : i1
  llhd.wait (%sensitive : i1), ^resume
^resume:
  %now = llhd.prb_net %clock : i1
  %wasLow = comb.xor bin %old, %true : i1
  %rising = comb.and bin %wasLow, %now : i1
  cf.cond_br %rising, ^update, ^observe
```

`%sensitive` is the observed clock value that can wake the process.
It is not the test for a rising edge. With this two-state representation
the test is `(!old) & now`:

| Before | After | Meaning |
|:---:|:---:|---|
| 0 | 1 | Wake, then take the update branch. |
| 1 | 0 | Wake, but go back to observing without an update. |
| 0 | 0 | No clock change to trigger this wait. |
| 1 | 1 | No clock change to trigger this wait. |

It would be incorrect to replace the second probe with the first
because the SSA operand names match. The intervening wait is precisely
where the value can change. This table accounts for known binary
transitions; do not use it as a complete table of SystemVerilog edges
involving X or Z.

## The update does not happen at the probe

On the rising branch, two extracts select the high three and low five
bits. For `8'hB6` those are 5 and 22. Both drives have a delay produced
by `llhd.constant_time <0ns, 1d>`. No physical nanoseconds elapse, but
there is a delta step before the scheduled updates. This is how this
lowering represents the nonblocking assignments.

A useful thought experiment is to start with tag 2. A read made before
the scheduled drive takes effect can still observe 2. After the update
it should see 5, assuming no other driver. Replacing `llhd.drv` with
`llhd.assign` changes when the write is visible. Conversely, treating
one delta step as one **clock cycle** would insert an entire cycle of
latency that the source never asked for.

## Types and attributes

LLHD defines `!llhd.time`, a simulation time type. A time value combines a real-time quantity, a delta step, and an epsilon slot. The real-time part represents physical time such as nanoseconds. The delta step models infinitesimal simulation steps. The epsilon value models an absolute time slot within a delta step, which is useful for SystemVerilog scheduling regions.

LLHD also defines `!llhd.ref<T>`, a reference to a signal or variable carrying a nested type `T`. A signal operation returns a reference. Probe and drive operations use that reference to read from or write to the signal.

`!llhd.net<T>` carries a net whose kind determines how multiple drivers are resolved. It is not interchangeable with a signal reference or the value read from it.

The custom time attribute is `#llhd.time<...>`. For example, `#llhd.time<1ns, 0d, 0e>` represents a one-nanosecond time value with zero delta and zero epsilon. `llhd.constant_time` materializes such an attribute as an SSA value.

Most payload data uses regular MLIR or CIRCT hardware types. Signals can carry integer types, arrays, structs, unions, and other hardware value types through `!llhd.ref<...>`.

## Operation reference

::: {.op-index dialect="llhd"}
:::

The 32 operations separate time, signal and net updates, processes and suspendable calls.

### Time Operations

```text
llhd.constant_time
llhd.current_time
llhd.time_to_int
llhd.int_to_time
llhd.delay
```

`llhd.constant_time` creates an SSA time value from a `#llhd.time` attribute. `llhd.current_time` reads the current simulation time and has a memory-read side effect so it is not incorrectly moved across waits. `llhd.time_to_int` converts time to an integer number of femtoseconds, and `llhd.int_to_time` performs the inverse conversion. `llhd.delay` propagates value changes after a specified time delay.

These operations are the part of LLHD that has no direct equivalent in ordinary combinational hardware. They preserve event-queue timing until the compiler can remove or lower it.

### Signal Creation, Probing, Driving, and Projection

```text
llhd.sig
llhd.prb
llhd.drv
llhd.output
llhd.global_signal
llhd.get_global_signal
llhd.sig.extract
llhd.sig.array_slice
llhd.sig.array_get
llhd.sig.struct_extract
```

`llhd.sig` creates a signal with an optional initial value and returns a `!llhd.ref<T>`. `llhd.prb` probes a signal and returns its current value. `llhd.drv` drives a new value onto a signal after a time value, optionally guarded by an enable. `llhd.output` is a shorthand that creates a signal and continuously drives it from a value after a delay.

`llhd.global_signal` declares a symbol-visible global signal. `llhd.get_global_signal` gets a reference to such a global signal.

The projection operations create references to parts of signals. `llhd.sig.extract` extracts a bit range from an integer signal. `llhd.sig.array_slice` gets a consecutive subrange from an array signal. `llhd.sig.array_get` gets one array element. `llhd.sig.struct_extract` gets a named struct field.

Use `llhd.assign` to update a signal immediately. With no initializer on `llhd.sig`, do not assume the first value is zero.

### Nets and their parts

`llhd.net` creates a net with a resolution kind. `llhd.assign_net` supplies a driver without a delay; `llhd.prb_net` observes the value. The distinction matters when several sources connect to a net. Read the net kind before treating an assignment as a unique definition.

`llhd.net.extract` selects a bit range, `llhd.net.array_get` one array element, `llhd.net.array_slice` a range of elements and `llhd.net.struct_extract` a field. They select parts of the **net**. Probing first and extracting from the resulting bits instead gives a value, no longer something to drive.

### Processes and Terminators

```text
llhd.process
llhd.final
llhd.combinational
llhd.wait
llhd.halt
llhd.yield
```

`llhd.process` is a concurrent process that runs during simulation. It can suspend with `llhd.wait`, resume when observed values change, and optionally produce result values that are held while the process is suspended.

`llhd.final` is a process that runs at the end of simulation. It cannot use `llhd.wait`, because there is no later time slot to resume into. It must eventually terminate with `llhd.halt`.

`llhd.combinational` is a procedural region that executes at the beginning of simulation and again whenever values used in the body change. It terminates with `llhd.yield`, which returns values from the combinational region.

`llhd.wait` suspends a process or coroutine until observed values change or a delay passes, then resumes at a successor block. `llhd.halt` suspends a process or coroutine forever. `llhd.yield` returns values from a combinational process or a global signal initializer.

### Coroutines

```text
llhd.coroutine
llhd.call_coroutine
llhd.return
```

`llhd.coroutine` defines a suspendable subroutine. It is the lowered form of a SystemVerilog task-like construct. A coroutine can wait and halt like a process.

`llhd.call_coroutine` calls a coroutine from a process or another coroutine. The caller suspends until the callee returns.

`llhd.return` returns from a coroutine to its caller.

## Transformations and conversions

The LLHD pass file defines eleven passes. They do not form one mandatory pipeline, but they fit together as a lowering story from procedural/event-queue IR to structural hardware IR.

`llhd-wrap-procedural-ops` wraps procedural operations such as `func.call` and `scf` operations directly inside an `hw.module` body into `llhd.combinational` regions. This gives those operations an SSACFG region where inlining and control-flow conversion can work.

`llhd-inline-calls` inlines `func.call` operations nested inside `llhd.combinational`, `llhd.process`, and `llhd.final` operations in hardware modules. It expects procedural wrapping to have happened first, because graph regions cannot directly absorb arbitrary inlined control flow.

`llhd-unroll-loops` unrolls control-flow loops inside `llhd.combinational` regions when their bounds are statically known. It replicates loop bodies and replaces induction variables with constants.

`llhd-remove-control-flow` removes acyclic control flow inside `llhd.combinational` regions. It merges blocks into the entry block and replaces block arguments with muxes. This requires loops to be gone and operations to be side-effect free, because conditionally executed blocks are moved into unconditional position.

`llhd-lower-processes` converts process operations to combinational operations where possible. It recognizes processes whose wait/control-flow shape describes combinational behavior, ensures all outside operands are observed, replaces the process with `llhd.combinational`, and replaces the wait with `llhd.yield`.

`llhd-deseq` converts sequential processes to registers. It analyzes past and present values, control conditions, and process structure to build `seq` registers and related logic. The LLHD docs note an important reset implication: the pass follows the common synthesis-tool behavior of mapping edge-sensitive reset descriptions to level-sensitive register resets without requiring the reset value to be proven constant.

`llhd-sig2reg` promotes eligible LLHD signals to SSA values. It traces signal aliases, probes, drives, and projected intervals. If drives do not overlap in unsupported ways and delays are known, the pass replaces signal behavior with value-level logic.

`llhd-mem2reg` promotes memory and signal slots into SSA values using reaching definitions and block arguments. It understands blocking-like drives, delta-delayed drives, and drive conditions.

`llhd-hoist-nets` moves eligible net probes out of processes, avoiding redundant reads while preserving observations across waits.

`llhd-hoist-signals` hoists probes and promotes drives to process results when doing so is semantically safe. It avoids moving probes that would change sampling behavior across `llhd.wait`.

`llhd-combine-drives` combines scalar or field-level drives into aggregate drives. If drives cover all fields or elements of an aggregate signal, the pass can build a single aggregate value and drive the whole signal.

## Which observations can disappear?

```bash
circt-opt split-llhd.mlir --llhd-hoist-nets --llhd-sig2reg -o promoted.mlir
```

In this example, `promoted.mlir` no longer needs separate nets for
the two inputs. The wait still exists. Look at the value **passed along
the edge** to the resume block. It preserves the old clock sample.
The branch still tests the old and current levels, and the output drives
still carry their delay. Counting probes is not enough to tell whether a
sample was lost; track the value through block arguments too.

Now compare `split-hw.mlir`. The complete frontend pipeline recognized
the register pattern. Two `seq.firreg` operations share a clock of type
`!seq.clock` and the two bit extracts survive. The intermediate
experiment above is not the whole pipeline. Even adding `--llhd-deseq`
alone to those two passes left a process in the tested input. A pass
can require the structure produced by earlier normalization.

When comparing traces, choose the same sampling instant on both sides.
A testbench that observes the output in the clock-triggering region
can report the old tag even when the logic is correct. Sample after
the scheduled updates, as the [byte-stage testbench](../examples/circt/byte-stage-tb.sv)
does, and also test a falling edge with different input data.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/LLHD/LLHD.td)
- [Immediate signal and net assignments](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/LLHD/LLHDOps.td#L322)
- [LLHD pass definitions and anchors](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/LLHD/LLHDPasses.td)
- [Why probes cannot be reused indiscriminately across a wait](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/LLHD/Transforms/hoist-nets.mlir)
- [Signals that can and cannot be promoted](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/LLHD/Transforms/sig2reg.mlir)
- [Recognizing register behavior](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/LLHD/Transforms/deseq.mlir)
