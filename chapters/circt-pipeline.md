# CIRCT `pipeline` Dialect

Consider the eight-bit expression `(a + b) XOR a` from
[Calyx](circt-calyx.md) and [Handshake](circt-handshake.md).
Suppose the adder followed by the XOR is too much logic for one
clock period. Put a stage boundary after the addition. How many
eight-bit values have to cross it?

**Two.** The second stage needs the sum and the original value of `a`.
If you register just the sum, the XOR can combine one transaction's
sum with the next transaction's input. A constant-input test would
probably pass. This is a timing bug with no type mismatch.

The `pipeline` dialect lets you describe stage placement and the
values that cross stages before you create concrete registers and
control logic. It describes a **hardware** pipeline, not the sequence
of compiler passes that transforms it. Use it when you are changing
the partition of work across clock boundaries.

## Make the missing register visible

[mix-pipe.mlir](../examples/circt/mix-pipe.mlir) puts the adder in
the first block and the XOR in the last. There is one intervening
stage boundary. The design accepts new inputs on consecutive active
cycles and has no stall input.

```mlir
hw.module @MixPipe(in %a: i8, in %b: i8, in %go: i1,
                   in %clk: !seq.clock, in %rst: i1,
                   out result: i8, out done: i1) {
  %out, %valid = pipeline.scheduled(%x : i8 = %a, %y : i8 = %b)
      clock(%clk) reset(%rst) go(%go) entryEn(%en0) -> (r: i8) {
    %sum = comb.add %x, %y : i8
    pipeline.stage ^finish
  ^finish(%en1: i1):
    %s = pipeline.src %sum : i8
    %oldX = pipeline.src %x : i8
    %v = comb.xor %s, %oldX : i8
    pipeline.return %v : i8
  }
  hw.output %out, %valid : i8, i1
}
```

The two `pipeline.src` operations identify the earlier values needed
by the second block. First ask for an explicit description of the
boundary, then turn that boundary into hardware:

```bash
circt-opt examples/circt/mix-pipe.mlir --pipeline-explicit-regs -o staged.mlir
circt-opt staged.mlir --lower-pipeline-to-hw -o mix-hw.mlir
```

In `staged.mlir` the `pipeline.stage` terminator's `regs(...)` list
carries the sum and `x`. The next block receives two `i8` arguments
and an `i1` enable. The `pipeline.src` operations are gone. In
`mix-hw.mlir` there are three `seq.compreg` operations:

| Register | What it samples | Why it crosses the boundary |
|---|---|---|
| Eight-bit sum | The first stage's addition | Supplies the left XOR operand |
| Eight-bit input | `a` from that same transaction | Supplies the matching right operand |
| One-bit enable | `go`, reset to false | Says whether this result belongs to a valid input |

The two data registers in this dump have **no reset value**. The
valid register does. Do not write a test requiring the data bus to
be zero while `done` is low. A zero-valued **valid** result and an
invalid cycle carrying some arbitrary bits are different events.

## Diagnose a transaction mix-up

Take consecutive inputs `(5, 3)` and `(2, 1)`. For the first, the
sum is 8 and the expected result is `8 XOR 5 = 13`. For the second,
the sum is 3 and the result is `3 XOR 2 = 1`. If the first result
comes out as 10, compute `8 XOR 2`. That is the signature of using
the next input instead of the stored operand. Trace the second
eight-bit register before changing the adder.

Latency and throughput answer different questions here. There is
one register boundary between the two computations. The circuit can
still capture one new input pair at each active edge. Inserting a gap
in `go` propagates a corresponding invalid result; it need not stop
the data registers from changing.

## Core concepts

### Pipeline Phases

The dialect is easiest to understand as a sequence of phases.

In the unscheduled phase, `pipeline.unscheduled` contains a single graph-like
body. The operations describe the work to perform, but not yet the stage where
each operation will run.

In the scheduled phase, `pipeline.scheduled` contains multiple blocks. Each
block is a pipeline stage. A `pipeline.stage` terminator says which block is
next. A `pipeline.return` terminator supplies the final data outputs.
The enclosing operation also exposes completion.

In the register-materialized phase, the pipeline is still represented by
`pipeline.scheduled`, but cross-stage values have been made explicit. Stage
blocks receive block arguments, and `pipeline.stage` lists values in `regs` and
`pass` groups. Values in `regs` become stage registers; values in `pass` move
through a stage without being registered.

After that, `lower-pipeline-to-hw` lowers the pipeline abstraction into
ordinary hardware operations.

### Control Signals

Pipeline container operations carry data inputs and outputs, but they also
carry hardware control.

The `clock` is required. The `go` signal starts or enables a new item entering
the pipeline. The `done` result reports when an item reaches the end. `reset`
is optional. `stall` is optional and is used to stop the pipeline or selected
stages from advancing.

The source TableGen notes that the current scheduled pipeline operation is
designed for initiation interval 1. That means the intended steady-state model
is that the pipeline can accept a new input every cycle. Pipelines with larger
initiation intervals need extra user-managed readiness state.

### Stages and SSA Values

Before explicit registers are materialized, a value defined in an earlier stage
may be referenced from a later stage through `pipeline.src`.

That does not mean the value is a normal free wire. It means "this value crosses
one or more stage boundaries, and a later pass must decide how to route it."
The `pipeline.src` operation also acts as a barrier against canonicalizations
that would incorrectly move or merge operations across stage boundaries.

After `pipeline-explicit-regs`, those implicit crossings become explicit block
arguments and `pipeline.stage` operands. At that point, the invariant is simple:
any value used inside a stage must be defined inside that stage, either by an
operation in the stage or by a block argument.

### Latency

`pipeline.latency` wraps multi-cycle work. It tells the register materializer
that the value is not available immediately in the next stage. Until the
declared latency has elapsed, the value must be passed through stages rather
than registered as an available result.

The terminator for that region is `pipeline.latency.return`.

### Stallability

`pipeline.scheduled` can carry a `stallability` attribute when it has a stall
signal. Each bit corresponds to a stage. A set bit means the stage is stallable;
an unset bit marks a non-stallable stage.

Non-stallable stages are useful for resources that cannot immediately stop once
started. This has a real design implication: downstream logic must be able to
absorb the values that continue to flow out after a stall is asserted.

## Types and attributes

The Pipeline dialect does not define a large custom type system. It reuses
ordinary MLIR and CIRCT hardware types for data values. The clock operand uses
the Seq dialect clock type, and control signals such as `go`, `done`, `reset`,
and `stall` are `i1`.

Important attributes include:

| Attribute | Where it appears | Meaning |
| --- | --- | --- |
| `name` | `pipeline.unscheduled`, `pipeline.scheduled` | Optional human-readable pipeline name used for generated names during lowering. |
| `inputNames` | Pipeline container ops | Names for pipeline inputs. |
| `outputNames` | Pipeline container ops | Names for pipeline outputs. |
| `stallability` | `pipeline.scheduled` | Optional per-stage bits describing which stages can stall. |
| `registerNames` | `pipeline.stage` | Optional names for registers emitted at a stage boundary. |
| `passthroughNames` | `pipeline.stage` | Optional names for pass-through stage values. |
| `operator_lib` | `pipeline.unscheduled` used by scheduling | Symbol reference to an SSP operator library used by `pipeline-schedule-linear`. |
| `ssp.operator_type` | Operations inside an unscheduled pipeline | Operator type used by the linear scheduler to look up latency. |

## Operation reference

::: {.op-index dialect="pipeline"}
:::

The seven operations divide into containers, stage connections and latency annotations.

| Operation | Purpose |
| --- | --- |
| `pipeline.unscheduled` | Pipeline container for a graph of operations that has not yet been assigned to stages. |
| `pipeline.scheduled` | Pipeline container whose body is divided into ordered stage blocks. |
| `pipeline.src` | References a value from an earlier stage before explicit registers have been materialized. |
| `pipeline.stage` | Terminator for a scheduled stage; identifies the next stage and lists registered or pass-through values after materialization. |
| `pipeline.return` | Terminator for `pipeline.unscheduled` and `pipeline.scheduled`; returns pipeline data results. |
| `pipeline.latency` | Region wrapper for multi-cycle work with a declared latency. |
| `pipeline.latency.return` | Terminator for the body of `pipeline.latency`. |

## Transformations and conversions

Pipeline has two dialect-local transformation passes and one main conversion
pass.

| Pass | Kind | What it does |
| --- | --- | --- |
| `pipeline-schedule-linear` | Transformation | Converts `pipeline.unscheduled` operations into `pipeline.scheduled` operations using operation latencies from an SSP operator library. |
| `pipeline-explicit-regs` | Transformation | Makes cross-stage def-use chains explicit by adding stage block arguments and `pipeline.stage` `regs` or `pass` operands. |
| `lower-pipeline-to-hw` | Conversion | Lowers `pipeline.scheduled` operations inside HW modules into HW, Seq, and Comb operations. |

### `pipeline-schedule-linear`

This pass schedules an unscheduled pipeline. It expects the
`pipeline.unscheduled` operation to have an `operator_lib` attribute pointing to
an `ssp.operator_library`. Non-return operations inside the pipeline are
expected to carry `ssp.operator_type` attributes so the pass can find operator
latencies.

The pass builds a scheduling problem, solves it with CIRCT's scheduling
utilities, creates a `pipeline.scheduled`, creates stage blocks, inserts
`pipeline.stage` terminators, and inserts `pipeline.src` operations for values
used across stage boundaries.

### `pipeline-explicit-regs`

This pass works on scheduled pipelines. It walks the stages in order and finds
operands that cross from earlier stages into later stages. It then routes those
values through intervening stages.

For normal values, this creates register crossings. For values produced by
`pipeline.latency`, it may create pass-through crossings until the declared
latency has elapsed. Finally, it removes `pipeline.src` operations because the
stage boundary dataflow has become explicit.

### `lower-pipeline-to-hw`

This conversion pass lowers scheduled pipeline operations inside `hw.module`
operations. It emits hardware-level structure for data registers, valid/done
control, stall behavior, reset behavior, and clock enables.

The pass has two important options:

| Option | Meaning |
| --- | --- |
| `clock-gate-regs` | Clock-gate each register instead of using the default input-muxing style. |
| `enable-poweron-values` | Add power-on values to pipeline control registers. |

The conversion depends on the `hw`, `comb`, and `seq` dialects.

## Simulate a gap and a reset

Use the `mix-hw.mlir` from above and the
[matching testbench](../examples/circt/mix-pipe-tb.sv):

```bash
firtool mix-hw.mlir --format=mlir --verilog --strip-debug-info \
  --lowering-options=svVarDeclStyle=logic -o MixPipe.sv
iverilog -g2012 -s tb -o mix-sim MixPipe.sv examples/circt/mix-pipe-tb.sv
vvp mix-sim
```

The bench applies reset with `go` high, sends the two consecutive
transactions above, inserts an invalid cycle, then sends `(250, 10)`.
It changes the inputs **after** capture and before comparing results
to expose any accidental direct path from a new input. The printed
results are 13, 1 and 254. The last addition wraps to 4 at eight
bits; `4 XOR 250 = 254`.

This checks the chosen schedule and its generated registers. It does
not establish that physical placement meets the desired clock period.
For a pipeline with stalls, extend the test to hold a valid transaction
in place and check that both data and enable advance together.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Pipeline/Pipeline.td)
- [Cross-stage values and explicit registers](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Pipeline/Transforms/explicit-regs.mlir)
- [Scheduling using operator latency](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Pipeline/Transforms/schedule-linear-pipeline.mlir)
- [Registers and delayed enables after conversion](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/PipelineToHW/test_basic.mlir)
- [Testing a stallable design](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/Dialect/Pipeline/stall/stallTest.mlir)
