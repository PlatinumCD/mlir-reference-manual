# CIRCT `loopschedule` Dialect

A four-element dot product performs four multiplications and four
accumulations. Each addition needs the result of the previous one.
Does that mean the circuit must finish the first addition before
even loading the second pair of numbers?

No. The **sum** depends on an earlier iteration; the next pair of
**inputs** does not. `loopschedule` lets the compiler record when
each part starts, which values cross stage boundaries and which
results feed the next iteration. Unlike [SSP](circt-ssp.md), this
representation still contains the operations that compute the answer.

## Start with an ordinary loop

[dot-loop.mlir](../examples/circt/dot-loop.mlir) has an induction
variable `%i` and a running sum `%sum`. For `a = [1, 2, 3, 4]`
and `b = [5, 6, 7, 8]`, the products are 5, 12, 21 and 32.
The successive sums must be 5, 17, 38 and 70.

```mlir
func.func @dot(%a: memref<4xi32>, %b: memref<4xi32>) -> i32 {
  %zero = arith.constant 0 : i32
  %result = affine.for %i = 0 to 4 iter_args(%sum = %zero) -> (i32) {
    %x = affine.load %a[%i] : memref<4xi32>
    %y = affine.load %b[%i] : memref<4xi32>
    %p = arith.muli %x, %y : i32
    %next = arith.addi %sum, %p : i32
    affine.yield %next : i32
  }
  return %result : i32
}
```

```bash
circt-opt examples/circt/dot-loop.mlir --convert-affine-to-loopschedule \
  -o scheduled.mlir
```

Find `II = 1`, `trip_count = 4` and the three
`loopschedule.pipeline.stage` operations. Do **not** number their
start times by their order in the file. The printed offsets in
this build are 0, 1 and 4.

| Offset | Work started | Values that leave the stage |
|--:|:--|:--|
| 0 | Load both elements and increment the index. | Two integers and the next index. |
| 1 | Multiply the loaded pair. | One product. |
| 4 | Add the product to the running sum. | The next sum. |

The conversion's scheduling model gives integer multiplication a
latency of three. A multiply started at offset 1 supplies the
consumer at offset 4. There are no separate stage bodies just to
fill offsets 2 and 3. Those numbers are assumptions in the scheduler,
not measurements from a particular chip.

## Overlay four iterations

For a stage with offset `s` in iteration `i`, its scheduled start
is `i * II + s` relative to the first launch. Use that formula on
the output, without assuming that every stage takes one cycle.

| Iteration | Loads start | Multiply starts | Add starts | Sum computed by that add |
|--:|--:|--:|--:|--:|
| 0 | 0 | 1 | 4 | 5 |
| 1 | 1 | 2 | 5 | 17 |
| 2 | 2 | 3 | 6 | 38 |
| 3 | 3 | 4 | 7 | 70 |

At time 4 the multiply for iteration 3 starts alongside the
accumulation for iteration 0. They operate on **different inputs**.
The additions still occur in order. An initiation interval of one
says how frequently the loop can launch work, not that the entire
dot product finishes in one cycle.

Read `loopschedule.terminator` last. The next index comes from
result 2 of the first stage, not from the final adder. The next
sum comes from the last stage. That same sum also appears in the
`results` list because the caller wants the final value. Losing
either feedback edge changes the loop, even if every stage's
arithmetic is still correct.

## Core Model

The dialect's current implementation is centered on pipelined loops. CIRCT's
rationale document discusses pipelined and sequential scheduled loops as design
concepts, but the current operation inventory is the pipeline representation.

A pipelined loop has an initiation interval, written as `II`. The initiation
interval is the number of cycles between the start of successive loop
iterations. If `II = 1`, the pipeline can start a new iteration every cycle. If
`II = 3`, it starts a new iteration every three cycles.

Inside the pipeline, operations are grouped into stages. Each
`loopschedule.pipeline.stage` has a `start` attribute that gives the stage's
start cycle. Values computed in a stage are passed out through
`loopschedule.register`, which models the fact that hardware needs registers to
carry values forward across cycles. The pipeline as a whole ends with
`loopschedule.terminator`, which says which registered values become the next
iteration arguments and which become the pipeline results.

This gives the dialect a two-level structure:

- the pipeline describes the loop-level schedule,
- each stage describes the operations assigned to one start time.

## Operation reference

::: {.op-index dialect="loopschedule"}
:::

## `loopschedule.pipeline`

`loopschedule.pipeline` is the root operation of the dialect. It represents a
statically scheduled pipeline loop. It has an `II` attribute, an optional
`trip_count` attribute, optional iteration arguments, two regions, and optional
results.

The first region is the condition region. It is a single-block region that
computes whether the pipeline should keep starting new iterations. The verifier
restricts this region to a combinational body. In the current implementation,
that means a limited set of arithmetic, comparison, cast, shift, select, and
similar operations. The region must terminate with `loopschedule.register`, and
that register must carry exactly one `i1` value.

The second region is the stages region. This region contains the pipeline
stages and ends with `loopschedule.terminator`. The verifier requires the stages
region to contain at least one stage, and it only permits
`loopschedule.pipeline.stage` and `loopschedule.terminator` operations directly
inside the stages block.

The pipeline may also have `iter_args`. These are like loop-carried values in
`scf` or `affine`, but they are interpreted through the schedule. Their next
values are supplied by the pipeline terminator. This is how the dialect models
induction variables, reductions, and other values that flow from one iteration
to the next.

## `loopschedule.pipeline.stage`

`loopschedule.pipeline.stage` represents work that starts at a particular cycle
relative to the start of a pipeline iteration. Its `start` attribute must be
non-negative, and stages inside a pipeline must appear in monotonically
increasing start-time order.

The stage body is a single-block region. Operations inside the region are the
computations assigned to that stage. The body ends with `loopschedule.register`.
The values passed to that register become the stage results, and the verifier
requires those operand types to match the stage result types.

A stage may also have an optional `when` predicate. This predicate allows
conditional stage execution. If the predicate is false, the stage represents a
bubble moving through the pipeline rather than valid work. This is separate from
the pipeline condition, which controls whether new iterations are initiated.

Stages are intentionally constrained. They may use values that dominate the
pipeline, pipeline iteration arguments, or values produced by earlier stages.
That restriction preserves a coarse-grained schedule: data flows from earlier
scheduled times to later scheduled times, and lowering passes are responsible
for preserving values across the needed cycles.

## `loopschedule.register`

`loopschedule.register` is a terminator used in two places. In the condition
region of a pipeline, it registers the condition value that controls whether new
iterations start. In a pipeline stage, it registers the values computed by that
stage so those values can be consumed by later stages, the pipeline terminator,
or future iterations.

The name is intentionally hardware-flavored. In software SSA, a value can simply
be used later if it dominates the use. In hardware, a value that must survive
from one cycle to another usually needs storage. `loopschedule.register` marks
the boundary where values leave one scheduled stage and become available as
registered stage results.

The operation does not by itself choose a concrete register implementation.
That happens during lowering. At the `loopschedule` level, the important fact is
that the value crosses a scheduled boundary.

## `loopschedule.terminator`

`loopschedule.terminator` ends the stages region of a pipeline. It has two
lists: `iter_args` and `results`.

The `iter_args` list gives the values for the next loop iteration. Their types
must match the pipeline's iteration argument types, and each value must be
defined by a `loopschedule.pipeline.stage`. The `results` list gives the values
returned by the pipeline. Their types must match the pipeline result types, and
they must also come from stages.

This means the terminator is not just a syntactic end marker. It describes the
feedback and output behavior of the pipeline. Even though it appears at the end
of the stages region, the values it names may need to be available earlier than
the final stage in the next iteration. Lowering passes must preserve those
scheduled relationships.

## Transformations and conversions

Both named passes are conversions.

| Pass | Direction | What it does |
| --- | --- | --- |
| `convert-affine-to-loopschedule` | Into `loopschedule` | Converts suitable `affine` loops into scheduled `loopschedule.pipeline` operations. |
| `lower-loopschedule-to-calyx` | Out of `loopschedule` | Lowers `loopschedule` pipelines into Calyx hardware components and control. |

`convert-affine-to-loopschedule` runs on `func.func`. It analyzes affine loops
and control flow, uses dependence and cyclic scheduling analyses, constructs a
modulo scheduling problem, solves it, and creates a
`loopschedule.pipeline`. In the current implementation, it works on perfectly
nested loops but only converts single-loop nests. It lowers affine load and
store indexing to explicit memref operations, creates an induction-variable
iteration argument, computes a loop condition, groups operations by scheduled
start time, creates stages, and wires registered values into later stages and
the terminator.

`lower-loopschedule-to-calyx` runs on a module. It finds or requires a top-level
function, labels the entry point, creates Calyx components, converts index types
to fixed-width integers, builds registers for block arguments, return values,
while iteration values, and pipeline stages, builds Calyx groups for operations
and pipeline stages, generates control, performs late SSA replacement, rewrites
memory accesses, removes converted functions, and cleans up Calyx control
groups. In other words, it turns the scheduled loop structure into Calyx's
hardware-oriented component and control representation.

## From a schedule to a component

```bash
circt-opt scheduled.mlir --lower-loopschedule-to-calyx -o dot-calyx.mlir
```

The resulting [Calyx](circt-calyx.md) component has two external
memory interfaces, a `calyx.std_mult_pipe`, an adder, registers
and control groups. Look for `calyx.par` around work from different
stages and `calyx.while` in the control. At this point you are
reading a hardware implementation strategy, not another list of
start times. The table above does not predict absolute interface
latency including control, start-up and memory handshakes.

Try replacing `arith.muli` with `arith.addi` and generating a fresh
schedule. In this build the final two arithmetic operations can
share the stage at offset 1. The answer also changes: the loop
now sums the two vectors' elements and yields 36. The shorter
schedule concerns a different computation. To compare optimizations
fairly, hold the computation fixed and vary the resource or timing
model instead.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/LoopSchedule/LoopSchedule.td)
- [Scheduled affine loops and dot products](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/AffineToLoopSchedule/loops.mlir)
- [Operator latencies and construction of stages](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Conversion/AffineToLoopSchedule/AffineToLoopSchedule.cpp)
- [Invalid stage and result relationships](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/LoopSchedule/errors.mlir)
- [Component and control generation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/LoopScheduleToCalyx/convert_pipeline.mlir)
