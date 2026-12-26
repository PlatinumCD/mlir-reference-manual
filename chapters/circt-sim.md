# CIRCT `sim` Dialect

A log shows three copies of the same byte. Did the sender really
transmit it three times? In a ready/valid interface the sender may
hold a byte steady for several cycles while the receiver is stalled.
A log of `valid` alone counts attempts, not transfers.

Use `sim` to describe what a **simulator** should do as the circuit
runs. Here we want a line of text on each rising edge where both
sides agree to transfer a byte. We don't want a hardware string
builder, a serial port or an extra register on the data path.

## Observe the transaction

[monitor.mlir](../examples/circt/monitor.mlir) has inputs but no data
outputs. Its observable behavior is a print, a side effect.

```mlir
hw.module @Monitor(in %clk: !seq.clock, in %valid: i1,
                   in %ready: i1, in %data: i8) {
  %fire = comb.and %valid, %ready : i1
  sim.triggered %clk if %fire {
    %prefix = sim.fmt.literal "accepted 0x"
    %value = sim.fmt.hex %data, isUpper false specifierWidth 2 : i8
    %end = sim.fmt.literal "\0A"
    %line = sim.fmt.concat (%prefix, %value, %end)
    sim.proc.print %line
  }
  hw.output
}
```

The first operation is ordinary hardware logic. It computes the
condition continuously. The `sim.triggered` region supplies the
event (a rising edge) and tests that condition. Inside it, the
formatter gives the eight-bit input two hexadecimal digits.
`\0A` is a newline byte in the MLIR string. Building `%line` has not
printed anything yet. Only `sim.proc.print` sends it to the stream.

Run the conversion once to inspect the IR, then use `firtool` to
produce a file that a simulator can run:

```bash
circt-opt examples/circt/monitor.mlir --lower-sim-to-sv
firtool examples/circt/monitor.mlir --format=mlir --verilog \
  --strip-debug-info -o Monitor.sv
iverilog -g2012 -s tb -o observe Monitor.sv examples/circt/monitor-tb.sv
vvp observe
```

The [testbench](../examples/circt/monitor-tb.sv) drives five rising
edges. Predict the log before looking at the last column.

| Edge | Valid | Ready | Data | Printed |
|--:|--:|--:|:--|:--|
| 1 | 0 | 1 | `00` | Nothing |
| 2 | 1 | 0 | `2a` | Nothing |
| 3 | 1 | 0 | `2a` | Nothing |
| 4 | 1 | 1 | `2a` | `accepted 0x2a` |
| 5 | 1 | 1 | `07` | `accepted 0x07` |

Replacing `if %fire` with `if %valid` prints `2a` three times. No
part of the hardware protocol changed. **The observer was wrong.**
When a trace looks impossible, check where and when you sampled it
before changing the design.

## Follow a print through lowering

Inspect the first command's output. The trigger becomes `sv.always`
on a positive edge. Inside an `sv.if`, the format recipe becomes
`sv.write` with the string `"accepted 0x%02x\0A"` and a separate
eight-bit argument. In `Monitor.sv` this appears as a `$write` inside
a conditional compilation guard. Compile the same test with
`iverilog -DSYNTHESIS` in addition to the original flags and the log
is silent. The generated code deliberately excludes this observer
from that build.

You may also encounter the shorter `sim.print %line on %clk if %fire`
outside a procedural region. That form carries its own scheduling
information. To try it, remove the `sim.triggered` wrapper, keep
the formatter operations in the module body, and replace the
procedural print with that line. For this variant, inspect the
result of:

```bash
circt-opt short-monitor.mlir --sim-proceduralize --lower-sim-to-sv
```

Here the first pass creates `hw.triggered` and an `scf.if`. The
second replaces the formatted print, not every enclosing operation.
Calling `--lower-sim-to-sv` alone on this version fails to legalize
the formatting operations. A diagnostic pointing at a literal can
therefore mean the print is missing its procedural context.

## Operation reference

::: {.op-index dialect="sim"}
:::

## Plusargs and DPI

`sim.plusargs.test` and `sim.plusargs.value` wrap SystemVerilog `$test$plusargs` and `$value$plusargs`. They are pure from the IR perspective because they produce values from a format string instead of exposing all the wires, registers, initial blocks, and ifdefs needed by a concrete SV implementation. `sim.plusargs.test` returns whether a plusarg was found. `sim.plusargs.value` returns both a found flag and the parsed value.

`sim.func.dpi` declares a DPI-C imported function. Its type stores first-class argument directions: `in`, `out`, `inout`, `return`, and `ref`. This is more precise than a plain function type because DPI direction affects both call operands and the generated C/SystemVerilog ABI. `sim.func.dpi.call` calls a DPI function and can optionally carry a clock and enable. Without a clock, the call behaves combinationally as inputs change. With a clock, the call happens on a positive clock edge and results behave like registered state.

These ops are important in co-simulation and simulator integration. They let hardware IR call into external C code while retaining enough semantic detail to lower correctly to SV DPI imports and calls.

## Formatting, Printing, and Streams

The `sim.fmt.*` operations build `!sim.fstring` values. `sim.fmt.literal` is a raw fragment. `sim.fmt.string` formats a dynamic string. `sim.fmt.hex`, `sim.fmt.oct`, `sim.fmt.bin`, `sim.fmt.dec`, and `sim.fmt.char` format integer values. `sim.fmt.exp`, `sim.fmt.flt`, and `sim.fmt.gen` format floating-point values. `sim.fmt.current_time` represents the current simulation time. `sim.fmt.hier_path` represents the current hierarchical instance path. `sim.fmt.concat` joins fragments.

`sim.print` is non-procedural: it prints on a given clock edge when a condition is true. It can optionally print to an output stream. `sim.proc.print` is the procedural version used inside procedural regions. `sim.get_file` creates an output stream from a formatted file name. `sim.stdout_stream` and `sim.stderr_stream` produce standard output and standard error stream resources. `sim.flush` flushes an output stream.

The distinction between formatted strings and dynamic strings matters. A formatted string is a recipe for printing values with format specifiers. A dynamic string is a runtime value that behaves like a string.

## Dynamic Strings and Queues

Dynamic string operations include `sim.string.literal`, `sim.string.length`, `sim.string.concat`, `sim.string.int_to_string`, and `sim.string.get`. They represent SystemVerilog-style runtime strings. Constant forms have folding support, so static string computations can often collapse before lowering.

Queue operations model SystemVerilog queue behavior with value semantics. `sim.queue.empty` creates an empty queue. `sim.queue.size` returns its length. `sim.queue.push_back`, `sim.queue.push_front`, `sim.queue.pop_back`, and `sim.queue.pop_front` model insertion and removal at the ends. `sim.queue.insert`, `sim.queue.delete`, `sim.queue.set`, `sim.queue.get`, and `sim.queue.slice` model indexed access and updates. `sim.queue.concat` joins queues, `sim.queue.resize` changes bounds, `sim.queue.from_array` creates a queue from an array, and `sim.queue.cmp` compares queues for equality or inequality.

Queues are useful for testbench-like code and simulator models where dynamic collections appear, but they are not normal hardware memories.

## Simulation Control and File I/O

`sim.terminate` and `sim.pause` are procedural simulation-control operations. They correspond to `$finish` or `$fatal`, and `$stop`-style behavior. `sim.clocked_terminate` and `sim.clocked_pause` are non-procedural forms guarded by clock and condition.

`sim.triggered` is a procedural region that executes on a positive clock edge, optionally guarded by a condition. It provides a structured representation for clocked simulator behavior before lowering to `sv.always`.

The `sim.sv.*` operations model SystemVerilog file-oriented system tasks and conversions. `sim.sv.fopen` opens a file and returns a descriptor. `sim.sv.fclose` closes it. `sim.sv.fflush_all` flushes all open files. `sim.sv.channel_to_output_stream` turns a SystemVerilog channel or file descriptor into `!sim.output_stream`.

## Local Transformations

`sim-fold-value-formatters` converts constant formatted values to literals. It uses the fold behavior of formatter-producing operations to replace constant formatted fragments with literal `!sim.fstring` values where possible.

`sim-proceduralize` transforms non-procedural simulation operations with clock and enable into procedural operations wrapped in a procedural region. For example, clocked prints or control operations can become operations inside an `hw.triggered` region. This pass depends on `hw`, `seq`, and `scf` because it has to build clocked procedural structure.

`sim-squash-triggered` merges multiple `sim.triggered` operations in the same block that share a clock. If original triggers have different conditions, the pass may materialize `scf.if` inside the merged body. It has a `convert-to-hw` option that converts squashed `sim.triggered` ops to `hw.triggered`. Do not rely on ordering between the original regions.

`sim-lower-dpi-func` lowers `sim.func.dpi` declarations into `func.func` for simulation flows. It preserves the DPI function shape while moving the declaration toward a lower-level function representation.

## Conversion to SystemVerilog

The conversion pass `lower-sim-to-sv` lowers simulator-specific Sim operations to SV, HW, Seq, Comb, and Emit constructs. It is the main exit path from the dialect.

The Sim-to-SV type converter maps `!sim.output_stream` to `i32`, because SystemVerilog channels and file descriptors are represented as 32-bit values. Standard output and standard error lower to fixed multichannel descriptor constants: `sim.stdout_stream` to `32'h8000_0001` and `sim.stderr_stream` to `32'h8000_0002`.

`sim.plusargs.test` lowers to an SV initial block using `$test$plusargs`, with a register that is read back as the result. `sim.plusargs.value` lowers to SV logic around `$value$plusargs`, including synthesis guards and dummy assignments to avoid undriven warnings.

`sim.triggered` lowers to an `sv.always` region on the positive edge of the converted clock. If it has a condition, the body is placed inside an `sv.if`. The lowering also uses synthesis guards where needed.

`sim.func.dpi` declarations lower to SV DPI import declarations and associated emitted fragments with include guards. `sim.func.dpi.call` lowers to procedural SV function calls. Clocked calls go into positive-edge always blocks; unclocked calls go into `always_comb`. Enable operands become SV if conditions, and disabled unclocked results are assigned X values.

Formatted print lowering builds SV format strings and arguments, lowers procedural printing to file writes, and cleans up dead formatting operations afterward. `sim.flush` lowers to `sv.fflush`. Simulation-control ops lower to `sv.finish`, `sv.fatal`, or `sv.stop` variants.

## Choose a model for outstanding requests

Suppose replies carry a transaction ID. For strictly ordered replies
a queue works: push each expected answer, then compare the next
response to the front. If reply 41 may precede reply 40, that
checker will reject a valid execution. Use an associative array
keyed by ID instead.

Start with `sim.assoc_array.empty` and pass the **result** of each
`sim.assoc_array.set` to the next step. Updates return new values;
they do not mutate earlier SSA values. On a reply, check
`sim.assoc_array.exists` before `sim.assoc_array.get`, compare the
answer, then `sim.assoc_array.delete` the entry. An unknown ID now
signals a duplicate or unexpected response. A nonzero
`sim.assoc_array.size` at the end exposes missing replies.

The remaining collection operations support comparison and traversal.
For text processing, `sim.string.cmp` answers a Boolean question,
whereas `sim.string.compare` returns an integer ordering result.
For memory initialization, `sim.sv.readmem` returns an updated memory;
addresses absent from the file retain their input contents. These
are simulator models. Check the chosen backend's supported subset
before assuming every one has a SystemVerilog lowering.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Sim/Sim.td)
- [Moving a print into a clocked process](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Sim/proceduralize-sim.mlir)
- [Guarded trigger conversion](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/SimToSV/triggered.mlir)
- [Widths, escapes and format specifiers](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/SimToSV/lower-print-formatted-proc-to-sv.mlir)
- [String, queue, associative array and file semantics](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Sim/SimOps.td)
- [What the trigger merger may reorder](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Sim/SimPasses.td)
