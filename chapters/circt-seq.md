# CIRCT `seq` Dialect

At any instant the adder in [ByteStage](../examples/circt/byte-stage.mlir)
has a result. That result can change whenever the input bytes change.
The output of the stage must do something more selective: keep its
previous value until the next permitted clock edge. There is no way
to recover the previous value from the current inputs alone. That is
the boundary between [combinational logic](circt-comb.md) and state.

The `seq` dialect describes registers, clocks, FIFOs and memories while
the compiler can still recognize their purpose. A FIFO tells a pass
about a queue, its depth and status signals. After conversion the same
behavior might be distributed among registers, pointer arithmetic,
memory ports and assertions. Keep the higher-level operation while
you are choosing an implementation or checking its latency.

## Read a register as a recurrence

This is the **second** module in [byte-stage.mlir](../examples/circt/byte-stage.mlir).
Use the full file with `circt-opt`. If you paste just this excerpt,
the instance has no definition for `@SatAdd`. The [first module](circt-comb.md#build-an-unsigned-saturating-adder)
provides that combinational adder.

```mlir
hw.module @ByteStage(in %clk : !seq.clock, in %rst : i1,
                     in %enable : i1, in %left : i8, in %right : i8,
                     out value : i8) {
  %sum = hw.instance "adder" @SatAdd(a: %left: i8, b: %right: i8) -> (sum: i8)
  %zero = hw.constant 0 : i8
  %q = seq.compreg.ce %sum, %clk, %enable reset %rst, %zero : i8
  hw.output %q : i8
}
```

Call the value just before a rising edge `old` and the value visible
after the update `new`. For the synchronous reset implementation we
will generate, the entire behavior is:

| Reset | Enable | `new` |
|:---:|:---:|:---|
| 1 | either | 0 |
| 0 | 1 | Current saturated sum |
| 0 | 0 | `old` |

The last row is easy to lose when translating a software conditional.
A disabled register holds its state. It does not produce zero, and the
adder feeding it need not stop switching. The first row gives reset
priority even when the clock enable is false. Test **both** combinations
of reset and enable. A design with reset accidentally inside the enable
condition can pass a test that only ever resets with enable high.

## Remove the enable, keep the state

```bash
circt-opt examples/circt/byte-stage.mlir --lower-seq-compreg-ce
```

The essential change, with shorter value names, is:

```mlir
%next = comb.mux %enable, %sum, %q : i8
%q = seq.compreg %next, %clk reset %rst, %zero : i8
```

The register now captures on every rising edge. When disabled it
recaptures its own previous output. Read the loop around the two
operations carefully. `%q` feeds the mux; the mux feeds the register's
input. In an `hw.module` graph region that reference can appear before
the textual definition. The register separates two instants in time,
so this is not a combinational loop.

For a concrete trace, begin with `%q = 255`. Change the inputs to 2
and 3 while enable is low. The adder now produces 5, the mux selects
255, and the next edge leaves `%q` at 255. Raise enable and the following
edge stores 5. No new clock was generated. Folding an enable into data
selection is different from gating the clock itself.

Now run `circt-opt examples/circt/byte-stage.mlir --lower-seq-to-sv`
on the original file. The example becomes a variable and a clocked
block with reset and enable behavior. The [SV chapter](circt-sv.md)
follows the update into emitted HDL. A technology-specific flow might
prefer to recognize the original `seq.compreg.ce` and use a native
enable pin instead.

## Type Inventory

The `seq` dialect defines four types.

`!seq.clock` is a dedicated type for clock-carrying values. It prevents a clock from being confused with an arbitrary `i1` signal during the stages where clock semantics matter. Cast operations convert between `i1` and `!seq.clock` when needed.

`!seq.hlmem<...>` is a high-level multidimensional memory type. It has a static shape and an element type. Address types are derived from the memory dimensions, so each address operand has the bit width needed to index its dimension.

`!seq.firmem<depth x width>` is a FIRRTL-flavored memory type. It stores memory parameters needed by FIRRTL-style ports and lowering, including depth, data width, and optionally mask width.

`!seq.immutable<T>` wraps a value that is immutable after initialization. It is used with `seq.initial` and register initial values. The wrapper says that a value is produced during initialization and can later be unwrapped or used as an initial register value.

## Attribute Inventory

The dialect defines clock and memory attributes.

`#seq.clock_constant<low>` and `#seq.clock_constant<high>` represent constant clock values. The `seq.const_clock` operation materializes these.

Read-under-write behavior is represented by the enum values `undefined`, `old`, and `new`. Write-under-write behavior is represented by `undefined` and `port_order`. These appear on `seq.firmem` and guide memory generation.

`#seq.firmem.init<filename, isBinary, isInline>` records initialization information for a FIRRTL memory. It models `$readmemh` and `$readmemb` style initialization. The filename identifies the data source, `isBinary` distinguishes binary from hexadecimal interpretation, and `isInline` controls whether initialization is emitted in the memory model or split out into a bound module.

## Operation reference

::: {.op-index dialect="seq"}
:::

The `seq` dialect defines 22 operations.

### Registers and Shift Registers

`seq.compreg` is the core computational register. It captures an input value on the positive edge of a clock and produces the stored data. It may have a reset and reset value, and it may have an immutable initial value. The operation is reset-style agnostic; lowering decides how to implement reset behavior.

`seq.compreg.ce` is a computational register with an explicit clock-enable signal. When the enable is asserted, the input is captured. This form is convenient for mapping to target primitives or later lowering.

`seq.shiftreg` represents a shift register with a fixed number of elements. It shifts its input through a chain of registers when its clock enable is asserted. Optional reset and power-on values apply to the shift elements.

`seq.firreg` is a FIRRTL-flavored register. It preserves behavior expected by FIRRTL lowering, including synchronous or asynchronous reset, preset values, names, and inner symbols. It lowers through specialized FIR register lowering rather than through the generic computational register path.

### High-Level FIFO and Memory

`seq.fifo` is a high-level FIFO. It has input data, read enable, write enable, clock, reset, depth, read latency, and optional almost-full and almost-empty thresholds. It returns output data plus full and empty flags, with optional almost-full and almost-empty flags.

`seq.hlmem` allocates a high-level memory. It produces a handle of `!seq.hlmem<...>` and is paired with structural port operations.

`seq.read` is a read port for `seq.hlmem`. It takes a memory handle, one address per memory dimension, an optional read-enable signal, and a latency attribute. It returns the read data.

`seq.write` is a write port for `seq.hlmem`. It takes a memory handle, addresses, input data, write enable, and latency. It has no result because it updates memory state.

### FIRRTL-Flavored Memories

`seq.firmem` declares a FIRRTL-flavored memory. It records read latency, write latency, read-under-write behavior, write-under-write behavior, optional name, optional inner symbol, optional initialization attribute, optional prefix, and optional output file. Its result is a `!seq.firmem` memory handle.

`seq.firmem.read_port` reads from a `seq.firmem`. It takes the memory, address, clock, and optional enable. If the enable is omitted, it behaves like a constant true enable.

`seq.firmem.write_port` writes to a `seq.firmem`. It takes the memory, address, clock, optional enable, data, and optional mask. A mask is only valid if the memory type specifies a mask width.

`seq.firmem.read_write_port` is a combined read/write port. Its mode operand selects read or write behavior. It also supports optional enable and optional mask.

### Clock Operations

`seq.const_clock` produces a constant clock value, either low or high.

`seq.to_clock` casts an `i1` wire value to `!seq.clock`.

`seq.from_clock` casts a `!seq.clock` value back to `i1`.

`seq.clock_gate` safely gates a clock with an enable signal and optional test-enable signal. If enabled, the output follows the input clock. If disabled, the output is held low. The enable is sampled at the rising edge of the input clock.

`seq.clock_mux` selects between two clocks based on an `i1` condition.

`seq.clock_div` produces a clock divided by a power of two.

`seq.clock_inv` inverts a clock.

### Initialization Operations

`seq.initial` produces values of `!seq.immutable<T>`. It contains a single block and is used to build initialization-time values for registers and other stateful constructs.

`seq.yield` terminates a `seq.initial` region and yields the initialized values.

`seq.from_immutable` unwraps an immutable value back to the underlying wire type. During Seq-to-SV lowering, immutable values are mapped into `sv.initial` behavior or register initialization.

## Transformations and conversions

The Seq transform file defines nine passes.

`seq-infer-clock-ports` follows clock conversions backward through module and instance ports. It can promote an input port to `!seq.clock` and restore ordinary bit users with `seq.from_clock`.

`seq-unroll-mem-latency` makes the latency of `seq.firmem` and `seq.hlmem` ports explicit with shift registers. A read address for latency `n` needs `n` cycles of delay; a write port that already takes one cycle needs `n - 1` more.

`lower-seq-compreg-ce` rewrites `seq.compreg.ce` into `seq.compreg` by folding the clock enable into the next-state value:

```text
next := mux(clock_enable, next, current)
```

`lower-seq-shiftreg` lowers `seq.shiftreg` into a chain of `seq.compreg.ce` operations. This is a conservative fallback lowering; target-specific flows may replace shift registers with device primitives instead.

`lower-seq-fifo` lowers `seq.fifo` into registers, a high-level memory, combinational pointer/count logic, and verification assertions. It creates read and write pointers, count state, full/empty flags, optional almost-full/empty flags, and protocol assertions for invalid reads or writes.

`lower-seq-hlmem` lowers `seq.hlmem`, `seq.read`, and `seq.write` to a simple behavioral SystemVerilog memory implementation. The fallback supports unidimensional memories and handles read latency by registering addresses or read data as needed.

`externalize-clock-gate` replaces `seq.clock_gate` operations with instances of an external clock-gate module. Options control the external module name, port names, test-enable port name, and instance name. This is useful when a technology library provides the real clock-gating cell.

`hw-memory-sim` turns generated FIRRTL memory modules into simulation models. It can add read-enable behavior, randomization code, `$readmemh` or `$readmemb` style initialization, mux pragmas, macro-replacement preparation, and synthesis workarounds.

`seq-reg-of-vec-to-mem` recognizes register arrays that behave like memories and rewrites them to `seq.firmem` with read and write ports. It looks for patterns built from array reads, array injects, mux-controlled updates, and a shared clock.

There are also two direct Seq conversion passes.

`lower-seq-to-sv` lowers the remaining Seq dialect to SystemVerilog-oriented IR. It maps `!seq.clock` to `i1`, lowers `seq.compreg` and `seq.compreg.ce` to a variable such as `sv.var` plus `sv.alwaysff` or `sv.always`, lowers clock gates/inverters/muxes/dividers, lowers constant clocks, lowers immutable initialization into `sv.initial`, and invokes FIR memory/register lowering utilities. Options control register randomization, memory randomization, separate always blocks, and use of `always_ff`.

`lower-seq-firmem` lowers `seq.firmem` memories to instances of generated HW modules. It groups memories by configuration, creates `hw.module.generated` declarations with a FIRRTL memory schema, and replaces memory declarations and ports with module instances.

Seq also participates in broader conversions. `lower-firrtl-to-hw` creates `seq.firreg`, `seq.firmem`, FIR memory ports, and clock operations from FIRRTL constructs. FSM lowering creates `seq.compreg` state and variable registers. Calyx, Handshake, DC, Pipeline, and LTL lowering use Seq for registers, memories, and clocks. Verification and export paths such as HW-to-BTOR2, HW-to-SMT, AIGER export/import, Arc lowering, and Sim-to-SV either consume Seq operations or legalize clock casts around them.

## Recognize a clock at a module boundary

A frontend might temporarily give both a clock and an ordinary bit
the type `i1`. In [clock-port.mlir](../examples/circt/clock-port.mlir)
one input serves two purposes: it clocks a register and its current
level is also exposed as data.

```mlir
hw.module @Capture(in %c : i1, in %d : i8, out q : i8, out level : i1) {
  %clock = seq.to_clock %c
  %reg = seq.compreg %d, %clock : i8
  hw.output %reg, %c : i8, i1
}
```

```bash
circt-opt examples/circt/clock-port.mlir --seq-infer-clock-ports
```

The input `%c` now has type `!seq.clock` and goes directly to
`seq.compreg`. A `seq.from_clock` supplies the `i1` output `level`.
The clock has not acquired another edge or a cycle of latency. The
compiler has made the two uses explicit. Check external interfaces
before applying a pass that can promote public port types.

Latency changes are a separate question. If a memory has read latency
two and you present address 7 at cycle 10, label the expected result
as belonging to cycle 12. Change the address to 8 at cycle 11. A
test that never changes the address cannot distinguish latency one
from latency two. This is the memory analogue of testing a disabled
register with new input data.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Seq/Seq.td)
- [Sequencing passes, clock inference and latency options](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Seq/SeqPasses.td)
- [Enable converted to feedback](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Seq/lower-compreg-ce.mlir)
- [Clock and data uses of the same signal](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Seq/infer-clock-ports.mlir)
- [Making port latencies explicit](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Seq/unroll-memory-latencies.mlir)
- [Register lowering into SV](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/SeqToSV/compreg.mlir)
