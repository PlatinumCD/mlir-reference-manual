# CIRCT `systemc` Dialect

A wire connects an input to an output. In a diagram you can draw
the entire design with one line. In a C++ simulator you still need
answers to three questions: **where does the input live, when does
the model run, and when can another process see the output?**

SystemC is a C++ library for modeling concurrent systems. The
`systemc` dialect represents its modules, channels and processes
before a translator writes C++. Use it when the deliverable is a
model that participates in a SystemC simulation, perhaps alongside a
processor model or a transaction-level testbench. For RTL to feed
a Verilog tool, follow the [SV](circt-sv.md) path instead.

## Turn one wire into a process

[relay.mlir](../examples/circt/relay.mlir) has no clock, no arithmetic
and no internal state. Its only job is to forward one byte.

```mlir
hw.module @Relay(in %source: i8, out target: i8) {
  hw.output %source : i8
}
```

```bash
circt-opt examples/circt/relay.mlir --convert-hw-to-systemc \
  --canonicalize -o relay-sc.mlir
circt-translate relay-sc.mlir --export-systemc -o Relay.h
```

Read the two outputs side by side. In `relay-sc.mlir` the input has
become `!systemc.in<!systemc.uint<8>>`. The outer type names a port.
The inner type names the value that travels through it. An
eight-bit value cannot tell you which other processes to wake when
it changes. A channel bound to a port can.

In `Relay.h` the essential code is:

```cpp
SC_CTOR(Relay) {
  SC_METHOD(innerLogic);
  sensitive << source;
}

void innerLogic() {
  target.write(source.read());
}
```

The constructor **registers** the method. Calling the constructor
does not mean “compute the answer forever.” The simulation kernel
invokes the method at initialization and again when the input changes.
The sensitivity list is part of the behavior. Leave `source` off it
and the initial output might look right while later changes do
nothing.

## Inspect a signal before and after simulation

The [C++ harness](../examples/circt/relay-test.cpp) binds separate
`sc_signal<sc_uint<8>>` channels to the two ports. It writes an input,
reads the output immediately, lets the kernel run and reads again.
With a SystemC development library built for C++17 on the normal
include and library paths:

```bash
c++ -std=c++17 -I. examples/circt/relay-test.cpp -lsystemc -o relay-test
./relay-test
```

```text
drive 42, before 0, after 42
drive 7, before 42, after 7
drive 255, before 7, after 255
```

On the second line, the harness has asked for 7 but the most recent
visible output is still 42. The input channel must update, the
sensitive process must run, and its output write must take effect.
The kernel can perform these rounds of evaluation and update,
called **delta cycles**, at the same simulated time.

The harness runs `sc_start(1, SC_NS)` between observations. That is a
convenient interval for the model to settle, **not** a one-nanosecond
propagation delay in the source circuit. There is still no register.
Inserting one to explain the old value would change the circuit to
fit a misunderstanding of the simulator.

## Core concepts

### Modules

`systemc.module` models a SystemC `SC_MODULE`. Its arguments are ports, such as
`!systemc.in<T>`, `!systemc.out<T>`, and `!systemc.inout<T>`. Internally, those
ports are emitted as fields of the generated C++ struct.

The body of a `systemc.module` is a graph region. It can contain signals,
submodule instance declarations, a constructor, member functions, and C++ helper
state. The operation is also a symbol, so other operations can refer to it by
name.

### Ports, Signals, and Channels

The type family is central to the dialect:

| Type | SystemC meaning |
| --- | --- |
| `!systemc.in<T>` | `sc_in<T>` input port. |
| `!systemc.out<T>` | `sc_out<T>` output port. |
| `!systemc.inout<T>` | `sc_inout<T>` bidirectional port. |
| `!systemc.signal<T>` | `sc_signal<T>` channel. |
| `!systemc.module<...>` | Handle for a module instance. |

`systemc.signal` declares an internal `sc_signal<T>`. `systemc.signal.read`
reads from an input, inout port, or signal. `systemc.signal.write` writes to an
output, inout port, or signal. These operations preserve the direction rules
of this representation: for example, reading from an output port or writing
to an input port is invalid.

### Processes and Constructors

`systemc.ctor` models the `SC_CTOR` block of a module. It is where the compiler
registers processes and binds submodule ports.

`systemc.method` models `SC_METHOD`. `systemc.thread` models `SC_THREAD`.
Both refer to a `systemc.func`, which is a module-internal C++ member function
with no arguments and no return values. `systemc.sensitive` records the static
sensitivity list for the most recently created process in the constructor.

This is the SystemC version of saying: "run this member function as a process,
and wake it when these channels change."

### Instances

`systemc.instance.decl` declares a submodule instance by value inside a parent
module. Its result type is a `!systemc.module<...>` handle that records the
referenced module name and port list.

`systemc.instance.bind_port` appears in the constructor. It binds a named port
of the instance to a channel in the surrounding module. The channel can be a
module port or a `systemc.signal`, as long as direction and base type rules
match.

The `convert-hw-to-systemc` pass uses this structure when lowering `hw.instance`
operations. It creates an instance declaration, creates intermediate signals
when needed, and emits bind operations in the constructor.

### SystemC Data Types

The dialect supports common SystemC integer, bit-vector, and logic types:

| Type | Meaning |
| --- | --- |
| `!systemc.logic` | `sc_logic`, a four-state single-bit value. |
| `!systemc.int_base` | Dynamic-width `sc_int_base`. |
| `!systemc.int<W>` | Fixed-width `sc_int<W>`. |
| `!systemc.uint_base` | Dynamic-width `sc_uint_base`. |
| `!systemc.uint<W>` | Fixed-width `sc_uint<W>`. |
| `!systemc.signed` | Dynamic-width `sc_signed`. |
| `!systemc.bigint<W>` | Fixed-width `sc_bigint<W>`. |
| `!systemc.unsigned` | Dynamic-width `sc_unsigned`. |
| `!systemc.biguint<W>` | Fixed-width `sc_biguint<W>`. |
| `!systemc.bv_base` | Dynamic-width `sc_bv_base`. |
| `!systemc.bv<W>` | Fixed-width `sc_bv<W>`. |
| `!systemc.lv_base` | Dynamic-width `sc_lv_base`. |
| `!systemc.lv<W>` | Fixed-width `sc_lv<W>`. |

`systemc.convert` converts between supported SystemC integer/vector/logic types
and MLIR integer types where appropriate. This matters because hardware IR often
uses MLIR integers, while SystemC output often wants `sc_uint<W>`,
`sc_biguint<W>`, `sc_bv<W>`, or similar C++ library types.

### C++ Helper Operations

The dialect also includes operations under the `systemc.cpp.*` namespace. These
model C++ constructs that are useful for generated SystemC:

`systemc.cpp.variable` declares a C++ variable. `systemc.cpp.assign` assigns one
value to another. `systemc.cpp.new` and `systemc.cpp.delete` model heap
allocation and deallocation. `systemc.cpp.member_access` models `.` and `->`.
`systemc.cpp.func`, `systemc.cpp.call`, `systemc.cpp.call_indirect`, and
`systemc.cpp.return` model free or helper functions.

These are not general-purpose C++ semantics for every possible program. They
are the subset CIRCT needs to represent generated SystemC and interop code in a
structured way.

### Verilated Interop

`systemc.interop.verilated` instantiates a Verilated module represented by a
CIRCT `hw.module`, usually an external module. The
`systemc-lower-instance-interop` pass lowers this operation into the `interop`
dialect plus SystemC/C++ helper operations. The lowering allocates a pointer to
the Verilated C++ object, constructs it with `systemc.cpp.new`, writes inputs
through member accesses, calls `eval`, reads output members, and eventually
deletes the object.

This is useful when a SystemC-facing flow needs to connect to a model produced
by Verilator.

## Operation reference

::: {.op-index dialect="systemc"}
:::

## Transformations and conversions

| Name | Kind | Role |
| --- | --- | --- |
| `convert-hw-to-systemc` | Conversion pass | Converts `hw.module` IR into `systemc.module` IR and adds `emitc.include <"systemc.h">`. |
| `systemc-lower-instance-interop` | Dialect pass | Lowers `systemc.interop.verilated` into `interop`, EmitC, and SystemC/C++ helper operations. |
| `canonicalize` | Generic MLIR cleanup | Uses local folding/canonicalization hooks such as `systemc.convert` folding and `systemc.sensitive` cleanup. |
| `export-systemc` | Translation target | Emits one SystemC/C++ output stream from structured SystemC IR. |
| `export-split-systemc` | Translation target | Emits split SystemC/C++ output into a directory. |

The first three are compiler passes. The last two are translation targets
registered for `circt-translate`; they print final source code rather than
rewrite IR.

## Conversion from HW

`convert-hw-to-systemc` is the main path into this dialect. It translates each
`hw.module` into a `systemc.module`, converts HW ports into SystemC port types,
and preserves module visibility. It creates a `systemc.func` named like an
internal logic function and moves the hardware module body into that function.
It then registers the function in `systemc.ctor` with `systemc.method`.

For combinational input logic, the pass reads input ports with
`systemc.signal.read`, converts SystemC values back to the types expected by the
logic, runs the original logic, converts results to SystemC-friendly types, and
writes output ports with `systemc.signal.write`.

For instances, the pass lowers `hw.instance` to `systemc.instance.decl` plus
`systemc.instance.bind_port` operations. Intermediate `systemc.signal` channels
are introduced where needed so the parent module can connect instance inputs
and outputs in a SystemC-compatible way.

The current implementation has practical limits. The source code rejects
parameterized modules and HW inout arguments in this conversion path. That does
not mean the dialect itself can never represent inout ports; it means this
particular HW-to-SystemC pass only supports a subset of HW input/output shapes.

## Export to Text

Once IR is in the `systemc` dialect, `circt-translate --export-systemc` can
print source code. The exporter maps:

| IR construct | Emitted construct |
| --- | --- |
| `systemc.module` | `SC_MODULE(name) { ... }` |
| `!systemc.in<T>` | `sc_in<T>` |
| `!systemc.out<T>` | `sc_out<T>` |
| `!systemc.inout<T>` | `sc_inout<T>` |
| `!systemc.signal<T>` | `sc_signal<T>` |
| `systemc.ctor` | `SC_CTOR(name) { ... }` |
| `systemc.method` | `SC_METHOD(func)` |
| `systemc.thread` | `SC_THREAD(func)` |
| `systemc.sensitive` | `sensitive << ...` |
| `systemc.signal.read` | `.read()` or equivalent value access. |
| `systemc.signal.write` | `.write(...)`. |

This is why the dialect carries operations that look like C++ constructs: the
final output is C++ with SystemC library calls and macros.

## Locate a stale output

If a generated model behaves correctly only on the first input, work
backwards from the two reads in this experiment:

1. Did the harness run the kernel between the write and the
   observation? An immediate C++ read is not a settled observation.
2. Is the driving process sensitive to every input it actually
   reads? Inspect `systemc.sensitive` and the emitted constructor.
3. Are the ports bound to the intended channels? Two channels with
   the same payload type need not carry the same transaction.
4. Did conversion or export fail before producing the updated
   header? Inspect the intermediate file and rebuild the harness.

For an exercise, remove `sensitive << source;` from a scratch copy of
the generated header and rebuild. The first drive can be picked up
during initialization, but the input change to 7 no longer schedules
the method. The harness checks each result and exits with an error.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SystemC/SystemC.td)
- [Port widths, processes and instances](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/HWToSystemC/structure.mlir)
- [Unsupported inputs to the conversion](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/HWToSystemC/errors.mlir)
- [Generated C++ structure](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Target/ExportSystemC/basic.mlir)
- [Compiling the exported model](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/integration_test/Target/ExportSystemC/basic.mlir)
- [How the process and its sensitivities are built](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Conversion/HWToSystemC/HWToSystemC.cpp)
