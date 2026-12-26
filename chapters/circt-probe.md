# CIRCT `probe` Dialect

The waveform shows a wrong comparison result. You want to inspect
which bits differed inside a child module. You could add a normal
output and thread it through every enclosing module. But that changes
the interface of the generated hardware just to answer a debugging
question.

A probe gives an observer **read-only access to a value**. At the IR
level the child exposes a handle, `!probe.ref<T>`. The parent can read
it to get a `T`. A backend can implement the observation with a
hierarchical reference instead of adding a data port to the emitted
child. A probe is neither a sample stored at a particular time nor
a pointer through which the observer can write.

## Keep three kinds of access separate

| Need | Representation |
|:--|:--|
| Another component depends on these bits as part of its ordinary interface. | A normal [HW](circt-hw.md) port carrying `T`. |
| A debugger should show a source variable and its fields. | [Debug metadata](circt-dbg.md), such as `dbg.variable`. |
| A monitor in the model needs to read an internal value across a module boundary. | `probe.send`, a handle and `probe.read`. |

## Observe an expression

In [observe.mlir](../examples/circt/observe.mlir) the child computes
a difference mask. Its parent is a test wrapper. The wrapper
deliberately exposes the observation as an ordinary output so we can
test it from a small simulator.

```mlir
hw.module private @Compare(in %x: i8, in %y: i8, out diff: !probe.ref<i8>) {
  %d = comb.xor %x, %y : i8
  %p = probe.send %d : i8
  hw.output %p : !probe.ref<i8>
}

hw.module @Observe(in %a: i8, in %b: i8, out mask: i8) {
  %p = hw.instance "unit" @Compare(x: %a: i8, y: %b: i8)
      -> (diff: !probe.ref<i8>)
  %value = probe.read %p : <i8>
  hw.output %value : i8
}
```

Follow the types. The exclusive OR produces an `i8`. `probe.send`
takes that value and produces a reference, so the child result and
the corresponding instance result are both `!probe.ref<i8>`. Only
`probe.read` produces the ordinary byte that the wrapper returns.
The angle brackets after `probe.read` are part of its assembly
syntax. There is no clock operand.

```bash
circt-opt examples/circt/observe.mlir --lower-probe-to-sv -o paths.mlir
firtool paths.mlir --format=mlir --verilog --strip-debug-info -o Observe.sv
```

Find four changes in `paths.mlir`:

1. The private `Compare` module no longer has an output port for
   `diff`. The instance has no corresponding result either.
2. An `hw.wire` with an inner symbol gives the XOR expression
   something the generated path can name.
3. An `hw.hierpath` records the instance `@Observe::@unit` and the
   wire inside `@Compare`. A different instance of the same
   definition would give a different observation.
4. `sv.xmr.ref` forms a cross-module reference and `sv.read_inout`
   reads it. That backend representation does not make the original
   probe writable.

The key lines in the emitted file are in **different modules**:

```systemverilog
// Inside Compare
wire [7:0] probe = x ^ y;

// Inside Observe
assign mask = Observe.unit.probe;
```

A testbench that guessed the name `probe` in advance would be
fragile. Here the compiler selects the target and emits the
reference together. The generated spelling can change while the
observation stays correct. Use this route with a backend that
supports hierarchical reads, not as a portable replacement for a
functional hardware interface.

## Check that a read follows changes

```bash
iverilog -g2012 -s tb -o probe-sim Observe.sv examples/circt/observe-tb.sv
vvp probe-sim
```

The [testbench](../examples/circt/observe-tb.sv) sets `a = 0x3c`
and `b = 0x35`. In binary, `00111100` and `00110101` differ in
positions 3 and 0, giving `00001001`. It then changes only `b`
to `0x3c`. The mask becomes zero. Expect `PASS: 09 then 00`. No
capture edge or explicit refresh is needed.

## When a probe can disappear

Inside a single module, try this input with
`circt-opt --canonicalize --cse`:

```mlir
hw.module @Same(in %x: i8, out y: i8) {
  %p = probe.send %x : i8
  %v = probe.read %p : <i8>
  hw.output %v : i8
}
```

The entire body simplifies to `hw.output %x : i8`. The handle
protects the **meaning** of an observation, not the existence of
a particular temporary wire. An unused send may also disappear.

## Placement and lowering limits

Keep sends and reads directly in the module body. Pass ordinary
read results, not handles, into procedural regions. A probe
reference is permitted on an HW output, not on an input or inout.
The supported cross-module path goes from an instance's output to
a read in the enclosing module. A general-purpose operation
accepting any type does not automatically know how to forward
observation handles.

For a useful failure, remove `private` from `@Compare`. The
probe-to-SV pass rejects a probe output on a public module; it
cannot silently change that public interface. This pass also
rejects external or generated module probe ports. The dialect can
represent some payloads, such as `!seq.clock`, that this particular
lowering does not accept. Distinguish a malformed observation from
a well-formed one the chosen backend cannot implement.

## Operation reference

::: {.op-index dialect="probe"}
:::

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Probe/Probe.td)
- [Supported observation paths](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/docs/Dialects/Probe.md)
- [Local read and unused send simplifications](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Probe/canonicalization.mlir)
- [Cross-module observation in emitted Verilog](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/ProbeToSV/export-verilog.mlir)
- [Public, external and unsupported payload diagnostics](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/ProbeToSV/errors.mlir)
- [Path construction and port removal](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/lib/Conversion/ProbeToSV/ProbeToSV.cpp)
