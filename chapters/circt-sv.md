# CIRCT `sv` Dialect

When a design reaches a SystemVerilog tool, the difference between
`assign`, `=` and `<=` matters. So do the events that trigger a block,
the distinction between a net and a variable, and the files in which
type declarations appear. Using a generic "write" operation for all of
this would throw away decisions the emitter must respect.

CIRCT's `sv` dialect represents those choices in MLIR. It is particularly
useful **after** choosing an implementation and **before** printing
source text. If you need to preserve the meaning of an input SystemVerilog
program while analyzing its expressions and processes, start instead
with [Moore](circt-moore.md). If your design only needs an adder or a
register, start with [Comb](circt-comb.md) or [Seq](circt-seq.md).
Introducing output syntax too early can make a simple hardware pattern
harder to recognize.

## Trace one assignment into SystemVerilog

Lower the register in [byte-stage.mlir](../examples/circt/byte-stage.mlir):

```bash
circt-opt examples/circt/byte-stage.mlir --lower-seq-to-sv
```

The interesting part of the second module looks like this, with short
names and the surrounding ports omitted:

```mlir
%q = sv.var : !sv.var<i8>
%value = sv.read_inout %q : !sv.var<i8>
sv.alwaysff(posedge %clk) {
  sv.if %enable {
    sv.passign %q, %sum : !sv.var<i8>, i8
  }
}(syncreset : posedge %rst) {
  sv.passign %q, %zero : !sv.var<i8>, i8
}
hw.output %value : i8
```

There are two SSA results of interest. `%q` denotes the assignable
**variable**. `%value` denotes the eight bits read from it. A procedural
assignment needs the first. The module output needs the second. A new
assignment to the variable does not redefine an SSA value in the MLIR
sense.

The clocked block has a normal region and a reset region. To see their
priorities in the output language, emit the original design:

```bash
firtool examples/circt/byte-stage.mlir --format=mlir --verilog \
  --strip-debug-info --lowering-options=svVarDeclStyle=logic -o ByteStage.sv
```

Here is the relevant behavior, with the adder's output renamed `sum`:

```systemverilog
logic [7:0] q;
always_ff @(posedge clk) begin
  if (rst)
    q <= 8'h0;
  else if (enable)
    q <= sum;
end
assign value = q;
```

Only the clock is in the event control. Changing reset in the middle of a
cycle does not by itself run this block. At the rising edge the reset
branch takes priority over the enable. When neither is active no update
is scheduled and the variable keeps its value. The final continuous
assignment connects the output to the variable; it does not add a second
register.

### Why a blocking assignment is different

Consider two statements in **one** clocked process with prior values
`a = 7` and `b = 3` and an input of 9. With `a <= input_data; b <= a;`
the right sides are evaluated before the scheduled updates take effect.
After the updates, `a = 9` and `b = 7`. With `a = input_data; b = a;`
the first assignment is visible to the next statement and both become
9. Substituting `sv.bpassign` for `sv.passign` can change behavior even
when types and variable names are identical.

## Types and attributes

`!sv.net<T>` and `!sv.var<T>` describe handles to nets and variables. Some operations still work with `!hw.inout<T>`; check the declaration and the assignment together. `!sv.string` represents SystemVerilog strings and `!sv.open_uarray<T>` represents an unpacked open array, particularly for DPI arguments.

SV-specific attributes include `sv.macro.ident` for macro identifiers and
`sv.attribute` for Verilog attributes. The latter represents SystemVerilog
attribute syntax attached to declarations, statements, or expressions. These
attributes are output metadata for downstream tools; they are not a universal
optimization barrier, so users should not assume every attribute survives every
transformation unless the relevant pass preserves it.

## Operation reference

::: {.op-index dialect="sv"}
:::

The 98 operations are grouped by their role in the emitted design. Two similarly named constructs need not generate the same files: `sv.package` emits a package of type declarations, whereas `sv.package.extern` describes declarations supplied elsewhere. Both support nested references such as `@Types::@Word`.

Declarations and named references:
`sv.wire`, `sv.var`, `sv.reg`, `sv.logic`, `sv.xmr`, `sv.xmr.ref`,
`sv.read_inout`, `sv.indexed_part_select`, `sv.indexed_part_select_inout`,
`sv.array_index_inout`, and `sv.struct_field_inout`.

Expressions and constants:
`sv.system`, `sv.verbatim.expr`, `sv.verbatim.expr.se`,
`sv.macro.ref.expr`, `sv.macro.ref.expr.se`, `sv.constantX`,
`sv.constantZ`, `sv.constantStr`, `sv.concat_str`, `sv.sformatf`, `sv.localparam`,
`sv.system.sampled`, `sv.system.time`, `sv.system.stime`,
`sv.unpacked_array_create`, and `sv.unpacked_open_array_cast`.

Generate blocks and interfaces:
`sv.generate`, `sv.generate.case`, `sv.generate.for`, `sv.interface`,
`sv.interface.signal`, `sv.interface.modport`, `sv.interface.instance`,
`sv.modport.get`, `sv.interface.signal.assign`,
`sv.interface.signal.read`, and `sv.bind.interface`.

Statements, regions, and procedural structure:
`sv.ordered`, `sv.ifdef`, `sv.ifdef.procedural`, `sv.if`, `sv.always`,
`sv.alwayscomb`, `sv.alwaysff`, `sv.initial`, `sv.case`, `sv.assign`, `sv.var_assign`,
`sv.bpassign`, `sv.passign`, `sv.force`, `sv.release`, `sv.alias`,
`sv.write`, `sv.fwrite`, `sv.fflush`, `sv.fclose`, `sv.verbatim`,
`sv.macro.ref`, `sv.bind`, `sv.exit`, `sv.nonstandard.deposit`,
`sv.readmem`, `sv.for`, `sv.macro.error`, `sv.macro.decl`,
`sv.macro.def`, `sv.include`, `sv.func.dpi.import`, `sv.func`,
`sv.func.call.procedural`, `sv.func.call`, `sv.return`, and
`sv.reserve_names`.

Diagnostics and simulation termination:
`sv.info`, `sv.info.procedural`, `sv.warning`, `sv.warning.procedural`,
`sv.error`, `sv.error.procedural`, `sv.fatal`, `sv.fatal.procedural`,
`sv.finish` and `sv.stop`. A diagnostic in a procedural region runs when control reaches that statement. Do not confuse it with an elaboration-time diagnostic.

Verbatim source and module emission:
`sv.verbatim.source` and `sv.verbatim.module`.

Verification:
`sv.assert`, `sv.assume`, `sv.cover`, `sv.assert.concurrent`,
`sv.assume.concurrent`, `sv.cover.concurrent`, `sv.assert_property`,
`sv.assume_property`, and `sv.cover_property`.

## How to Think About the Operation Groups

The declaration operations are about naming and connecting values in a way that
matches SystemVerilog. `sv.wire` declares a net, while `sv.reg` and `sv.logic`
declare variable-style storage targets. The inout operations provide the bridge
between value-typed hardware IR and assignable SystemVerilog lvalues.

The expression operations are mostly escape hatches or SystemVerilog-specific
values. `sv.system` calls a system function. `sv.verbatim.expr` and
`sv.verbatim.expr.se` emit textual expressions with operand substitution, with
the `.se` form indicating possible side effects. `sv.macro.ref.expr` and
`sv.macro.ref.expr.se` do the same for macro references. `sv.constantX` and
`sv.constantZ` represent unknown and high-impedance constants that are native to
Verilog semantics but not ordinary two-state hardware integers.

The statement operations model the behavioral surface of SystemVerilog:
conditional blocks, procedural regions, assignments, force/release, file I/O,
macros, includes, and function bodies. `sv.assign` is a continuous assignment. `sv.var_assign` is a continuous assignment to a single-driver variable at module scope.
`sv.bpassign` is a blocking procedural assignment. `sv.passign` is a
nonblocking procedural assignment.

The generate and interface operations model elaboration-time SystemVerilog
features. `sv.generate`, `sv.generate.case`, and `sv.generate.for` express
generate constructs. The interface operations define interfaces, signals,
modports, instances, and signal reads or assignments.

The verification operations are SystemVerilog assertion forms. Immediate
assertions, assumptions, and covers use `sv.assert`, `sv.assume`, and
`sv.cover`. Concurrent forms use the `.concurrent` operations. Property forms
such as `sv.assert_property` work with `ltl` properties and optional clocking
or disable conditions.

## Transformations

The SV pass file defines nine named passes.

| Pass | What it does |
| --- | --- |
| `hw-cleanup` | Cleans HW/SV module bodies, including merging compatible `sv.alwaysff`, `sv.always`, and `sv.ifdef` regions. |
| `hw-legalize-modules` | Lowers away SV, Comb, and HW features unsupported by selected lowering options, often late before emission. |
| `prettify-verilog` | Improves the quality and readability of `ExportVerilog` output. |
| `hw-stub-external-modules` | Turns external HW modules into empty module bodies for linting and missing-file avoidance. |
| `hw-generator-callout` | Calls an external generator for generated HW modules. |
| `sv-trace-iverilog` | Adds tracing instrumentation for Icarus Verilog simulation. |
| `hw-export-module-hierarchy` | Emits module and instance hierarchy information as `sv.verbatim` output files. |
| `hw-eliminate-inout-ports` | Rewrites inout port usage into explicit input and output ports. |
| `sv-mask-non-synthesizable` | Deletes or wraps non-synthesizable assertion-style SV ops with an `ifdef` macro such as `SYNTHESIS`. |

These passes are a mixture of cleanup, compatibility, simulation support, and
emission preparation. Several have `hw-` names because SV is usually embedded
inside `hw.module` bodies rather than used as a standalone program dialect.

## Conversions and Emission

Several conversion passes produce or consume SV dialect operations.

| Pass | Direction |
| --- | --- |
| `lower-probe-to-sv` | Turns read-only probe handles into SystemVerilog cross-module references. |
| `lower-hw-to-sv` | Converts selected HW constructs into SV operations. |
| `lower-verif-to-sv` | Converts Verif operations into SV assertion operations. |
| `lower-seq-to-sv` | Lowers sequential operations into SV constructs such as always blocks and assignments. |
| `lower-sim-to-sv` | Lowers simulator-specific `sim` operations to SV. |
| `convert-fsm-to-sv` | Converts FSM IR into SV and HW. |

The final output path is `export-verilog` or `export-split-verilog`, which
prints the hardware design as SystemVerilog. `prepare-for-emission` and related
export preparation passes may also affect SV output. Conceptually, the flow is:
semantic hardware dialects are lowered into HW/SV structure, SV cleanup and
legalization passes prepare the result, and ExportVerilog prints it.

## Verify an output-style change

Change just `svVarDeclStyle=logic` to `svVarDeclStyle=reg` and emit
a second file. Compare the declarations and rerun the same testbench.

```bash
firtool examples/circt/byte-stage.mlir --format=mlir --verilog \
  --strip-debug-info --lowering-options=svVarDeclStyle=reg -o alternate.sv
iverilog -g2012 -s tb -o alternate-sim alternate.sv examples/circt/byte-stage-tb.sv
vvp alternate-sim
```

For this circuit the variable declaration changes to `reg [7:0] q;`.
Both versions keep `always_ff` and the same nonblocking assignments;
both pass the reset, hold, capture and 65,536 numerical tests. This
option is a spelling choice for the generated variable, not a request
to infer another register or to remove all SystemVerilog constructs.

A practical emission review has three separate checks. Verify the IR
after lowering, compile the **emitted** files with the intended consumer,
and run stimulus that would distinguish the behaviors you care about.
An IR verifier cannot tell you whether another tool accepts a particular
declaration style. A syntax check cannot tell you whether a register
samples the previous value or the updated value.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SV/SV.td)
- [Nets, variables, strings and open arrays](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SV/SVTypes.td)
- [Continuous, blocking and nonblocking assignment operations](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SV/SVStatements.td#L429)
- [Emitted and externally supplied type packages](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SV/SVTypeDecl.td)
- [Preparation, cleanup and simulation passes](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/SV/SVPasses.td)
- [Registers lowered into SystemVerilog operations](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Conversion/SeqToSV/compreg.mlir)
