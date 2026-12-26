# CIRCT `dbg` Dialect

A source program has a variable named `request` with fields `valid`
and `data`. After compilation, a waveform viewer shows two unrelated
signals, `ok` and `bits`. Both are correct. What was lost is the
information that tells a person how to read them together.

`dbg` describes the source-level view of a circuit. It can group
signals back into a record, label an integer as an enumeration and
place variables in scopes that no longer exist as hardware modules.
This is a different job from storing a file and line number on an
operation. A location can tell you where an addition came from;
it cannot generally tell you which two wires form a request.

## Reassemble a record without adding a port

[tap.mlir](../examples/circt/tap.mlir) forwards an input byte to an
output. The validity flag is deliberately **not** part of the copy
logic. It is present so a debugger can display the complete record.

```mlir
hw.module @Tap(in %ok: i1, in %bits: i8, out copy: i8) {
  %record = dbg.struct {"valid": %ok, "data": %bits} : i1, i8
  dbg.variable "request", %record : !dbg.struct
  hw.output %bits : i8
}
```

There are three layers of names here. `%record` is a local SSA name;
the printer could change it to `%0`. `"request"` is the source name a
debugger should offer. `"valid"` and `"data"` are the names of fields
within it. None of these requires a physical signal named `request`.

```bash
circt-translate examples/circt/tap.mlir --dump-di
circt-translate examples/circt/tap.mlir --emit-hgldd
firtool examples/circt/tap.mlir --format=mlir --verilog --strip-debug-info
```

The first output identifies a variable called `request` in `Tap`
and points to a `dbg.struct` result. The second emits a debugger
description. Find the structure `Tap_request` and match its fields
with the signal names in the expression for `request`. The last
command emits SystemVerilog. The datapath is just
`assign copy = bits;`.

| Question | Where to look | Answer for this model |
|:--|:--|:--|
| What source object exists? | Collected debug information | `Tap.request` |
| How do I display it? | HGLDD field order and operands | `valid` from `ok`, `data` from `bits` |
| What does the circuit compute? | SystemVerilog assignment | `copy` follows `bits` even when `ok` is low |

For `ok = 0` and `bits = 42`, the reconstructed record is
`{valid: 0, data: 42}`. The data field still has a value. A producer
might say the byte has no meaning during that cycle. A debug
description records what was observed; it does not enforce that
protocol. Use [Verif](circt-verif.md) for a property, or
[Sim](circt-sim.md) to print only the accepted transfers.

## Delete the description, keep the behavior

Remove the `dbg.struct` and `dbg.variable` lines in a scratch copy.
The Verilog still forwards the byte. But `--dump-di` now falls back
to the ports `ok`, `bits` and `copy` rather than the source-level
`request`. This is a useful regression test for an optimization:
a functional simulation alone cannot warn you that the debugging
experience has deteriorated.

## Types

`!dbg.scope` is the result of `dbg.scope`. It represents an explicit debug hierarchy level, often an inlined source module or source-language scope.

`!dbg.struct` is the result of `dbg.struct`. It represents a debug aggregate with named fields. The type itself does not precisely encode the field layout; the structure is carried by the operation operands and field names.

`!dbg.array` is the result of `dbg.array`. It represents a debug aggregate with ordered elements. As with structs, the useful structure is in the operation.

`!dbg.value` is the result of `dbg.value`. It wraps another value with source-language metadata such as a type name and constructor parameters.

`!dbg.enum` is the result of `dbg.enum`. It wraps an integer tag with a source-language enum name and variant map.

The important design point is that the debug aggregate types are intentionally lightweight. Consumers reconstruct details by walking debug operations, not by relying on rich type parameters.

## Operation reference

::: {.op-index dialect="dbg"}
:::

### Scopes

`dbg.scope` defines an explicit debug scope.

```mlir
%scope = dbg.scope "bar", "Bar"
%nested = dbg.scope "inner", "InnerModule" scope %scope
```

It takes an instance name, a module name, and an optional parent scope. Operations such as `hw.module` already introduce implicit scopes. `dbg.scope` is for cases where the source hierarchy no longer exists directly in the IR, especially after inlining.

The `scope` operand used by debug operations must be produced locally by a `dbg.scope` operation. It cannot currently be a block argument. This keeps scope resolution simple for the debug-info analysis.

### Variables

`dbg.variable` maps a source-language name to an IR value.

```mlir
dbg.variable "Depth", %c12_i32 : i32
dbg.variable "req", %req : !dbg.struct
dbg.variable "x", %value scope %scope : i42
```

This is the central debug operation. It can represent ports, constants, parameters, local variables, nodes, aliases, registers, or aggregate source values. It has a string name, a value of any type, and an optional scope.

The value may be a normal hardware value, a `!dbg.struct`, a `!dbg.array`, a `!dbg.value`, or a `!dbg.enum`. Consumers use the variable as an anchor when reconstructing what a user should see.

### Metadata Values

`dbg.value` wraps a value with source-language metadata.

```mlir
%v = dbg.value %raw typeName "MyState" : !dbg.enum
dbg.variable "state", %v : !dbg.value
```

It can carry an optional `typeName` string and optional `params` array. The result is a `!dbg.value` wrapper that may be used by `dbg.variable`, `dbg.struct`, or `dbg.array`.

The verifier enforces that surviving users of `dbg.value` are debug-dialect aggregate or variable users. This keeps the wrapper from becoming part of normal hardware computation.

### Enums

`dbg.enum` interprets an integer value as a source-language enum tag.

```mlir
%e = dbg.enum %tag, "MyState", {Idle = 0 : i64, Run = 1 : i64}
    fqn "pkg.MyState" : i2
dbg.variable "state", %e : !dbg.enum
```

It takes the raw integer tag, a source enum type name, a dictionary mapping variant names to integer tags, and an optional fully qualified name. The `fqn` provides a stable key that consumers can use to deduplicate enum type definitions.

The enum is tag-only. The variants map has no place for per-variant payload types. The verifier requires the variants map to be nonempty, requires every value to be an integer attribute, requires signless integer tag values, and rejects duplicate enum tag values.

### Structs

`dbg.struct` builds a named-field debug aggregate.

```mlir
%req = dbg.struct {"data": %data, "valid": %valid, "ready": %ready}
    : i42, i1, i1
dbg.variable "req", %req : !dbg.struct
```

It has variadic field operands and a string array of field names. The verifier requires the number of names and fields to match. It is useful for source structs, bundles, interfaces, classes, unions, and similar named-field constructs.

The operation is pure. It exists to describe a source-level aggregate; it does not compute hardware logic.

### Arrays

`dbg.array` builds an ordered debug aggregate.

```mlir
%resps = dbg.array [%resp0, %resp1] : !dbg.struct
dbg.variable "resps", %resps : !dbg.array
```

It has variadic element operands and requires all element operands to have the same type. Element 0 is the first source element, and the last operand is the highest array index. It can represent source arrays, packed and unpacked arrays, queues, FIFOs, channels, vectors, or other ordered containers.

Empty arrays are allowed. Debug-info emitters can still represent them in a fallback form even though there are no element values to inspect.

## Transformations, Analyses, and Emission

The `dbg` dialect itself does not define a pass that lowers `dbg` operations to hardware. In normal flows, debug operations are side-channel information. They are produced by frontends or materialization passes, preserved through transformations as far as practical, analyzed, and consumed by debug-info targets.

`firrtl-materialize-debug-info` creates debug operations for FIRRTL modules. It materializes `dbg.variable` anchors for FIRRTL ports, nodes, wires, registers, and reset registers. For FIRRTL aggregates, it decomposes bundles and vectors into `dbg.struct` and `dbg.array` values so the original source aggregate can be reconstructed after lowering.

`materialize-debug-variables` is used by CIRCT's BMC tooling. It creates missing `dbg.variable` anchors for hardware module inputs and sequence registers. It skips outputs, clocks, unnamed ports, and values that already have a debug variable.

`strip-debuginfo-with-pred` selectively strips MLIR location debug info from operations based on a predicate, with a testing option to drop file locations by suffix. This pass is about operation location metadata rather than deleting every `dbg` operation, but it belongs in the same debug-info maintenance space.

`DebugInfo` is an analysis, not a pass. It gathers module debug information by reading `dbg.variable` and `dbg.scope` operations. If a module has no explicit debug variables, it falls back to module ports and instances.

`DebugAnalysis` is also an analysis. It identifies debug-only operations, values, and operands. It starts from debug dialect operations and debug dialect typed values, then propagates through eligible HW and Comb operations when all uses or all operands are debug-only.

`dump-di` is a `circt-translate` translation that prints collected debug information in a human-readable form.

`emit-hgldd` emits HGLDD debug information. `emit-split-hgldd` emits HGLDD debug information as separate files. These translations register the `dbg`, `hw`, `comb`, `seq`, `sv`, `emit`, and `om` dialects needed for debug-info extraction.

## Choose a stable anchor

A hardware transformation may split a bundle, inline a module or
fold an expression. Preserve the link to the *value* and its
source scope, not a guess about the printed SSA name. If the design
has two inlined receivers with a variable called `request`, a pair
of `dbg.scope` operations can keep them distinct. A single flat
dictionary keyed by `"request"` cannot.

If a testbench needs to **read** an internal value in executable
IR, move on to [Probe](circt-probe.md). A debug description is for
a consumer of metadata. It does not provide a new data operand for
arbitrary hardware computations.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/Debug/Debug.td)
- [Collection and fallback behavior](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Analysis/debug-info.mlir)
- [Structured debugger output](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Target/DebugInfo/emit-hgldd.mlir)
- [Invalid enum maps](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/Debug/enum-verify-errors.mlir)
- [Reconstructing FIRRTL source values](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/FIRRTL/materialize-debug-info.mlir)
