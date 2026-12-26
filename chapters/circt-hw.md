# CIRCT `hw` Dialect

A module definition is a reusable design. An instance is one occurrence
of that design, with actual signals connected to its ports. If a module
contains a register and you instantiate it twice, the two occurrences
can store different values. They do not take turns using one register
the way two calls might share a software routine's static variable.

The `hw` dialect records this structure. Reach for it when you need to
know **what is connected to what**: the ports on a block, which
implementation an instance refers to, how an aggregate is laid out or
which object a hierarchical name identifies. Look inside a block for
[`comb`](circt-comb.md) to understand the logic and
[`seq`](circt-seq.md) to find the state. A module boundary by itself
does not consume a cycle.

## One definition, two connections

In [both-directions.mlir](../examples/circt/both-directions.mlir) the
same four-bit subtractor is instantiated twice. Using subtraction
instead of addition makes swapped wires observable.

```mlir
hw.module private @Delta(in %x : i4, in %y : i4, out d : i4) {
  %diff = comb.sub %x, %y : i4
  hw.output %diff : i4
}

hw.module @Both(in %a : i4, in %b : i4, out ab : i4, out ba : i4) {
  %first = hw.instance "forward" @Delta(x: %a: i4, y: %b: i4) -> (d: i4)
  %second = hw.instance "backward" @Delta(x: %b: i4, y: %a: i4) -> (d: i4)
  hw.output %first, %second : i4, i4
}
```

Take the first instance apart:

| Spelling | Meaning |
|---|---|
| `@Delta` | Symbol of the module definition |
| `"forward"` | Name of this instance inside `@Both` |
| `x: %a: i4` | Connect the parent signal `%a` to input port `x` of the child |
| `(d: i4)` | The child exposes one four-bit output named `d` |
| `%first` | SSA name the parent uses for that output |

For `a = 2` and `b = 5`, the forward output is `2 - 5` modulo
16, or 13. The backward output is 3. Both expressions describe
hardware present in the same design. Nothing in the order of the
two `hw.instance` lines forces one subtractor to finish before the other.
The outputs are distinct nets, not successive assignments to one variable.

Try changing the first input label from `x:` to `z:`. The verifier reports
that input label 0 must be `x`. Now restore the label and exchange the
two operands in the first instance, leaving the labels in place.
Both operands are still `i4`, so the IR can verify even though the two
outputs now agree at 3. A verifier cannot infer that your specification
required opposite differences. Testing with `a = b` would miss the
wiring bug too.

## Follow the hierarchy through a pass

```bash
circt-opt examples/circt/both-directions.mlir --hw-print-instance-graph -o /dev/null
circt-opt examples/circt/both-directions.mlir --hw-flatten-modules
```

The first pass prints a graph in DOT notation. Follow the labeled edges,
not the generated node IDs. The second inlines the private definition
into both sites. What remains is equivalent to:

```mlir
hw.module @Both(in %a : i4, in %b : i4, out ab : i4, out ba : i4) {
  %first = comb.sub %a, %b : i4
  %second = comb.sub %b, %a : i4
  hw.output %first, %second : i4, i4
}
```

The number of module definitions fell from two to one. The number of
subtractions visible in the text rose from one to two. The hardware
described has not gained an extra subtractor: the two instance sites
already represented two uses. Later synthesis may of course optimize
the implementation. Counting operations in definitions without counting
instances is a poor estimate of circuit cost.

## Type Inventory

The HW dialect defines hardware-specific types and type constraints.

- `!hw.int<...>` is a parameterized-width signless integer. If the width is a known constant, CIRCT may use a builtin integer type such as `i8`; `!hw.int` matters when the width is a parameter expression.
- `!hw.array<N x T>` is a packed fixed-size hardware array. It is useful for vectors of wires and packed aggregate values.
- `!hw.uarray<N x T>` is an unpacked fixed-size array, commonly used for memory-like structures.
- `!hw.inout<T>` represents connection-style values, especially Verilog `inout` ports and wires.
- `!hw.struct<field: type, ...>` is a packed named-field aggregate.
- `!hw.enum<A, B, ...>` is an enumeration whose encoding is synthesis-defined.
- `!hw.union<field: type, ...>` is an untagged union of fields.
- `!hw.typealias<...>` references a symbolic type declaration in a `hw.type_scope`.
- `!hw.modty<...>` is a module type containing port information.
- `!hw.string` is a string type for HW-centric dialects.

A packed array or struct describes bits on wires. An inout type describes a connection. A module type describes a port interface.

## Attribute Inventory

The local HW attribute definitions include:

- `#hw.output_file` records an output filename or output directory for emitted artifacts.
- `#hw.param.decl` describes a module or instance parameter, including name, type, and optional value.
- `#hw.param.decl.ref` references a named parameter value from inside a module body.
- `#hw.param.verbatim` carries text to emit directly to SystemVerilog for a parameter.
- `#hw.param.expr` represents a parameter expression built from typed operands.
- `#hw.enum.field` identifies one field of an enum type.
- `#hw.innerSymProps` stores one inner symbol name, field id, and visibility.
- `#hw.innerSym` stores one or more inner symbols on an operation, port, or aggregate field.

These attributes explain why HW is more than a simple module graph. Hardware compilers must preserve names and parameters across many transformations.

## Operation reference

::: {.op-index dialect="hw"}
:::

The 28 operations below cover hierarchy, parameters, references, values and aggregates.

### Module and Hierarchy Operations

`hw.module` represents a hardware module with a symbol name, ports, optional parameters, and a body. The body is a graph region and must end with `hw.output`. This is the main operation you should look for when trying to understand a hardware design.

`hw.module.extern` declares an external module. It has a module name and port list, but no implementation body. It is used for black boxes, vendor IP, or modules provided outside the current IR.

`hw.generator.schema` declares the metadata schema for a generated module kind. It lists required attributes for generated modules.

`hw.module.generated` declares a module that will be produced by an external generator. It references a generator schema and carries the ports and parameters needed to describe the generated module.

`hw.instance` instantiates a module. Its operands correspond to input ports, and its results correspond to output ports. The operation stores an instance name and a symbol reference to the target module. Parameters may be passed on the instance.

`hw.output` terminates an `hw.module` body. Its operands drive the module's output ports in order.

`hw.hierpath` stores a symbolic path through module hierarchy. It is used for non-local annotations and for references to named things inside nested instances.

`hw.triggered` holds a procedural region with an event control such as `posedge`, `negedge`, or `edge`. It is isolated from above, so values used inside must be explicitly passed through its input list.

### Type Declaration Operations

`hw.type_scope` is a top-level symbol table for type declarations. It contains `hw.typedecl` operations.

`hw.typedecl` gives a symbolic name to a type. The resulting type alias can be used elsewhere, and an optional Verilog name can control emitted spelling.

### Constants, Parameters, and Names

`hw.constant` produces a signless integer constant. It is the basic integer constant operation in the HW dialect.

`hw.aggregate_constant` produces a constant aggregate value such as an array or struct. It supports nested aggregates and can include clock and reset values.

`hw.param.value` turns a parameter expression into an SSA value usable by other operations. This is how a parameter can participate in the dataflow of a module body.

`hw.enum.constant` produces an enum value.

`hw.enum.cmp` compares two enum values of the same canonical enum type and returns an `i1`.

`hw.wire` is an identity operation that gives a value a stable wire name or inner symbol. It is important because names in hardware are observable. Some transformations may propagate name hints, but a symbolic wire preserves a referenceable boundary.

`hw.bitcast` reinterprets one value as another value with the same hardware bit width. It can cross between integers and aggregates when the bit sizes match.

### Array Operations

`hw.array_create` creates an HW array from individual element values.

`hw.array_concat` concatenates multiple HW arrays into one larger array.

`hw.array_slice` extracts a contiguous range from an array starting at a low index.

`hw.array_get` extracts one array element. Its index width must be the exact number of bits needed to index the input array.

`hw.array_inject` returns a copy of an array with one element replaced. If the index is out of bounds, the result is undefined.

### Struct Operations

`hw.struct_create` creates a struct value from its field values.

`hw.struct_extract` extracts a named field from a struct.

`hw.struct_inject` returns a copy of a struct with one named field replaced.

`hw.struct_explode` expands a struct into separate SSA results, one per field.

### Union Operations

`hw.union_create` creates an untagged union with a selected field value. Bits not covered by that field are undefined.

`hw.union_extract` interprets a union value as one of its fields and returns that field type.

## Transformations and conversions

The HW dialect pass definition file lists twelve passes. Other CIRCT libraries also register transformations on HW modules.

`hw-print-instance-graph` prints a DOT graph of module hierarchy through instances. `hw-print-module-graph` prints a graph of HW modules and can include verbose SSA edge information. These are analysis and debugging passes.

`hw-imdce` performs intermodule dead-code elimination. It starts from public module ports and symbol-bearing values, propagates liveness through dataflow, and erases dead operations, dead modules, and unused ports.

`hw-flatten-io` flattens struct-typed input and output ports. It can recursively flatten nested structs, optionally flatten extern modules, and choose the join character used in generated port names.

`hw-flatten-modules` eagerly inlines private modules into their instance sites. This is useful for verification and simulation flows where preserving hierarchy is not necessary or where flat structure simplifies later analysis.

`hw-specialize` specializes parameterized `hw.module` operations for specific `hw.instance` parameter values. It creates specialized modules and rewrites instances to target them. This is essential when parameterized widths or array sizes must become concrete.

`hw-verify-irn` verifies inner-reference namespace operations when they are not already self-verifying.

`hw-aggregate-to-comb` lowers HW aggregate operations to `comb` operations inside modules. For example, aggregate array and struct manipulation can become bit extracts, concatenations, or other combinational operations. Ports are not flattened by this pass; that is handled by `hw-flatten-io`.

`hw-vectorization` performs structural vectorization of bit-level operations in HW modules, merging scalar bit-level assignments into vectorized operations where possible.

`hw-parameterize-constant-ports` turns private-module input ports into parameters when every instance passes constants or parameter values. This exposes constants at module boundaries and can improve synthesis and timing analysis.

`hw-bypass-inner-symbols` moves inner symbols from ports to wires, then bypasses wire operations while preserving symbols. This lets optimization cross symbol boundaries in synthesis-safe cases.

`hw-convert-bitcasts` converts `hw.bitcast` operations on aggregates into explicit aggregate and bit-access operations. It currently supports `!hw.array` and `!hw.struct`, and it depends on the `comb` dialect.

## What flattening must preserve

Run `--hw-flatten-modules` on
[byte-stage.mlir](../examples/circt/byte-stage.mlir) from the
[CIRCT overview](circt-ecosystem.qmd). In this case `@SatAdd` and
its instance survive the default pass. The module is public. A public
definition can be an entry point for another design even when the file
shows only one local user. Making the child private changes the
assumption the compiler can make.

Do not confuse this with `--hw-flatten-io`. That pass can turn a
structured input into several ports, changing how a caller connects
to the block. It need not remove the block itself. Before changing
either kind of hierarchy, list the externally visible ports, names
referenced by constraints or probes, and the values that must remain
observable. A numerical test of the output alone cannot establish
that another tool can still find a named instance.

## Sources and tests

- [Dialect definitions](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/HW/HW.td)
- [HW pass definitions and options](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/include/circt/Dialect/HW/Passes.td)
- [Private and public module cases](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/HW/flatten-modules.mlir)
- [Port flattening is a separate operation](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/HW/flatten-io.mlir)
- [Reading the instance graph](https://github.com/llvm/circt/blob/3112d2c48d5603a6e7d111d9cc506ed15a11606a/test/Dialect/HW/print-instance-graph.mlir)
